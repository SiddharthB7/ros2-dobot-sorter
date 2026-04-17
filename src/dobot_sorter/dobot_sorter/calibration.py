#!/usr/bin/env python3
"""
Eye-in-hand calibrator + teach tools for Dobot Magician Lite + end-effector camera.

UPGRADE: 5-point multi-Jacobian calibration to correct perspective distortion.
  Each region of the workspace gets its own J/invJ, computed at z_calib.
  During visual servo, the closest region's invJ is selected automatically.
  Region selection is based on the block's ABSOLUTE pixel position in the image,
  not the servo error — this prevents Jacobian switching mid-servo.

Calibration regions (in image space, all at z_calib):
    P2 (top)
P3(left)  P1(center)  P4(right)
    P5 (bottom)

New services:
  /calib/start_center   -- calibrate at center (also sets u_star, v_star)
  /calib/start_left     -- calibrate at left region
  /calib/start_right    -- calibrate at right region
  /calib/start_top      -- calibrate at top region
  /calib/start_bottom   -- calibrate at bottom region
  /calib/start_all      -- run all 5 sequentially (robot must be at start pose first)

Existing services preserved:
  /calib/start          -- legacy single-point (still works, maps to center)
  /calib/save, /calib/load
  /calib/center         -- visual servo using nearest-region invJ
  /dobot/goto_start
  /z/teach, /tcp/teach
  /pick/prepare, /pick/go_down

TCP offsets are stored per region. /tcp/teach saves the offset for the region the
block was last seen in. Run /tcp/teach with the block placed in each area of the
workspace to build up a full per-region TCP map. pick_prepare automatically selects
the correct TCP offset for the block's current position.

Key fix (preserved):
  MultiThreadedExecutor + ReentrantCallbackGroup so image callbacks keep firing
  while long service callbacks run.
"""

import os
import time
import threading
import sys
import select
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

from std_srvs.srv import Trigger
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from pydobot import Dobot
from .workspace_config import (
    PickRoiBounds,
    WorkspaceLimits,
    clamp_xy_to_workspace_limits,
    compute_workspace_limits,
    default_pick_roi_summary_path,
    default_workspace_samples_path,
    get_pick_roi_calibration_points,
    load_pick_roi_summary,
    load_workspace_samples,
    validate_target,
)


# ---------------------------------------------------------------------------
# Region definitions
# ---------------------------------------------------------------------------
REGION_NAMES = ["center", "left", "right", "top", "bottom"]
MIN_RED_AREA = 300
LENIENT_CALIBRATION = True
ALLOW_BASELINE_OUTSIDE_SERVO_ROI = True
RIGHT_TUNE_X = -1.5
RIGHT_TUNE_Y = -1.4

# ---------------------------------------------------------------------------
# ROI (Region of Interest) — the "allowed block area" in image pixels.
#
# HOW TO SET THIS:
#   1) Run the node and view /debug/image (e.g. rqt_image_view)
#   2) With robot at start_pose, the full workspace square should be visible
#   3) Read off the pixel coordinates of the 4 corners of your square
#   4) Set ROI_RECT = (u_min, v_min, u_max, v_max)
#   5) If needed, edit ROI_RECT directly or update the saved YAML
#
# Blocks detected OUTSIDE this rectangle are ignored entirely.
# These defaults assume a 640×480 image; adjust to your camera resolution.
# ---------------------------------------------------------------------------
ROI_RECT: Tuple[int, int, int, int] = (80, 40, 560, 430)  # (u_min, v_min, u_max, v_max)

# Image-space PICK ROI fallback used for debug overlay / image-region labeling.
PICK_ROI_RECT: Tuple[int, int, int, int] = (220, 120, 420, 320)
SERVO_MARGIN_PX = 20

# Center sub-region fraction: middle CENTER_FRAC × CENTER_FRAC of the ROI is "center".
# Remaining area is split into left/right/top/bottom bands.
CENTER_FRAC: float = 0.4   # 40% width and height

# Pixel offsets from ROI center used to position the robot during per-region calibration.
# These are defined in ROI-relative pixels (not image-center-relative).
# Derived automatically from ROI_RECT at runtime; see _compute_region_pixel_offsets().
# Direct override: set to non-None to skip auto-computation.
REGION_PIXEL_OFFSETS_OVERRIDE: Optional[Dict[str, Tuple[int, int]]] = None


@dataclass
class BlockDetection:
    color: str
    cx: int
    cy: int
    area: float


@dataclass
class RegionCalib:
    """Stores J and invJ for one workspace region."""
    name: str
    J: np.ndarray       # (2,2)
    invJ: np.ndarray    # (2,2)
    # Robot XY at which this calibration was acquired (informational only)
    robot_x: float = 0.0
    robot_y: float = 0.0


@dataclass
class RedCandidate:
    cx: int
    cy: int
    area: float
    bbox: Tuple[int, int, int, int]
    inside_servo_roi: bool


@dataclass
class RedDetectionSummary:
    total_contours: int
    above_min_area: int
    inside_servo_roi: int
    best_full_frame: Optional[RedCandidate]
    best_inside_roi: Optional[RedCandidate]
    best_outside_roi: Optional[RedCandidate]


class EyeInHandCalibrator(Node):
    def __init__(self):
        super().__init__("dobot_eye_in_hand_calibrator")

        self._cbg = ReentrantCallbackGroup()

        # ROS I/O
        self.bridge = CvBridge()
        self.sub_img = self.create_subscription(
            Image, "/image_raw", self.on_image, 10, callback_group=self._cbg
        )
        self.pub_debug = self.create_publisher(Image, "/debug/image", 10)

        # Services — legacy single-point
        self.srv_start  = self.create_service(Trigger, "/calib/start",  self.on_calib_start,  callback_group=self._cbg)
        self.srv_save   = self.create_service(Trigger, "/calib/save",   self.on_calib_save,   callback_group=self._cbg)
        self.srv_load   = self.create_service(Trigger, "/calib/load",   self.on_calib_load,   callback_group=self._cbg)
        self.srv_center = self.create_service(Trigger, "/calib/center", self.on_center_start, callback_group=self._cbg)
        self.srv_goto_start = self.create_service(Trigger, "/dobot/goto_start", self.on_goto_start, callback_group=self._cbg)
        self.srv_z_teach = self.create_service(Trigger, "/z/teach", self.on_z_teach, callback_group=self._cbg)
        self.srv_tcp_teach = self.create_service(Trigger, "/tcp/teach", self.on_tcp_teach, callback_group=self._cbg)
        self.srv_pick_prepare = self.create_service(
            Trigger, "/pick/prepare", self.on_pick_prepare, callback_group=self._cbg
        )
        self.srv_pick_go_down = self.create_service(
            Trigger, "/pick/go_down", self.on_pick_go_down, callback_group=self._cbg
        )

        # Services — per-region calibration
        self.srv_calib_center = self.create_service(
            Trigger, "/calib/start_center", self.on_calib_start_center, callback_group=self._cbg)
        self.srv_calib_left   = self.create_service(
            Trigger, "/calib/start_left",   self.on_calib_start_left,   callback_group=self._cbg)
        self.srv_calib_right  = self.create_service(
            Trigger, "/calib/start_right",  self.on_calib_start_right,  callback_group=self._cbg)
        self.srv_calib_top    = self.create_service(
            Trigger, "/calib/start_top",    self.on_calib_start_top,    callback_group=self._cbg)
        self.srv_calib_bottom = self.create_service(
            Trigger, "/calib/start_bottom", self.on_calib_start_bottom, callback_group=self._cbg)
        self.srv_calib_all    = self.create_service(
            Trigger, "/calib/start_all",    self.on_calib_start_all,    callback_group=self._cbg)

        # Runtime image state
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_stamp: float = 0.0
        self._lock = threading.Lock()
        self._image_msg_count = 0
        self._debug_publish_count = 0
        self._detect_call_count = 0
        self._region_log_count = 0

        # Dobot
        self.dobot = None
        self.connect_dobot()

        # ------------------- Tunables -------------------
        self.target_color = "red"

        self.z_calib = 80.0
        self.r_tool  = -4.24
        self.step_mm = 10.0

        self.start_x = 232.68
        self.start_y = -8.57
        self.start_z = 53.25
        self.start_r = -4.24

        self.settle_s = 0.6
        self.move_timeout = 8.0

        self.z_safe_teach = 40.0
        self.z_step_teach = 2.0
        self.z_min_margin = 6.0

        self.z_safe = 40.0
        self.z_pick = -22.0

        self.tcp_offset_x = 0.0
        self.tcp_offset_y = 0.0
        self.right_tune_x = RIGHT_TUNE_X
        self.right_tune_y = RIGHT_TUNE_Y
        # Per-region TCP offsets: Dict[region_name -> (offset_x, offset_y)]
        # Falls back to scalar tcp_offset_x/y if region not present.
        self.tcp_offsets_by_region: Dict[str, Tuple[float, float]] = {}

        self.z_tcp_offset = 4.0
        self.tcp_step_mm  = 2.0
        self.tcp_step_min = 0.5
        self.tcp_step_max = 10.0

        # ------------------- Workspace limits -------------------
        MARGIN_Z = 10.0
        self.ws_z_min  = -45.0 + MARGIN_Z
        self.ws_z_max  = 175.0
        self.ws_r_min  = -120.0
        self.ws_r_max  =  120.0

        self.ws_x_min  = -450.0
        self.ws_x_max  =  450.0
        self.ws_y_min  = -450.0
        self.ws_y_max  =  450.0

        self.reach_min = 175.0
        self.reach_max = 350.0

        self.y_singular_guard = 25.0

        # Visual servo params
        self.lambda_gain    = 0.8
        self.max_step_servo = 4.0
        self.stop_px        = 8.0
        self.max_iters      = 50

        # Image target (center of ROI, updated when ROI is set)
        self.u_star: Optional[int] = None
        self.v_star: Optional[int] = None

        # ------------------- ROI (workspace square in image pixels) -------------------
        # (u_min, v_min, u_max, v_max) — loaded from YAML or module-level ROI_RECT default
        self.roi_rect: Tuple[int, int, int, int] = ROI_RECT
        self.pick_roi_rect: Tuple[int, int, int, int] = PICK_ROI_RECT
        self.center_frac: float = CENTER_FRAC
        # Pixel offsets from ROI center for per-region calibration positioning.
        # Auto-computed from roi_rect; call _compute_region_pixel_offsets() after any change.
        self._region_pixel_offsets: Dict[str, Tuple[int, int]] = {}
        self._compute_region_pixel_offsets()

        # ------------------- Multi-point calibration storage -------------------
        # Dict[region_name -> RegionCalib]
        self.region_calibs: Dict[str, RegionCalib] = {}

        # Legacy single-point aliases (kept for backward compat)
        self.J: Optional[np.ndarray] = None
        self.invJ: Optional[np.ndarray] = None
        self.A: Optional[np.ndarray] = None

        self.calib_yaml_path = os.path.expanduser("~/dobot_eye_in_hand_calib.yaml")
        self.workspace_samples_path = str(default_workspace_samples_path())
        self.pick_roi_summary_path = str(default_pick_roi_summary_path())
        self.workspace_limits: Optional[WorkspaceLimits] = None
        self.pick_roi_robot: Optional[PickRoiBounds] = None
        self.pick_roi_bounds: Optional[PickRoiBounds] = None
        self.pick_roi_calibration_points: Dict[str, Tuple[float, float]] = {}
        self.bounds_ready = False

        ok_bounds, msg_bounds = self.load_workspace_and_pick_configs()
        if ok_bounds:
            self.get_logger().info(f"[bounds] {msg_bounds}")
        else:
            self.get_logger().error(f"[bounds] {msg_bounds}")

        ok, msg = self.load_calib_if_exists()
        if ok:
            self.get_logger().info(f"[auto-load] {msg}")
        else:
            self.get_logger().warn(f"[auto-load] {msg} (first run: call /calib/start_all once)")

        servo_roi_was_expanded = self.ensure_servo_roi_covers_pick_roi()

        self.get_logger().info(
            "Ready.\n"
            "5-POINT CALIB:   ros2 service call /calib/start_all std_srvs/srv/Trigger {}\n"
            "  or per-region: /calib/start_center, /calib/start_left, /calib/start_right,\n"
            "                 /calib/start_top, /calib/start_bottom\n"
            "Daily:           ros2 service call /dobot/goto_start std_srvs/srv/Trigger {}\n"
            "                 ros2 service call /calib/center std_srvs/srv/Trigger {}\n"
            "Teach Z:         ros2 service call /z/teach std_srvs/srv/Trigger {}\n"
            "Teach TCP:       ros2 service call /tcp/teach std_srvs/srv/Trigger {}\n"
            f"servo_roi_rect:  {getattr(self, 'roi_rect', None)}  (image-space debug/search gate; edit ROI_RECT or YAML)\n"
            f"pick_roi_rect:   {getattr(self, 'pick_roi_rect', None)}  (image-space overlay/debug only)\n"
            f"Workspace CSV:   {self.workspace_samples_path}\n"
            f"Pick ROI JSON:   {self.pick_roi_summary_path}\n"
        )
        self.get_logger().info(
            f"[startup] servo_roi_rect={getattr(self, 'roi_rect', None)} "
            f"pick_roi_rect={getattr(self, 'pick_roi_rect', None)} "
            f"target=({self.u_star},{self.v_star}) MIN_RED_AREA={MIN_RED_AREA} "
            f"ALLOW_BASELINE_OUTSIDE_SERVO_ROI={ALLOW_BASELINE_OUTSIDE_SERVO_ROI}"
        )
        self.get_logger().info(
            f"[startup] servo_roi_auto_expanded={servo_roi_was_expanded} "
            f"pick_roi_robot={self.pick_roi_robot.describe() if self.pick_roi_robot is not None else None} "
            "(source of truth for calibration/pick zone)"
        )
        self.get_logger().info(
            "[startup] debug topics: raw=/image_raw debug=/debug/image "
            "continuous_debug_publish=True"
        )

    # ============================= stdin helper ==============================

    def _stdin_has_line(self) -> bool:
        try:
            rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
            return len(rlist) > 0
        except Exception:
            return False

    # ============================= YAML helpers ==============================

    def load_workspace_and_pick_configs(self) -> Tuple[bool, str]:
        try:
            points = load_workspace_samples(self.workspace_samples_path)
            self.workspace_limits = compute_workspace_limits(points)

            self.pick_roi_robot = load_pick_roi_summary(self.pick_roi_summary_path)
            self.pick_roi_bounds = self.pick_roi_robot
            self.pick_roi_calibration_points = get_pick_roi_calibration_points(self.pick_roi_robot)

            invalid_points = []
            for region, (x_pt, y_pt) in self.pick_roi_calibration_points.items():
                ok, reason = validate_target(
                    x_pt, y_pt, self.workspace_limits, self.pick_roi_robot,
                    use_safe_workspace=True, use_safe_pick_roi=True,
                )
                if not ok:
                    invalid_points.append(f"{region}=({x_pt:.2f},{y_pt:.2f}) {reason}")

            if invalid_points:
                self.bounds_ready = False
                return False, "Invalid pick-ROI calibration points: " + "; ".join(invalid_points)

            self.bounds_ready = True
            point_summary = ", ".join(
                f"{region}=({xy[0]:.2f},{xy[1]:.2f})"
                for region, xy in self.pick_roi_calibration_points.items()
            )
            return True, (
                f"{self.workspace_limits.describe()} | "
                f"{self.pick_roi_robot.describe()} | "
                f"pick-roi calibration points: {point_summary}"
            )
        except Exception as e:
            self.workspace_limits = None
            self.pick_roi_robot = None
            self.pick_roi_bounds = None
            self.pick_roi_calibration_points = {}
            self.bounds_ready = False
            return False, f"failed to load workspace/pick config: {e}"

    def ensure_bounds_ready(self, require_pick_roi: bool = False) -> Tuple[bool, str]:
        if self.workspace_limits is None:
            return False, f"workspace samples are required at {self.workspace_samples_path}"
        if require_pick_roi and self.pick_roi_robot is None:
            return False, f"pick ROI summary is required at {self.pick_roi_summary_path}"
        if not self.bounds_ready and require_pick_roi:
            return False, "workspace/pick ROI config is invalid; see earlier logs"
        return True, ""

    def is_in_workspace(self, x: float, y: float, use_safe: bool = True) -> bool:
        return self.workspace_limits is not None and validate_target(
            x, y, self.workspace_limits, None, use_safe_workspace=use_safe
        )[0]

    def is_in_pick_roi_xy(self, x: float, y: float, use_safe: bool = True) -> bool:
        return self.pick_roi_robot is not None and self.pick_roi_robot.contains_xy(x, y, use_safe=use_safe)

    def validate_target_xy(self, x: float, y: float, require_pick_roi: bool = False) -> Tuple[bool, str]:
        ok_ready, msg_ready = self.ensure_bounds_ready(require_pick_roi=require_pick_roi)
        if not ok_ready:
            return False, msg_ready
        return validate_target(
            x, y, self.workspace_limits, self.pick_roi_robot if require_pick_roi else None,
            use_safe_workspace=True, use_safe_pick_roi=True,
        )

    def has_valid_calib(self) -> bool:
        """True if at least the center region (or legacy J) is calibrated."""
        if "center" in self.region_calibs:
            rc = self.region_calibs["center"]
            return (rc.J is not None and rc.invJ is not None and
                    rc.J.shape == (2, 2) and rc.invJ.shape == (2, 2))
        return (
            self.J is not None and self.invJ is not None and
            isinstance(self.J, np.ndarray) and isinstance(self.invJ, np.ndarray) and
            self.J.shape == (2, 2) and self.invJ.shape == (2, 2)
        )

    def _get_invJ_for_region(self, region: str) -> Optional[np.ndarray]:
        if region in self.region_calibs:
            return self.region_calibs[region].invJ
        # fall back to center, then legacy
        if "center" in self.region_calibs:
            return self.region_calibs["center"].invJ
        return self.invJ

    def _compute_region_pixel_offsets(self):
        """
        Derive per-region pixel offsets (from ROI center) used during calibration positioning.
        Called whenever roi_rect or center_frac changes.
        """
        u_min, v_min, u_max, v_max = self.roi_rect
        w = u_max - u_min
        h = v_max - v_min
        c = self.center_frac

        # Offset to reach center of each band, measured from ROI center
        dx = int(w * (0.5 - c / 4))   # midpoint of right band: 0.5 + c/4 from left edge
        dy = int(h * (0.5 - c / 4))

        if REGION_PIXEL_OFFSETS_OVERRIDE is not None:
            self._region_pixel_offsets = dict(REGION_PIXEL_OFFSETS_OVERRIDE)
        else:
            self._region_pixel_offsets = {
                "center": (0,    0),
                "left":   (-dx,  0),
                "right":  (+dx,  0),
                "top":    (0,  -dy),
                "bottom": (0,  +dy),
            }
        self.get_logger().debug(
            f"[ROI] offsets: {self._region_pixel_offsets}  ROI={self.roi_rect}"
        ) if hasattr(self, '_logger') else None

    def ensure_servo_roi_covers_pick_roi(self) -> bool:
        servo_u_min, servo_v_min, servo_u_max, servo_v_max = self.roi_rect
        pick_u_min, pick_v_min, pick_u_max, pick_v_max = self.pick_roi_rect

        needs_expand = (
            pick_u_min < servo_u_min or
            pick_v_min < servo_v_min or
            pick_u_max > servo_u_max or
            pick_v_max > servo_v_max
        )
        if not needs_expand:
            return False

        self.get_logger().warn(
            f"[startup] pick_roi_rect={self.pick_roi_rect} is not fully inside "
            f"servo_roi_rect={self.roi_rect}. Expanding servo ROI with margin={SERVO_MARGIN_PX}px."
        )

        new_rect = (
            min(servo_u_min, pick_u_min - SERVO_MARGIN_PX),
            min(servo_v_min, pick_v_min - SERVO_MARGIN_PX),
            max(servo_u_max, pick_u_max + SERVO_MARGIN_PX),
            max(servo_v_max, pick_v_max + SERVO_MARGIN_PX),
        )

        frame = self.get_latest_frame()
        if frame is not None:
            h, w = frame.shape[:2]
            new_rect = (
                max(0, min(new_rect[0], w - 1)),
                max(0, min(new_rect[1], h - 1)),
                max(0, min(new_rect[2], w - 1)),
                max(0, min(new_rect[3], h - 1)),
            )

        old_rect = self.roi_rect
        self.roi_rect = tuple(int(v) for v in new_rect)
        self._compute_region_pixel_offsets()
        self.u_star = (self.roi_rect[0] + self.roi_rect[2]) // 2
        self.v_star = (self.roi_rect[1] + self.roi_rect[3]) // 2

        self.get_logger().warn(
            f"[startup] servo_roi_rect auto-expanded: old={old_rect} new={self.roi_rect} "
            f"new_target=({self.u_star},{self.v_star})"
        )
        return True

    def is_in_roi(self, cx: int, cy: int) -> bool:
        """Return True if pixel (cx, cy) is inside the configured ROI rectangle."""
        u_min, v_min, u_max, v_max = self.roi_rect
        return u_min <= cx <= u_max and v_min <= cy <= v_max

    def select_region(self, cx: float, cy: float) -> str:
        """
        Classify a block centroid (cx, cy) in image pixel coordinates into one of
        the 5 workspace regions using the ROI rectangle and CENTER_FRAC.

        Call with ABSOLUTE pixel position (d.cx, d.cy), not with servo error (du, dv).

        Regions are defined relative to the ROI, not the full image:
          - center: middle CENTER_FRAC × CENTER_FRAC box inside the ROI
          - left / right / top / bottom: the remaining bands
        """
        u_min, v_min, u_max, v_max = self.roi_rect
        w = u_max - u_min
        h = v_max - v_min
        if w <= 0 or h <= 0:
            return "center"

        center_x = (u_min + u_max) / 2.0
        center_y = (v_min + v_max) / 2.0
        dx = (w * self.center_frac) / 2.0
        dy = (h * self.center_frac) / 2.0

        left_threshold = center_x - dx
        right_threshold = center_x + dx
        top_threshold = center_y - dy
        bottom_threshold = center_y + dy

        if cy < top_threshold:
            region = "top"
        elif cy > bottom_threshold:
            region = "bottom"
        elif cx < left_threshold:
            region = "left"
        elif cx > right_threshold:
            region = "right"
        else:
            region = "center"

        self._region_log_count += 1
        if self._region_log_count <= 10 or (self._region_log_count % 50 == 0):
            self.get_logger().info(
                f"[region] x={cx:.1f} y={cy:.1f} center=({center_x:.1f},{center_y:.1f}) "
                f"thresholds dx={dx:.1f} dy={dy:.1f} "
                f"x_bounds=({left_threshold:.1f},{right_threshold:.1f}) "
                f"y_bounds=({top_threshold:.1f},{bottom_threshold:.1f}) "
                f"-> {region}"
            )
        return region

    def load_calib_if_exists(self) -> Tuple[bool, str]:
        if not os.path.exists(self.calib_yaml_path):
            return False, f"No calib file at {self.calib_yaml_path}"
        try:
            with open(self.calib_yaml_path, "r") as f:
                data = yaml.safe_load(f) or {}

            self.z_calib     = float(data.get("z_calib", self.z_calib))
            self.r_tool      = float(data.get("r_tool", self.r_tool))
            self.step_mm     = float(data.get("step_mm", self.step_mm))
            self.lambda_gain = float(data.get("lambda_gain", self.lambda_gain))

            self.z_safe = float(data.get("z_safe", self.z_safe))
            self.z_pick = float(data.get("z_pick", self.z_pick))
            self.tcp_offset_x = float(data.get("tcp_offset_x", self.tcp_offset_x))
            self.tcp_offset_y = float(data.get("tcp_offset_y", self.tcp_offset_y))

            # ROI
            roi = data.get("roi_rect")
            if roi and len(roi) == 4:
                self.roi_rect = tuple(int(v) for v in roi)  # type: ignore[assignment]
                self.center_frac = float(data.get("center_frac", self.center_frac))
                self._compute_region_pixel_offsets()
                # Re-derive u_star/v_star from ROI center (overwritten below if image_target present)
                u_min, v_min, u_max, v_max = self.roi_rect
                self.u_star = (u_min + u_max) // 2
                self.v_star = (v_min + v_max) // 2

            # Per-region TCP offsets (optional; falls back to scalar above if missing)
            tcp_region_data = data.get("tcp_offsets") or {}
            for region in REGION_NAMES:
                roff = tcp_region_data.get(region)
                if roff and roff.get("x") is not None and roff.get("y") is not None:
                    self.tcp_offsets_by_region[region] = (float(roff["x"]), float(roff["y"]))

            tgt = data.get("image_target") or {}
            if tgt.get("u_star") is not None and tgt.get("v_star") is not None:
                self.u_star = int(tgt["u_star"])
                self.v_star = int(tgt["v_star"])

            # ---- Load multi-point calibration ----
            calib_points = data.get("calibration_points") or {}
            for region in REGION_NAMES:
                rdata = calib_points.get(region)
                if rdata and rdata.get("J") and rdata.get("invJ"):
                    J    = np.array(rdata["J"],    dtype=np.float32)
                    invJ = np.array(rdata["invJ"], dtype=np.float32)
                    self.region_calibs[region] = RegionCalib(
                        name=region, J=J, invJ=invJ,
                        robot_x=float(rdata.get("robot_x", 0.0)),
                        robot_y=float(rdata.get("robot_y", 0.0)),
                    )

            # ---- Legacy single-point fallback ----
            if data.get("J") is not None:
                self.J = np.array(data["J"], dtype=np.float32)
            if data.get("invJ") is not None:
                self.invJ = np.array(data["invJ"], dtype=np.float32)
            if data.get("A") is not None:
                self.A = np.array(data["A"], dtype=np.float32)
            elif self.invJ is not None:
                self.A = (-float(self.lambda_gain) * self.invJ).astype(np.float32)

            # Promote legacy single-point into "center" region if missing
            if "center" not in self.region_calibs and self.J is not None and self.invJ is not None:
                self.region_calibs["center"] = RegionCalib(
                    name="center", J=self.J, invJ=self.invJ)

            if not self.has_valid_calib():
                return False, "YAML loaded but calibration matrices are invalid/missing."

            n = len(self.region_calibs)
            regions = list(self.region_calibs.keys())
            return (
                True,
                f"Loaded calibration ({n} region(s): {regions}) from {self.calib_yaml_path} "
                f"| servo_roi_rect={self.roi_rect} | pick_roi_rect={self.pick_roi_rect}"
            )

        except Exception as e:
            return False, f"Load failed: {e}"

    def autosave_calibration(self) -> Tuple[bool, str]:
        if not self.has_valid_calib():
            return False, "No valid calibration in memory to save."
        try:
            # Build calibration_points block
            calib_points = {}
            for region, rc in self.region_calibs.items():
                calib_points[region] = {
                    "J":    rc.J.tolist(),
                    "invJ": rc.invJ.tolist(),
                    "robot_x": float(rc.robot_x),
                    "robot_y": float(rc.robot_y),
                }

            # Legacy single-point (center region, for backward compat)
            center_rc = self.region_calibs.get("center")
            legacy_J    = center_rc.J.tolist()    if center_rc else (self.J.tolist()    if self.J    is not None else None)
            legacy_invJ = center_rc.invJ.tolist() if center_rc else (self.invJ.tolist() if self.invJ is not None else None)
            legacy_A    = (-float(self.lambda_gain) * center_rc.invJ).tolist() if center_rc else (self.A.tolist() if self.A is not None else None)

            data = {
                "z_calib":     float(self.z_calib),
                "r_tool":      float(self.r_tool),
                "step_mm":     float(self.step_mm),
                "lambda_gain": float(self.lambda_gain),
                "image_target": {
                    "u_star": int(self.u_star) if self.u_star is not None else None,
                    "v_star": int(self.v_star) if self.v_star is not None else None,
                },
                # Legacy single-point keys
                "J":    legacy_J,
                "invJ": legacy_invJ,
                "A":    legacy_A,
                # Multi-point
                "calibration_points": calib_points,
                # Pick / TCP
                "z_safe":       float(self.z_safe),
                "z_pick":       float(self.z_pick),
                "tcp_offset_x": float(self.tcp_offset_x),
                "tcp_offset_y": float(self.tcp_offset_y),
                # Per-region TCP offsets
                "tcp_offsets": {
                    region: {"x": float(ox), "y": float(oy)}
                    for region, (ox, oy) in self.tcp_offsets_by_region.items()
                },
                # ROI
                "roi_rect":    list(self.roi_rect),
                "center_frac": float(self.center_frac),
            }
            with open(self.calib_yaml_path, "w") as f:
                yaml.safe_dump(data, f)
            regions = list(self.region_calibs.keys())
            return True, f"Saved {len(regions)} region(s) {regions} to {self.calib_yaml_path}"
        except Exception as e:
            return False, f"Save failed: {e}"

    # ============================= Dobot ====================================

    def connect_dobot(self):
        port = "/dev/ttyACM0"
        try:
            self.get_logger().info(f"Connecting Dobot on {port}")
            self.dobot = Dobot(port=port, verbose=False)
            self.get_logger().info("Dobot connected.")
        except Exception as e:
            self.get_logger().error(f"Dobot connection failed: {e}")
            self.dobot = None

    def clamp_to_workspace(self, x: float, y: float, z: float, r: float) -> Tuple[float, float, float, float]:
        """
        Optional clamp used only after validation for non-calibration motion.
        XY is clamped to the sampled full-workspace envelope when available.
        """
        z = float(np.clip(z, self.ws_z_min, self.ws_z_max))
        r = float(np.clip(r, self.ws_r_min, self.ws_r_max))

        if self.workspace_limits is not None:
            x, y = clamp_xy_to_workspace_limits(x, y, self.workspace_limits, use_safe=True)
        else:
            reach = float(np.hypot(x, y))
            if reach < 1e-6:
                x = float(self.reach_min)
                y = 0.0
            elif reach < self.reach_min:
                s = float(self.reach_min / reach)
                x *= s; y *= s
            elif reach > self.reach_max:
                s = float(self.reach_max / reach)
                x *= s; y *= s

            x = float(np.clip(x, self.ws_x_min, self.ws_x_max))
            y = float(np.clip(y, self.ws_y_min, self.ws_y_max))
        return x, y, z, r

    def is_pose_safe(self, x: float, y: float, z: float, r: float, require_pick_roi: bool = False) -> Tuple[bool, str]:
        reasons = []
        ok_xy, reason_xy = self.validate_target_xy(x, y, require_pick_roi=require_pick_roi)
        if not ok_xy:
            reasons.append(reason_xy)
        if not (self.ws_z_min <= z <= self.ws_z_max):
            reasons.append(f"Z={z:.1f} outside [{self.ws_z_min},{self.ws_z_max}]")
        if not (self.ws_r_min <= r <= self.ws_r_max):
            reasons.append(f"R={r:.1f} outside [{self.ws_r_min},{self.ws_r_max}]")
        reach = float(np.hypot(x, y))
        if not (self.reach_min <= reach <= self.reach_max):
            reasons.append(f"reach={reach:.1f} outside [{self.reach_min},{self.reach_max}]")
        if not (self.ws_x_min <= x <= self.ws_x_max):
            reasons.append(f"X={x:.1f} outside [{self.ws_x_min},{self.ws_x_max}]")
        if not (self.ws_y_min <= y <= self.ws_y_max):
            reasons.append(f"Y={y:.1f} outside [{self.ws_y_min},{self.ws_y_max}]")
        return (False, "; ".join(reasons)) if reasons else (True, "")

    def move_xyz(self, x: float, y: float, z: float, r: float,
                 wait: bool = True, auto_clamp: bool = True,
                 require_pick_roi: bool = False) -> bool:
        if self.dobot is None:
            self.get_logger().warn("Dobot not connected.")
            return False

        ok, reason = self.is_pose_safe(x, y, z, r, require_pick_roi=require_pick_roi)
        if not ok:
            self.get_logger().error(f"move_xyz rejected: {reason}")
            return False

        if auto_clamp:
            cx, cy, cz, cr = self.clamp_to_workspace(x, y, z, r)
            if (abs(cx-x) > 0.5 or abs(cy-y) > 0.5 or abs(cz-z) > 0.5 or abs(cr-r) > 0.5):
                self.get_logger().warn(
                    f"move_xyz: clamped ({x:.1f},{y:.1f},{z:.1f},{r:.1f}) "
                    f"-> ({cx:.1f},{cy:.1f},{cz:.1f},{cr:.1f})"
                )
            x, y, z, r = cx, cy, cz, cr
        try:
            self.dobot.move_to(x, y, z, r, wait=wait)
            return True
        except Exception as e1:
            self.get_logger().warn(f"move_to failed ({e1}), trying _set_ptp_cmd...")
        try:
            self.dobot._set_ptp_cmd(x, y, z, r, mode=2, wait=wait)
            return True
        except Exception as e2:
            self.get_logger().error(f"_set_ptp_cmd failed: {e2}")
            return False

    def get_pose_xyzr(self) -> Optional[Tuple[float, float, float, float]]:
        if self.dobot is None:
            return None
        try:
            p = self.dobot.pose()
            if isinstance(p, dict):
                return float(p["x"]), float(p["y"]), float(p["z"]), float(p.get("r", 0.0))
            if isinstance(p, (tuple, list)) and len(p) >= 4:
                return float(p[0]), float(p[1]), float(p[2]), float(p[3])
        except Exception as e:
            self.get_logger().error(f"pose() failed: {e}")
        return None

    def wait_for_move(self, tx: float, ty: float, tol_mm: float = 2.0, timeout_s: float = 8.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s and rclpy.ok():
            p = self.get_pose_xyzr()
            if p and float(np.hypot(p[0]-tx, p[1]-ty)) < tol_mm:
                return True
            time.sleep(0.05)
        p = self.get_pose_xyzr()
        if p:
            err = float(np.hypot(p[0]-tx, p[1]-ty))
            self.get_logger().warn(
                f"wait_for_move timeout: target=({tx:.2f},{ty:.2f}) "
                f"actual=({p[0]:.2f},{p[1]:.2f}) err={err:.2f}mm"
            )
        return False

    def goto_start_pose(self) -> Tuple[bool, str]:
        if self.dobot is None:
            return False, "Dobot not connected."
        ok, reason = self.is_pose_safe(self.start_x, self.start_y, self.start_z, self.start_r)
        if not ok:
            return False, f"Start pose not safe: {reason}"
        self.get_logger().info(f"[goto_start] XYZ=({self.start_x},{self.start_y},{self.start_z})")
        if not self.move_xyz(self.start_x, self.start_y, self.start_z, self.start_r, wait=True):
            return False, "move failed"
        self.wait_for_move(self.start_x, self.start_y, timeout_s=self.move_timeout)
        time.sleep(self.settle_s)
        return True, "At start pose."

    # ============================= Image input ==============================

    def _should_log_frame_event(self, count: int) -> bool:
        return count <= 5 or (count % 60 == 0)

    def _should_log_debug_event(self, count: int) -> bool:
        return count <= 3 or (count % 120 == 0)

    def _draw_base_debug_overlay(self, frame: np.ndarray) -> np.ndarray:
        debug = frame.copy()

        u_min, v_min, u_max, v_max = self.roi_rect
        roi_w = u_max - u_min
        roi_h = v_max - v_min
        c = self.center_frac

        cv2.rectangle(debug, (u_min, v_min), (u_max, v_max), (0, 220, 220), 2)
        cx0 = int(u_min + roi_w * (0.5 - c / 2))
        cy0 = int(v_min + roi_h * (0.5 - c / 2))
        cx1 = int(u_min + roi_w * (0.5 + c / 2))
        cy1 = int(v_min + roi_h * (0.5 + c / 2))
        cv2.rectangle(debug, (cx0, cy0), (cx1, cy1), (0, 255, 0), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        roi_mid_u = (u_min + u_max) // 2
        roi_mid_v = (v_min + v_max) // 2
        cv2.putText(debug, "L", (u_min + 4, roi_mid_v), font, 0.5, (0, 220, 220), 1)
        cv2.putText(debug, "R", (u_max - 20, roi_mid_v), font, 0.5, (0, 220, 220), 1)
        cv2.putText(debug, "T", (roi_mid_u, v_min + 14), font, 0.5, (0, 220, 220), 1)
        cv2.putText(debug, "B", (roi_mid_u, v_max - 4), font, 0.5, (0, 220, 220), 1)
        cv2.putText(debug, "C", (cx0 + 3, cy0 + 14), font, 0.45, (0, 255, 0), 1)
        cv2.putText(debug, "SERVO ROI", (u_min, max(15, v_min - 8)), font, 0.5, (0, 220, 220), 1)

        pu_min, pv_min, pu_max, pv_max = self.pick_roi_rect
        p_w = pu_max - pu_min
        p_h = pv_max - pv_min
        pcx0 = int(pu_min + p_w * (0.5 - c / 2))
        pcy0 = int(pv_min + p_h * (0.5 - c / 2))
        pcx1 = int(pu_min + p_w * (0.5 + c / 2))
        pcy1 = int(pv_min + p_h * (0.5 + c / 2))
        cv2.rectangle(debug, (pu_min, pv_min), (pu_max, pv_max), (255, 0, 255), 2)
        cv2.rectangle(debug, (pcx0, pcy0), (pcx1, pcy1), (255, 0, 255), 1)
        cv2.putText(debug, "PICK ROI", (pu_min, max(15, pv_min - 8)), font, 0.5, (255, 0, 255), 1)

        if self.u_star is not None and self.v_star is not None:
            cv2.drawMarker(
                debug,
                (int(self.u_star), int(self.v_star)),
                (255, 255, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=20,
                thickness=2,
            )
        return debug

    def publish_debug_frame(self, debug_img: np.ndarray, source: str = "") -> bool:
        if debug_img is None:
            self.get_logger().warn(f"[debug] publish skipped: image is None source={source}")
            return False
        try:
            img = debug_img
            if not isinstance(img, np.ndarray):
                self.get_logger().error(
                    f"[debug] publish skipped: expected ndarray, got {type(img)} source={source}"
                )
                return False
            if img.ndim == 2:
                self.get_logger().info(f"[debug] converting mono image to BGR before publish source={source}")
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.ndim == 3 and img.shape[2] == 4:
                self.get_logger().info(f"[debug] converting BGRA image to BGR before publish source={source}")
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif img.ndim != 3 or img.shape[2] != 3:
                self.get_logger().error(
                    f"[debug] publish skipped: unsupported image shape={img.shape} ndim={img.ndim} source={source}"
                )
                return False

            if img.dtype != np.uint8:
                self.get_logger().info(
                    f"[debug] converting dtype from {img.dtype} to uint8 before publish source={source}"
                )
                img = np.clip(img, 0, 255).astype(np.uint8)

            msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
            self.pub_debug.publish(msg)
            self._debug_publish_count += 1
            if self._should_log_debug_event(self._debug_publish_count):
                img_min = int(np.min(img))
                img_max = int(np.max(img))
                self.get_logger().info(
                    f"[debug] publish ok source={source} count={self._debug_publish_count} "
                    f"shape={img.shape} dtype={img.dtype} min={img_min} max={img_max}"
                )
            return True
        except Exception as e:
            self.get_logger().error(f"[debug] publish failed from source={source}: {e}")
            return False

    def on_image(self, msg: Image):
        try:
            self._image_msg_count += 1
            enc = (msg.encoding or "").lower()
            if enc == "rgb8":
                rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif enc == "bgr8":
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            else:
                frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            if self._should_log_frame_event(self._image_msg_count):
                self.get_logger().info(
                    f"[image] received frame count={self._image_msg_count} "
                    f"encoding={msg.encoding} shape={frame.shape} dtype={frame.dtype}"
                )

            with self._lock:
                self._latest_frame = frame
                self._latest_stamp = time.time()

            if self.u_star is None or self.v_star is None:
                # Use ROI center as the servo target, not raw image center.
                # If ROI hasn't been configured yet, fall back to image center.
                u_min, v_min, u_max, v_max = self.roi_rect
                roi_cx = (u_min + u_max) // 2
                roi_cy = (v_min + v_max) // 2
                h, w = frame.shape[:2]
                # Sanity check: ROI center should be inside the image
                if 0 < roi_cx < w and 0 < roi_cy < h:
                    self.u_star = roi_cx
                    self.v_star = roi_cy
                else:
                    self.u_star = w // 2
                    self.v_star = h // 2
                self.get_logger().info(
                    f"Servo target set to ROI center: ({self.u_star},{self.v_star})"
                )

            if self._detect_call_count == 0 and self._should_log_frame_event(self._image_msg_count):
                self.get_logger().info("[debug] detect_blocks not called yet; publishing base overlay only")
            debug = self._draw_base_debug_overlay(frame)
            self.publish_debug_frame(debug, source="on_image/base_overlay")

        except Exception as e:
            self.get_logger().warn(f"Image convert failed: {e}")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    # ============================= Vision ===================================

    def detect_red_candidates(self, frame: np.ndarray, apply_servo_roi: bool = True):
        self._detect_call_count += 1
        if self._should_log_frame_event(self._detect_call_count):
            self.get_logger().info(
                f"[detect] detect_blocks called count={self._detect_call_count} "
                f"shape={frame.shape} dtype={frame.dtype} apply_servo_roi={apply_servo_roi}"
            )
        debug = self._draw_base_debug_overlay(frame)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        ranges = {
            "red": [
                ((0, 100, 70), (10, 255, 255)),
                ((165, 100, 70), (180, 255, 255)),
            ],
        }
        label_colors = {"red": (0, 0, 255)}
        detections: List[BlockDetection] = []
        all_candidates: List[RedCandidate] = []
        inside_candidates: List[RedCandidate] = []
        outside_candidates: List[RedCandidate] = []

        font = cv2.FONT_HERSHEY_SIMPLEX

        # ---- Detect and gate by ROI ----
        for color, bands in ranges.items():
            mask = None
            for lo, hi in bands:
                m = cv2.inRange(hsv, np.array(lo), np.array(hi))
                mask = m if mask is None else cv2.bitwise_or(mask, m)

            mask = cv2.medianBlur(mask, 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                bx, by, bw, bh = cv2.boundingRect(cnt)
                M = cv2.moments(cnt)
                if abs(M["m00"]) > 1e-6:
                    bx_cx = int(M["m10"] / M["m00"])
                    bx_cy = int(M["m01"] / M["m00"])
                else:
                    bx_cx, bx_cy = bx + bw // 2, by + bh // 2

                if area < MIN_RED_AREA:
                    cv2.rectangle(debug, (bx, by), (bx + bw, by + bh), (0, 140, 255), 1)
                    cv2.putText(debug, f"small {area:.0f}", (bx, max(12, by - 4)), font, 0.4, (0, 140, 255), 1)
                    continue

                candidate = RedCandidate(
                    cx=bx_cx,
                    cy=bx_cy,
                    area=float(area),
                    bbox=(bx, by, bw, bh),
                    inside_servo_roi=self.is_in_roi(bx_cx, bx_cy),
                )
                all_candidates.append(candidate)

                # Gate: ignore blocks outside ROI
                if not candidate.inside_servo_roi:
                    # draw faint outline so user can see rejected detections
                    cv2.rectangle(debug, (bx, by), (bx + bw, by + bh), (80, 80, 80), 1)
                    cv2.circle(debug, (bx_cx, bx_cy), 4, (80, 80, 80), -1)
                    cv2.putText(debug, f"{area:.0f}", (bx, max(12, by - 4)), font, 0.4, (80, 80, 80), 1)
                    outside_candidates.append(candidate)
                    if not apply_servo_roi:
                        detections.append(BlockDetection(color, bx_cx, bx_cy, area))
                    continue

                inside_candidates.append(candidate)
                detections.append(BlockDetection(color, bx_cx, bx_cy, area))

                col = label_colors.get(color, (255, 255, 255))
                cv2.rectangle(debug, (bx, by), (bx + bw, by + bh), col, 2)
                cv2.circle(debug, (bx_cx, bx_cy), 5, (255, 255, 255), -1)

                # Label the region this detection belongs to
                region_label = self.select_region(float(bx_cx), float(bx_cy))
                cv2.putText(debug, region_label, (bx, by - 5), font, 0.5, col, 1)
                cv2.putText(debug, f"A:{area:.0f}", (bx, by + bh + 14), font, 0.4, col, 1)

        best_full_frame = max(all_candidates, key=lambda c: c.area) if all_candidates else None
        best_inside_roi = max(inside_candidates, key=lambda c: c.area) if inside_candidates else None
        best_outside_roi = max(outside_candidates, key=lambda c: c.area) if outside_candidates else None

        if best_outside_roi is not None:
            cv2.drawMarker(
                debug,
                (best_outside_roi.cx, best_outside_roi.cy),
                (0, 255, 255),
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=18,
                thickness=2,
            )
            cv2.putText(
                debug,
                "BEST_RED_OUTSIDE_ROI",
                (best_outside_roi.bbox[0], best_outside_roi.bbox[1] + best_outside_roi.bbox[3] + 28),
                font,
                0.4,
                (0, 255, 255),
                1,
            )

        summary = RedDetectionSummary(
            total_contours=len(contours) if 'contours' in locals() else 0,
            above_min_area=len(all_candidates),
            inside_servo_roi=len(inside_candidates),
            best_full_frame=best_full_frame,
            best_inside_roi=best_inside_roi,
            best_outside_roi=best_outside_roi,
        )
        return detections, debug, summary

    def detect_blocks(self, frame: np.ndarray):
        detections, debug, _summary = self.detect_red_candidates(frame, apply_servo_roi=True)
        return detections, debug

    def _annotate_calibration_full_frame_choice(
        self,
        debug: np.ndarray,
        candidate: RedCandidate,
    ) -> np.ndarray:
        annotated = debug.copy()
        bx, by, bw, bh = candidate.bbox
        label_color = (0, 255, 255) if not candidate.inside_servo_roi else (0, 255, 0)
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), label_color, 2)
        cv2.circle(annotated, (candidate.cx, candidate.cy), 6, label_color, -1)
        cv2.putText(
            annotated,
            "CALIB_FULL_FRAME_RED",
            (bx, max(18, by - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            label_color,
            1,
        )
        if not candidate.inside_servo_roi:
            cv2.putText(
                annotated,
                "OUTSIDE_SERVO_ROI_BUT_USED_FOR_CALIB",
                (bx, by + bh + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                label_color,
                1,
            )
        return annotated

    def get_best_red(
        self,
        frame: np.ndarray,
        return_details: bool = False,
        allow_outside_servo_roi: bool = False,
        calibration_full_frame: bool = False,
    ):
        apply_servo_roi = not calibration_full_frame
        detections, debug, summary = self.detect_red_candidates(frame, apply_servo_roi=apply_servo_roi)
        reds = [d for d in detections if d.color == "red"]
        if reds:
            reds.sort(key=lambda d: d.area, reverse=True)
            best = reds[0]
            source = "get_best_red"
            if calibration_full_frame and summary.best_full_frame is not None:
                debug = self._annotate_calibration_full_frame_choice(debug, summary.best_full_frame)
                if not summary.best_full_frame.inside_servo_roi:
                    self.get_logger().warn(
                        f"[calib] Using full-frame red contour outside servo_roi_rect={self.roi_rect} "
                        f"at ({summary.best_full_frame.cx},{summary.best_full_frame.cy}) "
                        f"area={summary.best_full_frame.area:.1f}"
                    )
                source = "get_best_red/calibration_full_frame"
            self.publish_debug_frame(debug, source=source)
            if return_details:
                if calibration_full_frame:
                    if summary.best_full_frame is not None and not summary.best_full_frame.inside_servo_roi:
                        return best, "full-frame calibration detection outside servo ROI", summary
                    return best, "full-frame calibration detection", summary
                return best, "accepted detection inside SERVO ROI", summary
            return best

        self.publish_debug_frame(debug, source="get_best_red")

        reason = "No red block: no accepted red contour inside SERVO ROI."
        if summary.total_contours == 0:
            reason = "No red block: no red contours found."
        elif summary.above_min_area == 0:
            reason = (
                f"No red block: {summary.total_contours} red contours found, "
                f"but all below MIN_RED_AREA={MIN_RED_AREA}."
            )
        elif summary.inside_servo_roi == 0:
            reason = (
                f"No red block: {summary.above_min_area} red contours found, "
                f"but all outside SERVO ROI={self.roi_rect}."
            )
            if allow_outside_servo_roi and summary.best_outside_roi is not None:
                c = summary.best_outside_roi
                self.get_logger().warn(
                    f"Using debug fallback: best red contour found outside SERVO ROI at "
                    f"({c.cx},{c.cy}) area={c.area:.1f}"
                )
                self.get_logger().warn(
                    "Calibration warning: red block detected outside SERVO ROI. "
                    "Consider adjusting ROI_RECT or the saved YAML ROI."
                )
                pad = 10
                bx, by, bw, bh = c.bbox
                suggested = (
                    min(self.roi_rect[0], max(0, bx - pad)),
                    min(self.roi_rect[1], max(0, by - pad)),
                    max(self.roi_rect[2], bx + bw + pad),
                    max(self.roi_rect[3], by + bh + pad),
                )
                self.get_logger().warn(f"Suggested SERVO ROI from current detection: {suggested}")

        if return_details:
            return None, reason, summary
        return None

    def get_stable_detection(
        self,
        n_samples: int = 5,
        interval_s: float = 0.1,
        return_details: bool = False,
        allow_outside_servo_roi: bool = False,
        calibration_full_frame: bool = False,
    ):
        cxs, cys, areas = [], [], []
        last_reason = "No frame available."
        sample_successes = 0
        no_contours = 0
        below_min = 0
        outside_roi = 0
        for _ in range(n_samples):
            frame = self.get_latest_frame()
            if frame is not None:
                d, reason, summary = self.get_best_red(
                    frame,
                    return_details=True,
                    allow_outside_servo_roi=allow_outside_servo_roi,
                    calibration_full_frame=calibration_full_frame,
                )
                last_reason = reason
                if d:
                    sample_successes += 1
                    cxs.append(d.cx); cys.append(d.cy); areas.append(d.area)
                else:
                    if summary.total_contours == 0:
                        no_contours += 1
                    elif summary.above_min_area == 0:
                        below_min += 1
                    elif summary.inside_servo_roi == 0:
                        outside_roi += 1
            time.sleep(interval_s)
        if len(cxs) < max(1, n_samples // 2):
            if sample_successes == 0:
                if no_contours == n_samples:
                    reason = "No red block: no red contours found."
                elif below_min == n_samples:
                    reason = (
                        f"No red block: red contours were found, but all below MIN_RED_AREA={MIN_RED_AREA}."
                    )
                elif calibration_full_frame:
                    reason = "No red block: no stable full-frame red contour was found for calibration."
                elif outside_roi == n_samples:
                    reason = (
                        f"No red block: red contours were found, but all outside active "
                        f"SERVO ROI={self.roi_rect}. The block is visible but outside the "
                        "current detection/calibration gate; check ROI_RECT or the saved YAML ROI."
                    )
                else:
                    reason = last_reason
            else:
                reason = f"No red block: detections were unstable across {n_samples} samples."
            if return_details:
                return None, reason, {
                    "sample_successes": sample_successes,
                    "no_contours_samples": no_contours,
                    "below_min_samples": below_min,
                    "outside_roi_samples": outside_roi,
                }
            return None
        det = BlockDetection("red",
                             int(round(float(np.mean(cxs)))),
                             int(round(float(np.mean(cys)))),
                             float(np.mean(areas)))
        if return_details:
            return det, "stable detection", {
                "sample_successes": sample_successes,
                "no_contours_samples": no_contours,
                "below_min_samples": below_min,
                "outside_roi_samples": outside_roi,
            }
        return det

    def _is_inside_or_near_pick_roi_rect(self, cx: int, cy: int, margin_px: int = SERVO_MARGIN_PX) -> bool:
        u_min, v_min, u_max, v_max = self.pick_roi_rect
        return (
            (u_min - margin_px) <= cx <= (u_max + margin_px) and
            (v_min - margin_px) <= cy <= (v_max + margin_px)
        )

    def _log_calibration_roi_mismatch_hint(self, summary: RedDetectionSummary, stage: str):
        c = summary.best_outside_roi
        if c is None:
            return
        if not self._is_inside_or_near_pick_roi_rect(c.cx, c.cy):
            return
        self.get_logger().warn(
            f"[calib] {stage}: visible red block at ({c.cx},{c.cy}) area={c.area:.1f} "
            f"is outside active servo_roi_rect={self.roi_rect} but inside/near "
            f"pick_roi_rect={self.pick_roi_rect}. Consider updating ROI_RECT or the saved YAML ROI."
        )

    # ============================= Calibration ==============================

    def _run_jacobian_at_current_pose(self) -> Tuple[bool, str, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Core Jacobian estimation routine.
        Robot must already be at the desired XY, z_calib.
        Returns (ok, msg, J, invJ).
        """
        if self.dobot is None:
            return False, "Dobot not connected.", None, None
        if self.get_latest_frame() is None:
            return False, "No camera frames yet on /image_raw.", None, None

        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "Could not read pose.", None, None
        x0, y0, _, r0 = pose
        require_pick_roi = self.is_in_pick_roi_xy(x0, y0, use_safe=True)

        if abs(y0) < self.y_singular_guard and not require_pick_roi:
            y0 = self.y_singular_guard if y0 >= 0 else -self.y_singular_guard
            if not self.move_xyz(x0, y0, self.z_calib, r0, wait=True):
                return False, "Failed Y singular guard nudge.", None, None

        sx = self.step_mm
        sy = self.step_mm

        # Baseline
        if not self.move_xyz(x0, y0, self.z_calib, r0, wait=True, auto_clamp=False, require_pick_roi=require_pick_roi):
            return False, "Failed move to z_calib.", None, None
        time.sleep(self.settle_s)

        d0, baseline_reason, baseline_stats = self.get_stable_detection(
            5,
            return_details=True,
            allow_outside_servo_roi=ALLOW_BASELINE_OUTSIDE_SERVO_ROI,
            calibration_full_frame=True,
        )
        if d0 is None:
            frame = self.get_latest_frame()
            if frame is not None:
                _detections, _debug, baseline_summary = self.detect_red_candidates(frame, apply_servo_roi=False)
                self._log_calibration_roi_mismatch_hint(baseline_summary, stage="baseline")
            self.get_logger().warn(
                f"[calib] Baseline detection failed: {baseline_reason} "
                f"stats={baseline_stats} min_red_area={MIN_RED_AREA} "
                f"lenient_calibration={LENIENT_CALIBRATION}"
            )
            return False, f"No red block at baseline: {baseline_reason}", None, None
        u0, v0 = d0.cx, d0.cy

        # X step
        if not self.move_xyz(x0 + sx, y0, self.z_calib, r0, wait=True, auto_clamp=False, require_pick_roi=require_pick_roi):
            return False, "Failed X step.", None, None
        time.sleep(self.settle_s)
        d1, x_reason, x_stats = self.get_stable_detection(
            5,
            return_details=True,
            allow_outside_servo_roi=True,
            calibration_full_frame=True,
        )
        if d1 is None:
            self.get_logger().warn(
                f"[calib] X-step detection failed: {x_reason} stats={x_stats} "
                f"(min_red_area={MIN_RED_AREA})"
            )
            return False, f"No red block after X step: {x_reason}", None, None
        u1, v1 = d1.cx, d1.cy

        self.move_xyz(x0, y0, self.z_calib, r0, wait=True, auto_clamp=False, require_pick_roi=require_pick_roi)
        time.sleep(self.settle_s)

        # Y step
        if not self.move_xyz(x0, y0 + sy, self.z_calib, r0, wait=True, auto_clamp=False, require_pick_roi=require_pick_roi):
            return False, "Failed Y step.", None, None
        time.sleep(self.settle_s)
        d2, y_reason, y_stats = self.get_stable_detection(
            5,
            return_details=True,
            allow_outside_servo_roi=True,
            calibration_full_frame=True,
        )
        if d2 is None:
            self.get_logger().warn(
                f"[calib] Y-step detection failed: {y_reason} stats={y_stats} "
                f"(min_red_area={MIN_RED_AREA})"
            )
            return False, f"No red block after Y step: {y_reason}", None, None
        u2, v2 = d2.cx, d2.cy

        self.move_xyz(x0, y0, self.z_calib, r0, wait=True, auto_clamp=False, require_pick_roi=require_pick_roi)
        time.sleep(self.settle_s)

        J = np.array([
            [(u1 - u0) / sx, (u2 - u0) / sy],
            [(v1 - v0) / sx, (v2 - v0) / sy],
        ], dtype=np.float32)

        det = float(np.linalg.det(J))
        if abs(det) < 1e-4:
            return False, f"Jacobian near singular det={det:.6f}", None, None

        invJ = np.linalg.inv(J).astype(np.float32)
        return True, f"J estimated at XY=({x0:.1f},{y0:.1f}) det={det:.4f}", J, invJ

    def _move_to_region_for_calib(self, region: str) -> Tuple[bool, str]:
        """
        Move directly to the robot-coordinate calibration point for a pick-ROI region.
        Calibration targets come from the SAFE pick ROI, not from the full workspace.
        """
        ok_cfg, msg_cfg = self.ensure_bounds_ready(require_pick_roi=True)
        if not ok_cfg:
            return False, msg_cfg
        if region not in self.pick_roi_calibration_points:
            return False, f"No pick-ROI calibration point defined for region '{region}'."

        target_x, target_y = self.pick_roi_calibration_points[region]
        ok_target, reason_target = self.validate_target_xy(target_x, target_y, require_pick_roi=True)
        if not ok_target:
            self.get_logger().error(f"[calib_{region}] Validation failed for calibration target: {reason_target}")
            return False, reason_target

        ok, msg = self.goto_start_pose()
        if not ok:
            return False, msg

        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "pose() failed."
        _, _, _, r = pose

        self.get_logger().info(
            f"[calib_{region}] pick-roi calibration target XY=({target_x:.2f},{target_y:.2f})"
        )
        if not self.move_xyz(target_x, target_y, self.z_calib, r, wait=True, auto_clamp=False, require_pick_roi=True):
            return False, f"Failed move to pick-ROI calibration point for region '{region}'."
        time.sleep(self.settle_s)
        return True, f"At pick-ROI calibration pose for region '{region}' XY=({target_x:.2f},{target_y:.2f})."

    def run_calibration_for_region(self, region: str) -> Tuple[bool, str]:
        """
        Full calibration for a single named region.
        Moves robot to region position, estimates J/invJ, stores in self.region_calibs.
        """
        self.get_logger().info(f"[calib_{region}] Starting calibration for region '{region}'...")

        ok, msg = self._move_to_region_for_calib(region)
        if not ok:
            return False, msg

        ok2, msg2, J, invJ = self._run_jacobian_at_current_pose()
        if not ok2 or J is None or invJ is None:
            return False, f"Jacobian estimation failed for region '{region}': {msg2}"

        pose = self.get_pose_xyzr()
        rx, ry = (float(pose[0]), float(pose[1])) if pose else (0.0, 0.0)

        self.region_calibs[region] = RegionCalib(
            name=region, J=J, invJ=invJ, robot_x=rx, robot_y=ry
        )

        # Keep legacy aliases pointing to center
        if region == "center":
            self.J    = J
            self.invJ = invJ
            self.A    = (-float(self.lambda_gain) * invJ).astype(np.float32)

        self.get_logger().info(f"[calib_{region}] Done. {msg2}")
        return True, f"Region '{region}' calibrated. {msg2}"

    def run_calibration(self) -> Tuple[bool, str]:
        """Legacy single-point calibration — maps to center region."""
        return self.run_calibration_for_region("center")

    def run_all_region_calibrations(self) -> Tuple[bool, str]:
        """
        Calibrate all 5 regions sequentially.
        Center must succeed first; others fall back to center invJ for positioning.
        """
        ok_cfg, msg_cfg = self.ensure_bounds_ready(require_pick_roi=True)
        if not ok_cfg:
            return False, msg_cfg

        messages = []
        self.get_logger().info(
            "[calib_all] pick-roi calibration points: " +
            ", ".join(
                f"{region}=({xy[0]:.2f},{xy[1]:.2f})"
                for region, xy in self.pick_roi_calibration_points.items()
            )
        )

        # Always do center first
        ordered = ["center"] + [r for r in REGION_NAMES if r != "center"]

        for region in ordered:
            ok, msg = self.run_calibration_for_region(region)
            messages.append(f"  {region}: {'OK' if ok else 'FAILED'} — {msg}")
            if not ok and region == "center":
                return False, f"Center calibration failed (required for others):\n" + "\n".join(messages)

            # Return to start between regions
            self.goto_start_pose()
            time.sleep(self.settle_s)

        ok_save, msg_save = self.autosave_calibration()
        summary = f"5-point calibration complete ({len(self.region_calibs)} regions).\n"
        summary += "\n".join(messages)
        summary += f"\n{msg_save}"
        return True, summary

    # ============================= Centering (multi-region) =================

    def center_over_block(self) -> Tuple[bool, str]:
        """
        Visual servo the block to (u_star, v_star).
        At each iteration, selects the calibration region based on the block's
        ABSOLUTE pixel position in the image (d.cx, d.cy) relative to the image
        center (u_star, v_star) — NOT the servo error magnitude. This keeps the
        region stable and prevents Jacobian switching mid-servo.
        Falls back to center/legacy invJ if a specific region is not calibrated.
        """
        if self.dobot is None:
            return False, "Dobot not connected."
        if not self.has_valid_calib():
            return False, "Not calibrated. Run /calib/start_center (or /calib/start_all)."
        if self.u_star is None or self.v_star is None:
            return False, "No image target yet."

        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "pose() failed."
        x, y, _, r = pose

        self.move_xyz(x, y, self.z_calib, r, wait=True)
        time.sleep(self.settle_s)

        if abs(y) < self.y_singular_guard and not self.is_in_pick_roi_xy(x, y, use_safe=True):
            y = self.y_singular_guard if y >= 0 else -self.y_singular_guard
            self.move_xyz(x, y, self.z_calib, r, wait=True)
            time.sleep(self.settle_s)

        best_err = 1e9
        best_xy = (x, y)

        for i in range(int(self.max_iters)):
            d = self.get_stable_detection(3)
            if d is None:
                return False, "Lost block."
            du = float(d.cx - self.u_star)
            dv = float(d.cy - self.v_star)
            err = float(np.hypot(du, dv))

            # Select region based on where the block IS in the image (absolute pixel
            # coords inside ROI), not the servo error.  This keeps the Jacobian stable.
            region = self.select_region(float(d.cx), float(d.cy))
            invJ_used = self._get_invJ_for_region(region)
            if invJ_used is None:
                return False, "No calibration available."
            A = (-float(self.lambda_gain) * invJ_used).astype(np.float32)

            self.get_logger().info(
                f"[center] iter={i} region={region} e=({du:.1f},{dv:.1f}) "
                f"|e|={err:.1f}px XY=({x:.1f},{y:.1f})"
            )

            if err < best_err:
                best_err = err
                best_xy = (x, y)

            if err <= float(self.stop_px):
                return True, f"Centered: |e|={err:.1f}px (region={region})"

            dxy = A @ np.array([du, dv], dtype=np.float32)
            dx, dy = float(dxy[0]), float(dxy[1])
            mag = float(np.hypot(dx, dy))
            if mag > float(self.max_step_servo):
                dx *= float(self.max_step_servo) / mag
                dy *= float(self.max_step_servo) / mag

            nx, ny = x + dx, y + dy
            ok_step, reason_step = self.validate_target_xy(nx, ny, require_pick_roi=False)
            if not ok_step:
                return False, f"Centering rejected unsafe target XY=({nx:.2f},{ny:.2f}): {reason_step}"
            self.move_xyz(nx, ny, self.z_calib, r, wait=True)
            x, y = nx, ny
            time.sleep(0.2)

        bx, by = best_xy
        self.move_xyz(bx, by, self.z_calib, r, wait=True)
        return False, f"Max iters reached. Best |e|={best_err:.1f}px"

    # ============================= Teach Z ==================================

    def teach_z_after_center(self) -> Tuple[bool, str]:
        if self.dobot is None:
            return False, "Dobot not connected."
        if not self.has_valid_calib():
            return False, "Not calibrated."

        ok, msg = self.goto_start_pose()
        if not ok:
            return False, msg

        ok, msg = self.center_over_block()
        if not ok:
            return False, msg

        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "pose() failed after centering."
        x, y, _, r = pose

        z = float(self.z_safe_teach)
        self.get_logger().info(f"[z_teach] Moving to Z_SAFE={z:.1f}...")
        if not self.move_xyz(x, y, z, r, wait=True):
            return False, "Failed move to Z_SAFE."
        time.sleep(self.settle_s)

        z_floor = float(self.ws_z_min + self.z_min_margin)
        step = float(self.z_step_teach)

        self.get_logger().info("[z_teach] Stepping DOWN. Type 's' then Enter to STOP and save z_pick.")
        while rclpy.ok():
            if self._stdin_has_line():
                line = sys.stdin.readline().strip().lower()
                if line == "s":
                    final = self.get_pose_xyzr()
                    if final is None:
                        return False, "Stopped but pose() failed."
                    fx, fy, fz, fr = final
                    self.z_pick = float(fz)
                    ok_save, msg_save = self.autosave_calibration()
                    self.get_logger().info(f"[z_teach] Saved z_pick={self.z_pick:.2f}. {msg_save}")
                    return True, f"Saved z_pick={self.z_pick:.2f} at XY=({fx:.2f},{fy:.2f})"

            next_z = z - step
            if next_z <= z_floor:
                final = self.get_pose_xyzr()
                if final:
                    fx, fy, fz, _ = final
                    self.get_logger().warn(
                        f"[z_teach] SAFETY STOP at z_floor={z_floor:.1f}. Pose Z={fz:.2f}")
                return False, f"Safety stop at z_floor={z_floor:.1f}"
            z = next_z
            self.get_logger().info(f"[z_teach] Z={z:.1f}")
            self.move_xyz(x, y, z, r, wait=True)
            time.sleep(0.25)

        return False, "ROS shutdown."

    # ============================= Teach TCP ================================

    def teach_tcp_offset(self) -> Tuple[bool, str]:
        if self.dobot is None:
            return False, "Dobot not connected."
        if not self.has_valid_calib():
            return False, "Not calibrated."

        ok, msg = self.goto_start_pose()
        if not ok:
            return False, msg

        # Capture the region BEFORE centering — this reflects where the block is
        # physically placed in the workspace, not where it ends up after servo.
        d_before = self.get_stable_detection(3)
        if d_before is not None:
            start_region = self.select_region(float(d_before.cx), float(d_before.cy))
        else:
            start_region = "center"
        self.get_logger().info(f"[tcp_teach] Block pre-centering region: '{start_region}'")

        ok, msg = self.center_over_block()
        if not ok:
            return False, msg

        pose_center = self.get_pose_xyzr()
        if pose_center is None:
            return False, "pose() failed after centering."
        x_center, y_center, _, r = pose_center
        self.get_logger().info(f"[tcp_teach] Center pose XY=({x_center:.2f},{y_center:.2f})")

        z_tcp = float(self.z_pick + self.z_tcp_offset)
        ok_xy, reason_xy = self.validate_target_xy(x_center, y_center, require_pick_roi=False)
        ok_pose, reason_pose = self.is_pose_safe(x_center, y_center, z_tcp, r, require_pick_roi=False)
        self.get_logger().info(
            f"[tcp_teach] Moving to z_tcp={z_tcp:.2f} "
            f"(z_pick={self.z_pick:.2f} + {self.z_tcp_offset:.1f})"
        )
        self.get_logger().info(
            f"[tcp_teach] precheck x_center={x_center:.2f} y_center={y_center:.2f} "
            f"z_pick={self.z_pick:.2f} z_tcp_offset={self.z_tcp_offset:.2f} z_tcp={z_tcp:.2f}"
        )
        self.get_logger().info(
            f"[tcp_teach] validate_target_xy(require_pick_roi=False) -> ok={ok_xy} reason='{reason_xy}'"
        )
        self.get_logger().info(
            f"[tcp_teach] is_pose_safe(require_pick_roi=False) -> ok={ok_pose} reason='{reason_pose}'"
        )
        if not ok_xy:
            self.get_logger().warn(f"[tcp_teach] XY validation failed before z_tcp move: {reason_xy}")
            return False, f"Failed move to z_tcp: {reason_xy}"
        if not ok_pose:
            self.get_logger().warn(f"[tcp_teach] pose safety failed before z_tcp move: {reason_pose}")
            return False, f"Failed move to z_tcp: {reason_pose}"
        if not self.move_xyz(x_center, y_center, z_tcp, r, wait=True, auto_clamp=False, require_pick_roi=False):
            return False, f"Failed move to z_tcp: {reason_pose or reason_xy or 'move_xyz rejected'}"
        self.wait_for_move(x_center, y_center, timeout_s=self.move_timeout)
        time.sleep(self.settle_s)

        step = float(self.tcp_step_mm)

        self.get_logger().info(
            "[tcp_teach] NUDGE MODE (command + Enter):\n"
            "  w:+Y  s:-Y  a:-X  d:+X\n"
            "  q:step/2  e:step*2\n"
            "  p:print pose\n"
            "  x:save tcp offsets + exit\n"
        )

        while rclpy.ok():
            if not self._stdin_has_line():
                time.sleep(0.05)
                continue

            cmd = sys.stdin.readline().strip().lower()
            if cmd == "":
                continue

            # Always read ACTUAL pose, never trust old local x/y
            p_now = self.get_pose_xyzr()
            if p_now is None:
                return False, "pose() failed during tcp teach."
            x_now, y_now, z_now, r_now = p_now

            if cmd == "p":
                self.get_logger().info(
                    f"[tcp_teach] Pose: XYZ=({x_now:.2f},{y_now:.2f},{z_now:.2f}) step={step:.2f}"
                )
                continue

            if cmd == "q":
                step = max(self.tcp_step_min, step * 0.5)
                self.get_logger().info(f"[tcp_teach] step={step:.2f}")
                continue

            if cmd == "e":
                step = min(self.tcp_step_max, step * 2.0)
                self.get_logger().info(f"[tcp_teach] step={step:.2f}")
                continue

            if cmd == "x":
                off_x = float(x_now - x_center)
                off_y = float(y_now - y_center)

                self.tcp_offset_x = off_x
                self.tcp_offset_y = off_y
                self.tcp_offsets_by_region[start_region] = (off_x, off_y)
                ok_save, msg_save = self.autosave_calibration()

                return True, (
                    f"Saved tcp_offset_x={off_x:+.2f} tcp_offset_y={off_y:+.2f} "
                    f"for region='{start_region}' at z={z_now:.2f}. {msg_save}"
                )

            dx, dy = 0.0, 0.0
            if cmd == "w":
                dy = +step
            elif cmd == "s":
                dy = -step
            elif cmd == "a":
                dx = -step
            elif cmd == "d":
                dx = +step
            else:
                self.get_logger().warn("[tcp_teach] Unknown cmd. Use w/a/s/d/q/e/p/x")
                continue

            target_x = x_now + dx
            target_y = y_now + dy

            self.get_logger().info(
                f"[tcp_teach] cmd={cmd} actual=({x_now:.2f},{y_now:.2f}) "
                f"target=({target_x:.2f},{target_y:.2f}) step={step:.2f}"
            )

            ok_valid, reason_valid = self.validate_target_xy(target_x, target_y, require_pick_roi=False)
            if not ok_valid:
                self.get_logger().warn(f"[tcp_teach] validation failed: {reason_valid}")
                continue

            ok_pose_step, reason_pose_step = self.is_pose_safe(
                target_x, target_y, z_tcp, r_now, require_pick_roi=False
            )
            if not ok_pose_step:
                self.get_logger().warn(f"[tcp_teach] pose safety failed: {reason_pose_step}")
                continue

            ok_move = self.move_xyz(
                target_x, target_y, z_tcp, r_now, wait=True, auto_clamp=False, require_pick_roi=False
            )
            if not ok_move:
                self.get_logger().warn("[tcp_teach] move failed, pose unchanged.")
                continue

            self.wait_for_move(target_x, target_y, timeout_s=self.move_timeout)
            time.sleep(0.15)

            p_after = self.get_pose_xyzr()
            if p_after is not None:
                self.get_logger().info(
                    f"[tcp_teach] actual after move = ({p_after[0]:.2f},{p_after[1]:.2f},{p_after[2]:.2f})"
                )

        return False, "ROS shutdown."

    # ============================= Pick pipeline ============================

    def pick_prepare(self) -> Tuple[bool, str]:
        if self.dobot is None:
            return False, "Dobot not connected."
        if not self.has_valid_calib():
            return False, "Not calibrated."

        ok, msg = self.goto_start_pose()
        if not ok:
            return False, msg

        # Determine block's workspace region BEFORE centering.
        # After center_over_block() the block will be near image center and
        # region detection would almost always return "center" — wrong.
        d_before = self.get_stable_detection(3)
        region_before = "center"
        if d_before is not None:
            region_before = self.select_region(float(d_before.cx), float(d_before.cy))
        self.get_logger().info(f"[pick_prepare] Block pre-centering region: '{region_before}'")

        ok, msg = self.center_over_block()
        if not ok:
            return False, msg

        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "pose() failed after centering."

        x_center, y_center, _, r = pose

        tcp_x, tcp_y = self.get_tcp_offset_for_region(region_before)
        x_tool = x_center + tcp_x
        y_tool = y_center + tcp_y

        self.get_logger().info(
            f"[pick_prepare] Camera XY=({x_center:.2f},{y_center:.2f}) "
            f"region={region_before} tcp=({tcp_x:+.2f},{tcp_y:+.2f}) "
            f"-> Tool XY=({x_tool:.2f},{y_tool:.2f})"
        )

        ok_target, reason_target = self.validate_target_xy(x_tool, y_tool, require_pick_roi=True)
        if not ok_target:
            return False, f"Pick target rejected: {reason_target}"

        if not self.move_xyz(x_tool, y_tool, float(self.z_safe), r, wait=True, auto_clamp=False, require_pick_roi=True):
            return False, "Failed move to tool-centered z_safe."

        time.sleep(self.settle_s)
        return True, f"At tool-centered pose (z_safe={self.z_safe:.2f})"

    def pick_go_down(self) -> Tuple[bool, str]:
        pose = self.get_pose_xyzr()
        if pose is None:
            return False, "pose() failed."
        x, y, _, r = pose
        ok_target, reason_target = self.validate_target_xy(x, y, require_pick_roi=True)
        if not ok_target:
            return False, f"Pick descent rejected: {reason_target}"
        if not self.move_xyz(x, y, float(self.z_pick), r, wait=True, auto_clamp=False, require_pick_roi=True):
            return False, "Failed move to z_pick."
        return True, f"At z_pick={self.z_pick:.2f}"

    def get_tcp_offset_for_region(self, region: str) -> Tuple[float, float]:
        """
        Return (tcp_offset_x, tcp_offset_y) for the given region.
        Falls back through: per-region dict -> center region -> scalar.
        """
        if region in self.tcp_offsets_by_region:
            ox, oy = self.tcp_offsets_by_region[region]
            if region == "right":
                tuned_x = float(ox) + float(self.right_tune_x)
                tuned_y = float(oy) + float(self.right_tune_y)
                self.get_logger().info(
                    f"[tcp] region=right base=({float(ox):+.2f},{float(oy):+.2f}) "
                    f"tune=({self.right_tune_x:+.2f},{self.right_tune_y:+.2f}) "
                    f"final=({tuned_x:+.2f},{tuned_y:+.2f})"
                )
                return tuned_x, tuned_y
            return float(ox), float(oy)
        if "center" in self.tcp_offsets_by_region:
            ox, oy = self.tcp_offsets_by_region["center"]
            return float(ox), float(oy)
        return float(self.tcp_offset_x), float(self.tcp_offset_y)

    # ============================= Service handlers =========================

    # ---- Legacy single-point ----

    def on_calib_start(self, req, res):
        """Legacy: maps to center-region calibration."""
        if self.has_valid_calib():
            res.success = True
            res.message = "Calibration already in memory. Skipping."
            return res

        ok, msg = self.load_calib_if_exists()
        if ok:
            res.success = True
            res.message = f"{msg}. Skipping recalibration."
            return res

        ok_start, msg_start = self.goto_start_pose()
        if not ok_start:
            res.success = False; res.message = msg_start
            return res

        okc, msgc = self.run_calibration_for_region("center")
        if not okc:
            res.success = False; res.message = msgc
            return res

        oks, msgs = self.autosave_calibration()
        res.success = True
        res.message = f"{msgc}. {msgs if oks else 'Save failed.'}"
        return res

    def on_calib_save(self, req, res):
        ok, msg = self.autosave_calibration()
        res.success = bool(ok); res.message = msg
        return res

    def on_calib_load(self, req, res):
        ok, msg = self.load_calib_if_exists()
        res.success = bool(ok); res.message = msg
        return res

    def on_center_start(self, req, res):
        ok, msg = self.goto_start_pose()
        if not ok:
            res.success = False; res.message = msg
            return res
        ok2, msg2 = self.center_over_block()
        res.success = bool(ok2); res.message = msg2
        return res

    def on_goto_start(self, req, res):
        ok, msg = self.goto_start_pose()
        res.success = bool(ok); res.message = msg
        return res

    def on_z_teach(self, req, res):
        ok, msg = self.teach_z_after_center()
        res.success = bool(ok); res.message = msg
        return res

    def on_tcp_teach(self, req, res):
        ok, msg = self.teach_tcp_offset()
        res.success = bool(ok); res.message = msg
        return res

    def on_pick_prepare(self, req, res):
        ok, msg = self.pick_prepare()
        res.success = bool(ok); res.message = msg
        return res

    def on_pick_go_down(self, req, res):
        ok, msg = self.pick_go_down()
        res.success = bool(ok); res.message = msg
        return res

    # ---- Per-region calibration ----

    def _calib_region_handler(self, region: str, req, res):
        ok_start, msg_start = self.goto_start_pose()
        if not ok_start:
            res.success = False; res.message = msg_start
            return res
        ok, msg = self.run_calibration_for_region(region)
        if ok:
            oks, msgs = self.autosave_calibration()
            res.message = f"{msg}. {msgs if oks else 'Save failed.'}"
        else:
            res.message = msg
        res.success = bool(ok)
        return res

    def on_calib_start_center(self, req, res):
        return self._calib_region_handler("center", req, res)

    def on_calib_start_left(self, req, res):
        return self._calib_region_handler("left", req, res)

    def on_calib_start_right(self, req, res):
        return self._calib_region_handler("right", req, res)

    def on_calib_start_top(self, req, res):
        return self._calib_region_handler("top", req, res)

    def on_calib_start_bottom(self, req, res):
        return self._calib_region_handler("bottom", req, res)

    def on_calib_start_all(self, req, res):
        ok_start, msg_start = self.goto_start_pose()
        if not ok_start:
            res.success = False; res.message = msg_start
            return res
        ok, msg = self.run_all_region_calibrations()
        res.success = bool(ok); res.message = msg
        return res

# ===========================================================================
# Main
# ===========================================================================

def main():
    rclpy.init()
    node = EyeInHandCalibrator()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
