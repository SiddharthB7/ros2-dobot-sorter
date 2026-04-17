#!/usr/bin/env python3
"""ROS service-controlled Dobot block sorter.

This node intentionally preserves the working hardware script's constants,
vision logic, camera handling, motion sequence, stack tracking, and pick/place
behavior. ROS is used only to replace the original keyboard controls with
services and a timer-driven loop.
"""

import json
import threading
import time
from typing import Optional

import cv2
import rclpy
from pydobot import Dobot
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger


# ============================================================
# CONFIGURATION (preserved from working hardware script)
# ============================================================

DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_CAM_INDEX = 2

HOME = (233.3, -8.7, 8.4, -2.1)

SAFE_Z = 96.3
PICK_Z = -25.5
CUBE_HEIGHT = 18.0

STABLE_TIME = 5
PICK_DELAY = 4.0

DROP_POINTS = {
    "red": (197.1, -104.6, -25.0, -28.0),
    "green": (297.3, 127.2, -25.0, 23.1),
    "blue": (299.4, -117.9, -25.0, -21.5),
    "yellow": (216.7, 126.8, -25.0, 30.3),
}

PICK_POINTS = [
    (261.3, -22.5, -24.0, -5.0),
    (259.8, 0.5, -21.5, 0.0),
    (261.3, 23.5, -24.0, 5.1),
    (286.2, -24.6, -25.1, -5.0),
    (285.2, 0.5, -22.5, 0.0),
    (289.3, 26.0, -23.1, 5.1),
    (311.8, -23.2, -23.2, -4.3),
    (312.6, 0.5, -23.1, 0.0),
    (311.7, 24.1, -23.2, 4.4),
]

COLOR_RANGES = {
    "red1": ((0, 120, 70), (10, 255, 255)),
    "red2": ((170, 120, 70), (180, 255, 255)),
    "green": ((35, 70, 70), (85, 255, 255)),
    "blue": ((95, 80, 70), (130, 255, 255)),
    "yellow": ((20, 100, 100), (35, 255, 255)),
}

BOX_X1, BOX_Y1, BOX_X2, BOX_Y2 = 120, 60, 520, 420
WINDOW_NAME = "SMART DOBOT SORTING"

STATUS_STOPPED = "stopped"
STATUS_PAUSED = "paused"
STATUS_RUNNING = "running"


class BlockSorterNode(Node):
    def __init__(self) -> None:
        super().__init__("block_sorter")

        self._cbg = ReentrantCallbackGroup()
        self._state_lock = threading.RLock()
        self._tick_lock = threading.Lock()
        self._frame_lock = threading.Lock()

        self.device: Optional[Dobot] = None
        self.cap = None
        self.camera_connected = False
        self.robot_connected = False
        self.window_enabled = True
        self.last_frame = None
        self.latest_frame = None
        self.last_grid_colors = [None] * 9
        self.last_ready = [False] * 9

        self.stack_count = {"red": 0, "green": 0, "blue": 0, "yellow": 0}
        self.total_picked = 0
        self.picked = [False] * 9
        self.stable_start = [None] * 9
        self.last_pick_time = 0.0
        self.running = False
        self.status = STATUS_STOPPED

        self.declare_parameter("port", DEFAULT_PORT)
        self.declare_parameter("camera_index", DEFAULT_CAM_INDEX)
        self.declare_parameter("camera_backend", "v4l2")
        self.declare_parameter("show_debug_window", True)

        self.port = str(self.get_parameter("port").value)
        self.camera_index = int(self.get_parameter("camera_index").value)
        self.camera_backend = str(self.get_parameter("camera_backend").value).lower()
        self.show_debug_window = bool(self.get_parameter("show_debug_window").value)

        self._connect_camera()
        self._connect_robot()

        if self.show_debug_window:
            threading.Thread(target=self._display_loop, daemon=True).start()

        self.create_service(Trigger, "/sorter/start", self._on_start, callback_group=self._cbg)
        self.create_service(Trigger, "/sorter/pause", self._on_pause, callback_group=self._cbg)
        self.create_service(Trigger, "/sorter/stop", self._on_stop, callback_group=self._cbg)
        self.create_service(Trigger, "/sorter/go_home", self._on_go_home, callback_group=self._cbg)
        self.create_service(
            Trigger,
            "/sorter/reset_counters",
            self._on_reset_counters,
            callback_group=self._cbg,
        )
        self.create_service(
            Trigger,
            "/sorter/get_status",
            self._on_get_status,
            callback_group=self._cbg,
        )
        self.create_service(
            Trigger,
            "/sorter/pick_next_ready",
            self._on_pick_next_ready,
            callback_group=self._cbg,
        )

        self.timer = self.create_timer(0.05, self._tick, callback_group=self._cbg)

        self.get_logger().info(
            "Block sorter ready. Services: "
            "/sorter/start, /sorter/pause, /sorter/stop, /sorter/go_home, "
            "/sorter/reset_counters, /sorter/get_status, /sorter/pick_next_ready"
        )

    # ============================================================
    # HARDWARE HELPERS
    # ============================================================

    def _connect_camera(self) -> None:
        try:
            if self.camera_backend == "v4l2" and hasattr(cv2, "CAP_V4L2"):
                self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            elif self.camera_backend == "dshow" and hasattr(cv2, "CAP_DSHOW"):
                self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.camera_index)

            if self.cap is not None:
                self.cap.set(3, 640)
                self.cap.set(4, 480)
                self.camera_connected = bool(self.cap.isOpened())
            else:
                self.camera_connected = False
        except Exception as exc:
            self.cap = None
            self.camera_connected = False
            self.get_logger().error(
                f"Failed to open camera index {self.camera_index}: {exc}"
            )

        if self.camera_connected:
            self.get_logger().info(
                f"Camera connected on index {self.camera_index} using backend "
                f"{self.camera_backend}"
            )
        else:
            self.get_logger().warn(
                f"Camera not connected on index {self.camera_index} "
                f"(backend {self.camera_backend})"
            )

    def _connect_robot(self) -> None:
        try:
            self.device = Dobot(port=self.port, verbose=False)
            self.device.speed(120, 120)
            self._move(*HOME)
            self.robot_connected = True
            self.get_logger().info(f"Connected Dobot on {self.port}")
        except Exception as exc:
            self.device = None
            self.robot_connected = False
            self.get_logger().error(f"Failed to connect Dobot on {self.port}: {exc}")

    def _move(self, x: float, y: float, z: float, r: float) -> None:
        if self.device is None:
            raise RuntimeError("Dobot is not connected")
        self.device.move_to(x, y, z, r, wait=True)

    def _suction(self, state: bool = True) -> None:
        if self.device is None:
            raise RuntimeError("Dobot is not connected")
        self.device.suck(state)

    def _beep(self) -> None:
        try:
            import winsound  # type: ignore

            winsound.Beep(1200, 150)
        except Exception:
            self.get_logger().debug("Beep skipped: winsound is unavailable on this platform")

    # ============================================================
    # COLOR DETECTION (preserved from working hardware script)
    # ============================================================

    def detect_color_hsv(self, roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        total = roi.shape[0] * roi.shape[1]

        masks = {
            "red": cv2.inRange(hsv, *COLOR_RANGES["red1"])
            + cv2.inRange(hsv, *COLOR_RANGES["red2"]),
            "green": cv2.inRange(hsv, *COLOR_RANGES["green"]),
            "blue": cv2.inRange(hsv, *COLOR_RANGES["blue"]),
            "yellow": cv2.inRange(hsv, *COLOR_RANGES["yellow"]),
        }

        for color, mask in masks.items():
            if cv2.countNonZero(mask) / total > 0.18:
                return color

        return None

    # ============================================================
    # ROS SERVICES
    # ============================================================

    def _on_start(self, _request, response):
        with self._state_lock:
            if not self.robot_connected or not self.camera_connected:
                response.success = False
                response.message = self._status_json("Cannot start sorter")
                return response
            self.running = True
            self.status = STATUS_RUNNING
        self.get_logger().info("STARTED")
        response.success = True
        response.message = self._status_json("Sorter started")
        return response

    def _on_pause(self, _request, response):
        with self._state_lock:
            self.running = False
            self.status = STATUS_PAUSED
        self.get_logger().info("PAUSED")
        response.success = True
        response.message = self._status_json("Sorter paused")
        return response

    def _on_stop(self, _request, response):
        with self._state_lock:
            self.running = False
            self.status = STATUS_STOPPED
        ok, message = self._safe_stop()
        response.success = ok
        response.message = self._status_json(message)
        return response

    def _on_go_home(self, _request, response):
        ok, message = self._go_home()
        response.success = ok
        response.message = self._status_json(message)
        return response

    def _on_reset_counters(self, _request, response):
        with self._state_lock:
            self.stack_count = {"red": 0, "green": 0, "blue": 0, "yellow": 0}
            self.total_picked = 0
        response.success = True
        response.message = self._status_json("Counters reset")
        return response

    def _on_get_status(self, _request, response):
        response.success = True
        response.message = self._status_json("status")
        return response

    def _on_pick_next_ready(self, _request, response):
        if not self.robot_connected:
            response.success = False
            response.message = self._status_json("Dobot is not connected")
            return response

        if not self.camera_connected:
            response.success = False
            response.message = self._status_json("Camera is not connected")
            return response

        if not self._tick_lock.acquire(blocking=False):
            response.success = False
            response.message = self._status_json("Sorter is busy")
            return response

        try:
            picked_color = self._process_frame_and_pick(force_pick=True)
        finally:
            self._tick_lock.release()

        if picked_color is None:
            response.success = False
            response.message = self._status_json("No ready cell available to pick")
            return response

        response.success = True
        response.message = self._status_json(f"Picked {picked_color}")
        return response

    # ============================================================
    # MAIN LOOP (timer-driven replacement for while True)
    # ============================================================

    def _tick(self) -> None:
        if not self._tick_lock.acquire(blocking=False):
            return

        try:
            self._process_frame_and_pick(force_pick=False)
            time.sleep(0.01)
        except Exception as exc:
            self.get_logger().error(f"Sorter loop error: {exc}")
        finally:
            self._tick_lock.release()

    def _process_frame_and_pick(self, force_pick: bool = False):
        if self.cap is None:
            self.camera_connected = False
            return None

        ret, frame = self.cap.read()
        self.camera_connected = bool(ret)
        if not ret:
            return None

        frame = cv2.rotate(frame, cv2.ROTATE_180)
        self.last_frame = frame.copy()

        cell_w = (BOX_X2 - BOX_X1) // 3
        cell_h = (BOX_Y2 - BOX_Y1) // 3

        grid_colors = [None] * 9
        ready = [False] * 9
        idx = 0

        with self._state_lock:
            running = self.running

        for r in range(3):
            for c in range(3):
                x1 = BOX_X1 + c * cell_w
                y1 = BOX_Y1 + r * cell_h
                x2 = x1 + cell_w
                y2 = y1 + cell_h

                roi = frame[y1:y2, x1:x2]
                color = self.detect_color_hsv(roi)
                grid_colors[idx] = color

                if color is None:
                    self.picked[idx] = False
                    self.stable_start[idx] = None

                if (running or force_pick) and color:
                    if self.stable_start[idx] is None:
                        self.stable_start[idx] = time.time()
                    elif time.time() - self.stable_start[idx] >= STABLE_TIME:
                        ready[idx] = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

                if color:
                    cv2.putText(
                        frame,
                        color.upper(),
                        (x1 + 8, y1 + 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

                if ready[idx]:
                    cv2.putText(
                        frame,
                        "READY",
                        (x1 + 8, y2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

                idx += 1

        self.last_grid_colors = list(grid_colors)
        self.last_ready = list(ready)
        self._draw_status(frame)
        with self._frame_lock:
            self.latest_frame = frame.copy()

        if not (running or force_pick):
            return None

        for i in range(9):
            if self.picked[i] or not ready[i]:
                continue

            if time.time() - self.last_pick_time < PICK_DELAY:
                continue

            color = grid_colors[i]
            self.last_pick_time = time.time()
            self.get_logger().info(f"PICK: {color}")
            self._pick_and_place(i, color)
            return color

        return None

    def _draw_status(self, frame) -> None:
        y0 = 25
        cv2.putText(
            frame,
            f"TOTAL PICKED : {self.total_picked}",
            (10, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        y0 += 30
        for col, val in self.stack_count.items():
            cv2.putText(
                frame,
                f"{col.upper()} : {val}",
                (10, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            y0 += 28

        with self._state_lock:
            status = self.status.upper()

        cv2.putText(
            frame,
            f"STATUS : {status}",
            (360, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if status == STATUS_RUNNING.upper() else (0, 0, 255),
            2,
        )

    def _display_loop(self) -> None:
        while rclpy.ok() and self.window_enabled and self.show_debug_window:
            frame = None
            with self._frame_lock:
                if self.latest_frame is not None:
                    frame = self.latest_frame.copy()
            try:
                if frame is not None:
                    cv2.imshow(WINDOW_NAME, frame)
                cv2.waitKey(1)
            except cv2.error:
                self.window_enabled = False
                self.get_logger().warn(
                    "OpenCV display unavailable; continuing without GUI window"
                )
                break
            time.sleep(0.01)

    # ============================================================
    # PICK / PLACE LOGIC (preserved from working hardware script)
    # ============================================================

    def _pick_and_place(self, index: int, color: str) -> None:
        px, py, _pick_point_z, pr = PICK_POINTS[index]
        dx, dy, base_z, dr = DROP_POINTS[color]
        place_z = base_z + self.stack_count[color] * CUBE_HEIGHT

        self._move(px, py, SAFE_Z, pr)
        self._move(px, py, PICK_Z, pr)

        self._suction(True)
        time.sleep(0.4)

        self._move(px, py, SAFE_Z, pr)

        self._move(dx, dy, SAFE_Z, dr)
        self._move(dx, dy, place_z, dr)

        self._suction(False)
        time.sleep(0.3)

        self._move(dx, dy, SAFE_Z, dr)
        self._move(*HOME)

        self.stack_count[color] += 1
        self.total_picked += 1
        self.picked[index] = True
        self.stable_start[index] = None

        self._beep()

        if self.stack_count[color] >= 5:
            self.get_logger().info(f"{color.upper()} STACK FULL -> RESET")
            for _ in range(3):
                self._beep()
                time.sleep(0.2)
            time.sleep(2)
            self.stack_count[color] = 0

    # ============================================================
    # SAFETY / STATUS HELPERS
    # ============================================================

    def _go_home(self):
        if not self.robot_connected:
            return False, "Dobot is not connected"
        try:
            self._move(*HOME)
            return True, "Moved home"
        except Exception as exc:
            return False, f"Failed to move home: {exc}"

    def _safe_stop(self):
        if not self.robot_connected:
            return False, "Dobot is not connected"
        with self._tick_lock:
            try:
                self._suction(False)
            except Exception:
                pass
            try:
                self._move(*HOME)
                return True, "Sorter stopped safely"
            except Exception as exc:
                return False, f"Stop requested but failed to move home: {exc}"

    def _status_payload(self, note: str):
        with self._state_lock:
            return {
                "note": note,
                "status": self.status,
                "running": self.running,
                "total_picked": self.total_picked,
                "stack_count": dict(self.stack_count),
                "robot_connected": self.robot_connected,
                "camera_connected": self.camera_connected,
            }

    def _status_json(self, note: str) -> str:
        return json.dumps(self._status_payload(note))

    # ============================================================
    # CLEANUP
    # ============================================================

    def destroy_node(self):
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        try:
            if self.device is not None:
                try:
                    self.device.suck(False)
                except Exception:
                    pass
                self.device.close()
        except Exception:
            pass

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BlockSorterNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
