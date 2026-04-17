#!/usr/bin/env python3
"""Shared helpers for sampled workspace and fixed pick-ROI limits."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


WORKSPACE_RHO_SAFE_MARGIN_MM = 5.0
WORKSPACE_THETA_SAFE_MARGIN_DEG = 2.0
PICK_ROI_POINT_INSET_FRAC = 0.15
PICK_ROI_POINT_INSET_MIN_MM = 2.0


@dataclass
class WorkspaceSample:
    x: float
    y: float
    z: float
    r: float


@dataclass
class WorkspaceLimits:
    rho_min: float
    rho_max: float
    theta_min_deg: float
    theta_max_deg: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    rho_min_safe: float
    rho_max_safe: float
    theta_min_safe_deg: float
    theta_max_safe_deg: float

    def contains_xy(self, x: float, y: float, use_safe: bool = True) -> bool:
        rho = math.hypot(x, y)
        theta_deg = math.degrees(math.atan2(y, x))
        if use_safe:
            return (
                self.rho_min_safe <= rho <= self.rho_max_safe
                and self.theta_min_safe_deg <= theta_deg <= self.theta_max_safe_deg
            )
        return (
            self.rho_min <= rho <= self.rho_max
            and self.theta_min_deg <= theta_deg <= self.theta_max_deg
        )

    def describe(self) -> str:
        return (
            "workspace raw: "
            f"rho=[{self.rho_min:.2f},{self.rho_max:.2f}] "
            f"theta_deg=[{self.theta_min_deg:.2f},{self.theta_max_deg:.2f}] "
            f"x=[{self.x_min:.2f},{self.x_max:.2f}] "
            f"y=[{self.y_min:.2f},{self.y_max:.2f}] | "
            "workspace safe: "
            f"rho=[{self.rho_min_safe:.2f},{self.rho_max_safe:.2f}] "
            f"theta_deg=[{self.theta_min_safe_deg:.2f},{self.theta_max_safe_deg:.2f}]"
        )


@dataclass
class PickRoiBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    x_min_safe: float
    x_max_safe: float
    y_min_safe: float
    y_max_safe: float

    @property
    def center_x(self) -> float:
        return (self.x_min_safe + self.x_max_safe) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y_min_safe + self.y_max_safe) / 2.0

    @property
    def safe_width(self) -> float:
        return self.x_max_safe - self.x_min_safe

    @property
    def safe_height(self) -> float:
        return self.y_max_safe - self.y_min_safe

    def contains_xy(self, x: float, y: float, use_safe: bool = True) -> bool:
        if use_safe:
            return self.x_min_safe <= x <= self.x_max_safe and self.y_min_safe <= y <= self.y_max_safe
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def describe(self) -> str:
        return (
            "pick roi raw: "
            f"x=[{self.x_min:.2f},{self.x_max:.2f}] "
            f"y=[{self.y_min:.2f},{self.y_max:.2f}] | "
            "pick roi safe: "
            f"x=[{self.x_min_safe:.2f},{self.x_max_safe:.2f}] "
            f"y=[{self.y_min_safe:.2f},{self.y_max_safe:.2f}]"
        )


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_workspace_samples_path() -> Path:
    return get_repo_root() / "workspace_samples.csv"


def default_pick_roi_summary_path() -> Path:
    return get_repo_root() / "pick_roi_summary.json"


def load_workspace_samples(csv_path: Path | str) -> List[WorkspaceSample]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"workspace samples file not found: {path}")

    points: List[WorkspaceSample] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            points.append(
                WorkspaceSample(
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z=float(row.get("z", 0.0)),
                    r=float(row.get("r", 0.0)),
                )
            )

    if not points:
        raise ValueError(f"workspace samples file is empty: {path}")
    return points


def compute_workspace_limits(
    points: Sequence[WorkspaceSample],
    rho_safe_margin_mm: float = WORKSPACE_RHO_SAFE_MARGIN_MM,
    theta_safe_margin_deg: float = WORKSPACE_THETA_SAFE_MARGIN_DEG,
) -> WorkspaceLimits:
    if not points:
        raise ValueError("cannot compute workspace limits from zero points")

    rhos = [math.hypot(p.x, p.y) for p in points]
    thetas = [math.degrees(math.atan2(p.y, p.x)) for p in points]
    xs = [p.x for p in points]
    ys = [p.y for p in points]

    rho_min = min(rhos)
    rho_max = max(rhos)
    theta_min = min(thetas)
    theta_max = max(thetas)

    rho_min_safe = rho_min + rho_safe_margin_mm
    rho_max_safe = rho_max - rho_safe_margin_mm
    theta_min_safe = theta_min + theta_safe_margin_deg
    theta_max_safe = theta_max - theta_safe_margin_deg

    if rho_min_safe >= rho_max_safe:
        raise ValueError("workspace safe rho bounds collapsed; reduce the safety margin")
    if theta_min_safe >= theta_max_safe:
        raise ValueError("workspace safe theta bounds collapsed; reduce the safety margin")

    return WorkspaceLimits(
        rho_min=rho_min,
        rho_max=rho_max,
        theta_min_deg=theta_min,
        theta_max_deg=theta_max,
        x_min=min(xs),
        x_max=max(xs),
        y_min=min(ys),
        y_max=max(ys),
        rho_min_safe=rho_min_safe,
        rho_max_safe=rho_max_safe,
        theta_min_safe_deg=theta_min_safe,
        theta_max_safe_deg=theta_max_safe,
    )


def load_pick_roi_summary(json_path: Path | str) -> PickRoiBounds:
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"pick ROI summary file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required = (
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "x_min_safe",
        "x_max_safe",
        "y_min_safe",
        "y_max_safe",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"pick ROI summary missing keys: {missing}")

    roi = PickRoiBounds(
        x_min=float(data["x_min"]),
        x_max=float(data["x_max"]),
        y_min=float(data["y_min"]),
        y_max=float(data["y_max"]),
        x_min_safe=float(data["x_min_safe"]),
        x_max_safe=float(data["x_max_safe"]),
        y_min_safe=float(data["y_min_safe"]),
        y_max_safe=float(data["y_max_safe"]),
    )

    if roi.x_min_safe >= roi.x_max_safe or roi.y_min_safe >= roi.y_max_safe:
        raise ValueError(f"invalid safe pick ROI bounds in {path}")
    return roi


def is_in_workspace(x: float, y: float, limits: WorkspaceLimits, use_safe: bool = True) -> bool:
    return limits.contains_xy(x, y, use_safe=use_safe)


def is_in_pick_roi(x: float, y: float, roi: PickRoiBounds, use_safe: bool = True) -> bool:
    return roi.contains_xy(x, y, use_safe=use_safe)


def validate_target(
    x: float,
    y: float,
    workspace_limits: WorkspaceLimits,
    pick_roi: PickRoiBounds | None = None,
    use_safe_workspace: bool = True,
    use_safe_pick_roi: bool = True,
) -> Tuple[bool, str]:
    if not is_in_workspace(x, y, workspace_limits, use_safe=use_safe_workspace):
        rho = math.hypot(x, y)
        theta_deg = math.degrees(math.atan2(y, x))
        if use_safe_workspace:
            return (
                False,
                "outside safe full workspace: "
                f"rho={rho:.2f} theta_deg={theta_deg:.2f} "
                f"safe_rho=[{workspace_limits.rho_min_safe:.2f},{workspace_limits.rho_max_safe:.2f}] "
                f"safe_theta_deg=[{workspace_limits.theta_min_safe_deg:.2f},{workspace_limits.theta_max_safe_deg:.2f}]",
            )
        return False, "outside raw full workspace"

    if pick_roi is not None and not is_in_pick_roi(x, y, pick_roi, use_safe=use_safe_pick_roi):
        if use_safe_pick_roi:
            return (
                False,
                "outside safe pick ROI: "
                f"XY=({x:.2f},{y:.2f}) "
                f"safe_x=[{pick_roi.x_min_safe:.2f},{pick_roi.x_max_safe:.2f}] "
                f"safe_y=[{pick_roi.y_min_safe:.2f},{pick_roi.y_max_safe:.2f}]",
            )
        return False, "outside raw pick ROI"

    return True, ""


def clamp_xy_to_workspace_limits(
    x: float,
    y: float,
    workspace_limits: WorkspaceLimits,
    use_safe: bool = True,
) -> Tuple[float, float]:
    rho = math.hypot(x, y)
    theta_deg = math.degrees(math.atan2(y, x))

    if use_safe:
        rho = min(max(rho, workspace_limits.rho_min_safe), workspace_limits.rho_max_safe)
        theta_deg = min(max(theta_deg, workspace_limits.theta_min_safe_deg), workspace_limits.theta_max_safe_deg)
    else:
        rho = min(max(rho, workspace_limits.rho_min), workspace_limits.rho_max)
        theta_deg = min(max(theta_deg, workspace_limits.theta_min_deg), workspace_limits.theta_max_deg)

    theta_rad = math.radians(theta_deg)
    return rho * math.cos(theta_rad), rho * math.sin(theta_rad)


def get_pick_roi_calibration_points(roi: PickRoiBounds) -> Dict[str, Tuple[float, float]]:
    inset_x = max(PICK_ROI_POINT_INSET_MIN_MM, roi.safe_width * PICK_ROI_POINT_INSET_FRAC)
    inset_y = max(PICK_ROI_POINT_INSET_MIN_MM, roi.safe_height * PICK_ROI_POINT_INSET_FRAC)

    left_x = roi.x_min_safe + inset_x
    right_x = roi.x_max_safe - inset_x
    bottom_y = roi.y_min_safe + inset_y
    top_y = roi.y_max_safe - inset_y
    center_x = roi.center_x
    center_y = roi.center_y

    if left_x >= right_x or bottom_y >= top_y:
        raise ValueError("pick ROI is too small to place 5 calibration points with the configured inset")

    return {
        "center": (center_x, center_y),
        "left": (left_x, center_y),
        "right": (right_x, center_y),
        "top": (center_x, top_y),
        "bottom": (center_x, bottom_y),
    }
