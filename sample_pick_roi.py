#!/usr/bin/env python3
"""
Sample a fixed rectangular pick area on a Dobot Magician Lite.

This script:
- does not use ROS
- does not use camera/image processing
- does not use OpenCV
- does not create any GUI
- does not move the robot automatically

You manually jog the robot to the corners or boundary points of the fixed pick
area, then press Enter to capture the current internal robot coordinates.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

try:
    from serial.tools import list_ports
except Exception:  # pragma: no cover - optional dependency path
    list_ports = None

try:
    from pydobot import Dobot
except Exception:
    Dobot = None


CSV_FILENAME = "pick_roi_samples.csv"
JSON_FILENAME = "pick_roi_summary.json"
PORT_HINT_KEYWORDS = ("ttyacm", "ttyusb", "usbserial", "wchusbserial", "cu.usb")


@dataclass
class SamplePoint:
    index: int
    x: float
    y: float
    z: float
    r: float


@dataclass
class RoiSummary:
    point_count: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    width: float
    height: float
    center_x: float
    center_y: float
    x_min_safe: float
    x_max_safe: float
    y_min_safe: float
    y_max_safe: float


def detect_serial_ports() -> List[str]:
    """Return likely serial ports, prioritizing names commonly used by Dobot."""
    if list_ports is None:
        return []

    ports = [port.device for port in list_ports.comports()]

    def priority(name: str) -> Tuple[int, str]:
        lowered = name.lower()
        score = 0 if any(key in lowered for key in PORT_HINT_KEYWORDS) else 1
        return score, lowered

    return sorted(set(ports), key=priority)


def choose_port() -> str:
    """Auto-detect a serial port when possible, otherwise ask the user."""
    ports = detect_serial_ports()

    if len(ports) == 1:
        port = ports[0]
        print(f"Using auto-detected port: {port}")
        return port

    if len(ports) > 1:
        print("Detected serial ports:")
        for idx, port in enumerate(ports, start=1):
            print(f"  {idx}. {port}")
        raw = input("Select a port number or type a full port path: ").strip()
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(ports):
                return ports[choice - 1]
        if raw:
            return raw
        print("No selection made.")

    manual = input("Enter Dobot serial port (example: /dev/ttyACM0 or COM3): ").strip()
    if not manual:
        raise ValueError("No serial port provided.")
    return manual


def connect_device(port: str):
    """Connect to the Dobot using pydobot by default."""
    if Dobot is None:
        raise RuntimeError(
            "pydobot is not installed. Install it first, or adapt connect_device()/read_pose() "
            "to your Dobot library."
        )

    try:
        return Dobot(port=port, verbose=False)
    except TypeError:
        return Dobot(port=port)
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to Dobot on {port}: {exc}") from exc


def read_pose(device) -> Tuple[float, float, float, float]:
    """
    Read the current pose from the device.

    Preferred pattern:
      (x, y, z, r, j1, j2, j3, j4) = device.pose()

    This helper accepts common variations to keep the script easy to adapt.
    """
    try:
        pose = device.pose()
    except Exception as exc:
        raise RuntimeError(f"Failed to read pose(): {exc}") from exc

    if isinstance(pose, dict):
        try:
            return float(pose["x"]), float(pose["y"]), float(pose["z"]), float(pose.get("r", 0.0))
        except Exception as exc:
            raise RuntimeError(f"Unsupported dict pose format: {pose}") from exc

    if isinstance(pose, Sequence) and len(pose) >= 4:
        try:
            return float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
        except Exception as exc:
            raise RuntimeError(f"Unsupported sequence pose format: {pose}") from exc

    raise RuntimeError(f"Unsupported pose format returned by device.pose(): {pose!r}")


def capture_sample(device, sample_index: int) -> SamplePoint:
    """Read the current pose and package it as one captured sample."""
    x, y, z, r = read_pose(device)
    return SamplePoint(index=sample_index, x=x, y=y, z=z, r=r)


def compute_rectangular_bounds(samples: List[SamplePoint]) -> RoiSummary:
    """Compute rectangular Cartesian bounds from all sampled points."""
    if not samples:
        raise ValueError("At least one sample is required to compute ROI bounds.")

    x_values = [sample.x for sample in samples]
    y_values = [sample.y for sample in samples]

    x_min = min(x_values)
    x_max = max(x_values)
    y_min = min(y_values)
    y_max = max(y_values)
    width = x_max - x_min
    height = y_max - y_min
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0

    return RoiSummary(
        point_count=len(samples),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        width=width,
        height=height,
        center_x=center_x,
        center_y=center_y,
        x_min_safe=x_min + 2.0,
        x_max_safe=x_max - 2.0,
        y_min_safe=y_min + 2.0,
        y_max_safe=y_max - 2.0,
    )


def print_instructions() -> None:
    print("Pick ROI sampler")
    print("----------------")
    print("Manually move/jog the robot to the corners or boundary of the fixed pick area.")
    print("Recommended minimum samples:")
    print("  1. top-left")
    print("  2. top-right")
    print("  3. bottom-right")
    print("  4. bottom-left")
    print("You can also sample extra points along the edges for better confidence.\n")
    print("Controls:")
    print("  Press Enter = capture current point")
    print("  Type d      = discard last captured point")
    print("  Type q      = finish sampling and compute ROI")


def print_table(samples: List[SamplePoint]) -> None:
    """Print captured points in a fixed-width table."""
    if not samples:
        print("No points captured.")
        return

    headers = ["#", "x", "y", "z", "r"]
    rows = [
        [str(sample.index), f"{sample.x:.2f}", f"{sample.y:.2f}", f"{sample.z:.2f}", f"{sample.r:.2f}"]
        for sample in samples
    ]

    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]

    header_line = " | ".join(header.ljust(width) for header, width in zip(headers, widths))
    divider = "-+-".join("-" * width for width in widths)
    print(header_line)
    print(divider)
    for row in rows:
        print(" | ".join(cell.rjust(width) if idx > 0 else cell.ljust(width) for idx, (cell, width) in enumerate(zip(row, widths))))


def print_summary(summary: RoiSummary) -> None:
    """Print the computed rectangular ROI summary."""
    print("\nSummary")
    print("-------")
    print(f"Captured points : {summary.point_count}")
    print(f"x_min / x_max   : {summary.x_min:.2f} / {summary.x_max:.2f}")
    print(f"y_min / y_max   : {summary.y_min:.2f} / {summary.y_max:.2f}")
    print(f"width / height  : {summary.width:.2f} / {summary.height:.2f}")
    print(f"center_x / y    : {summary.center_x:.2f} / {summary.center_y:.2f}")
    print("")
    print("Suggested safety margins")
    print(f"x_min_safe      = {summary.x_min_safe:.2f}")
    print(f"x_max_safe      = {summary.x_max_safe:.2f}")
    print(f"y_min_safe      = {summary.y_min_safe:.2f}")
    print(f"y_max_safe      = {summary.y_max_safe:.2f}")


def save_samples_csv(samples: List[SamplePoint], csv_path: Path) -> None:
    """Write captured sample points to CSV."""
    fieldnames = ["index", "x", "y", "z", "r"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def save_summary_json(summary: RoiSummary, json_path: Path) -> None:
    """Write the computed ROI summary to JSON."""
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)


def main() -> None:
    print_instructions()

    try:
        port = choose_port()
    except Exception as exc:
        print(f"Port selection failed: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        device = connect_device(port)
    except Exception as exc:
        print(f"Connection failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"\nConnected to Dobot on {port}")
    try:
        x, y, z, r = read_pose(device)
        print(f"Current pose: x={x:.2f}, y={y:.2f}, z={z:.2f}, r={r:.2f}")
    except Exception as exc:
        print(f"Warning: connected, but initial pose read failed: {exc}", file=sys.stderr)

    samples: List[SamplePoint] = []

    while True:
        try:
            cmd = input("\nEnter/d/q > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            cmd = "q"
            print("")

        if cmd == "q":
            break

        if cmd == "d":
            if not samples:
                print("No points to discard.")
                continue
            removed = samples.pop()
            print(f"Discarded point #{removed.index}: x={removed.x:.2f}, y={removed.y:.2f}")
            continue

        if cmd != "":
            print("Unknown command. Use Enter to capture, 'd' to discard, or 'q' to quit.")
            continue

        try:
            sample = capture_sample(device, len(samples) + 1)
        except Exception as exc:
            print(f"Capture failed: {exc}")
            continue

        samples.append(sample)
        print(f"Captured #{sample.index}: x={sample.x:.2f}, y={sample.y:.2f}")

    print("\nCaptured Points")
    print("---------------")
    print_table(samples)

    if not samples:
        print("\nNo samples captured. Nothing to save.")
        sys.exit(0)

    try:
        summary = compute_rectangular_bounds(samples)
    except Exception as exc:
        print(f"\nFailed to compute ROI bounds: {exc}", file=sys.stderr)
        sys.exit(1)

    print_summary(summary)

    csv_path = Path.cwd() / CSV_FILENAME
    json_path = Path.cwd() / JSON_FILENAME

    try:
        save_samples_csv(samples, csv_path)
        print(f"\nCSV saved to: {csv_path}")
    except Exception as exc:
        print(f"\nFailed to save CSV: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        save_summary_json(summary, json_path)
        print(f"JSON saved to: {json_path}")
    except Exception as exc:
        print(f"Failed to save JSON summary: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
