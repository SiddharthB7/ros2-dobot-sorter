#!/usr/bin/env python3
"""
Sample manually chosen Dobot workspace boundary points and summarize the bounds.

This script:
- does not use ROS
- does not use camera/image processing
- does not use OpenCV
- does not move the robot automatically

Interactive controls:
- Press Enter to capture the current pose
- Type 'd' to discard the last captured point
- Type 'q' to finish, print a summary, and save CSV output
"""

from __future__ import annotations

import csv
import math
import sys
import time
from dataclasses import dataclass, asdict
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


CSV_FILENAME = "workspace_samples.csv"
PORT_HINT_KEYWORDS = ("ttyACM", "ttyUSB", "usbserial", "wchusbserial", "cu.usb")


@dataclass
class SamplePoint:
    index: int
    x: float
    y: float
    z: float
    r: float
    rho: float
    theta_rad: float
    theta_deg: float


def compute_polar(x: float, y: float) -> Tuple[float, float, float]:
    """Return rho, theta_rad, theta_deg from Cartesian x/y."""
    rho = math.hypot(x, y)
    theta_rad = math.atan2(y, x)
    theta_deg = math.degrees(theta_rad)
    return rho, theta_rad, theta_deg


def detect_serial_ports() -> List[str]:
    """Return likely serial ports, prioritizing names commonly used by Dobot."""
    if list_ports is None:
        return []

    ports = []
    for port in list_ports.comports():
        ports.append(port.device)

    def priority(name: str) -> Tuple[int, str]:
        lowered = name.lower()
        score = 0 if any(key in lowered for key in PORT_HINT_KEYWORDS) else 1
        return (score, lowered)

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
        # Common pydobot usage pattern.
        return Dobot(port=port, verbose=False)
    except TypeError:
        # Some variants may not accept verbose.
        return Dobot(port=port)
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to Dobot on {port}: {exc}") from exc


def read_pose(device) -> Tuple[float, float, float, float]:
    """
    Read the current pose from the device.

    Preferred pattern:
      (x, y, z, r, j1, j2, j3, j4) = device.pose()

    This helper also supports a few common alternatives to keep adaptation easy.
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
    """Read the current pose and return a sampled point with polar coordinates."""
    x, y, z, r = read_pose(device)
    rho, theta_rad, theta_deg = compute_polar(x, y)
    return SamplePoint(
        index=sample_index,
        x=x,
        y=y,
        z=z,
        r=r,
        rho=rho,
        theta_rad=theta_rad,
        theta_deg=theta_deg,
    )


def print_controls() -> None:
    print("\nWorkspace sampler controls:")
    print("  Press Enter = capture current point")
    print("  Type d      = discard last point")
    print("  Type q      = finish and print summary")
    print("\nMove/jog the Dobot manually to boundary points, then capture them.")


def print_table(samples: List[SamplePoint]) -> None:
    """Print all captured points in a clean fixed-width table."""
    if not samples:
        print("No points captured.")
        return

    headers = ["#", "x", "y", "z", "r", "rho", "theta_deg", "theta_rad"]
    rows = [
        [
            str(s.index),
            f"{s.x:.2f}",
            f"{s.y:.2f}",
            f"{s.z:.2f}",
            f"{s.r:.2f}",
            f"{s.rho:.2f}",
            f"{s.theta_deg:.2f}",
            f"{s.theta_rad:.4f}",
        ]
        for s in samples
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row)]

    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    divider = "-+-".join("-" * w for w in widths)
    print(header_line)
    print(divider)
    for row in rows:
        print(" | ".join(cell.rjust(w) if idx > 0 else cell.ljust(w) for idx, (cell, w) in enumerate(zip(row, widths))))


def print_summary(samples: List[SamplePoint]) -> None:
    """Print the min/max workspace summary and suggested safety margins."""
    print("\nSummary")
    print("-------")

    if not samples:
        print("No samples were captured, so no bounds are available.")
        return

    rho_values = [s.rho for s in samples]
    theta_values = [s.theta_deg for s in samples]
    x_values = [s.x for s in samples]
    y_values = [s.y for s in samples]

    rho_min = min(rho_values)
    rho_max = max(rho_values)
    theta_min = min(theta_values)
    theta_max = max(theta_values)
    x_min = min(x_values)
    x_max = max(x_values)
    y_min = min(y_values)
    y_max = max(y_values)

    print(f"Captured points : {len(samples)}")
    print(f"rho min/max     : {rho_min:.2f} / {rho_max:.2f}")
    print(f"theta min/max   : {theta_min:.2f} / {theta_max:.2f} deg")
    print(f"x min/max       : {x_min:.2f} / {x_max:.2f}")
    print(f"y min/max       : {y_min:.2f} / {y_max:.2f}")
    print("")
    print("Suggested safety margins")
    print(f"rho_min_safe    = {rho_min + 5.0:.2f}")
    print(f"rho_max_safe    = {rho_max - 5.0:.2f}")
    print(f"theta_min_safe  = {theta_min + 2.0:.2f}")
    print(f"theta_max_safe  = {theta_max - 2.0:.2f}")


def save_csv(samples: List[SamplePoint], csv_path: Path) -> None:
    """Save captured samples to CSV."""
    fieldnames = ["index", "x", "y", "z", "r", "rho", "theta_rad", "theta_deg"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))


def main() -> None:
    print("Dobot workspace sector sampler")
    print("------------------------------")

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

    print(f"Connected to Dobot on {port}")
    try:
        x, y, z, r = read_pose(device)
        print(f"Current pose: x={x:.2f}, y={y:.2f}, z={z:.2f}, r={r:.2f}")
    except Exception as exc:
        print(f"Warning: connected, but initial pose read failed: {exc}", file=sys.stderr)

    print_controls()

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
            print(
                f"Discarded point #{removed.index}: "
                f"x={removed.x:.2f}, y={removed.y:.2f}, rho={removed.rho:.2f}, theta_deg={removed.theta_deg:.2f}"
            )
            continue

        if cmd != "":
            print("Unknown command. Use Enter to capture, 'd' to discard, or 'q' to quit.")
            continue

        try:
            sample = capture_sample(device, len(samples) + 1)
        except Exception as exc:
            print(f"Capture failed: {exc}")
            time.sleep(0.2)
            continue

        samples.append(sample)
        print(
            f"Captured #{sample.index}: "
            f"x={sample.x:.2f}, y={sample.y:.2f}, z={sample.z:.2f}, r={sample.r:.2f}, "
            f"rho={sample.rho:.2f}, theta_deg={sample.theta_deg:.2f}"
        )

    print("\nCaptured Points")
    print("---------------")
    print_table(samples)
    print_summary(samples)

    csv_path = Path.cwd() / CSV_FILENAME
    try:
        save_csv(samples, csv_path)
        print(f"\nCSV saved to: {csv_path}")
    except Exception as exc:
        print(f"\nFailed to save CSV: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
