# ROS2 Dobot Vision Sorter

A vision-based color sorting system for the **Dobot Magician Lite** built with **ROS 2**, **OpenCV**, and direct Dobot control through `pydobot`. The project detects colored blocks in a fixed 3x3 workspace, classifies them using HSV color thresholds, and performs automated pick-and-place operations into color-specific stack locations.

The system is based on a hardware-validated sorter workflow and preserves the real robot behavior already proven on the Dobot and camera setup. ROS 2 is used to wrap that working logic in a cleaner service-controlled architecture so the sorter can be started, paused, stopped, reset, and monitored without changing the underlying vision, timing, or motion behavior.

This repository is intended both as a practical robotics project and as a portfolio-quality example of integrating perception, robot control, and ROS 2 services into a real-world pick-and-place application.

## Features

- 3x3 grid-based block detection
- HSV color classification for `red`, `green`, `blue`, and `yellow`
- Vision-guided pick-and-place with Dobot Magician Lite
- Per-color stack counting
- Reset-after-5 stack logic
- ROS 2 service-based control interface
- Linux-compatible camera and serial integration
- Non-blocking OpenCV preview window for runtime monitoring

## System Architecture

The sorter follows a simple real-time pipeline:

1. **Camera input**
   A USB camera captures the workspace image.
2. **OpenCV processing**
   The frame is rotated, cropped into a fixed 3x3 grid, and each cell is checked using HSV masks.
3. **Decision logic**
   The sorter determines which cell is stable and ready to pick while preserving the original working timing logic.
4. **ROS 2 node control**
   A ROS 2 node exposes start, pause, stop, reset, and status services.
5. **Dobot execution**
   The Dobot moves through the preserved pick and place sequence and stacks blocks by color.

## ROS Services

- `/sorter/start`
  Starts automatic sorting.
- `/sorter/pause`
  Pauses the sorting cycle while keeping the node alive.
- `/sorter/stop`
  Stops the sorter safely and returns the robot to home.
- `/sorter/go_home`
  Moves the Dobot to the configured home pose.
- `/sorter/reset_counters`
  Resets total picked count and all per-color stack counters.
- `/sorter/get_status`
  Returns current status information including running state, counts, and connection state.
- `/sorter/pick_next_ready`
  Manually triggers one pick for the next ready cell if available.

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- Python 3
- OpenCV
- `pydobot`

## Installation

```bash
mkdir -p ~/magician_lite_ws/src
cd ~/magician_lite_ws/src
git clone https://github.com/SiddharthB7/ros2-dobot-sorter.git
cd ..
rosdep install -y -r -i --from-paths src
colcon build
source install/setup.bash
```

## Run

Launch the sorter node:

```bash
ros2 run dobot_sorter block_sorter
```

Run with explicit Linux parameters:

```bash
ros2 run dobot_sorter block_sorter --ros-args \
  -p port:=/dev/ttyACM0 \
  -p camera_index:=2 \
  -p camera_backend:=v4l2 \
  -p show_debug_window:=true
```

If your Dobot enumerates differently, for example:

```bash
ros2 run dobot_sorter block_sorter --ros-args -p port:=/dev/ttyUSB0
```

## Usage

Start the sorter:

```bash
ros2 service call /sorter/start std_srvs/srv/Trigger "{}"
```

Pause the sorter:

```bash
ros2 service call /sorter/pause std_srvs/srv/Trigger "{}"
```

Stop safely:

```bash
ros2 service call /sorter/stop std_srvs/srv/Trigger "{}"
```

Move the robot home:

```bash
ros2 service call /sorter/go_home std_srvs/srv/Trigger "{}"
```

Reset counters:

```bash
ros2 service call /sorter/reset_counters std_srvs/srv/Trigger "{}"
```

Read current status:

```bash
ros2 service call /sorter/get_status std_srvs/srv/Trigger "{}"
```

Manual single pick:

```bash
ros2 service call /sorter/pick_next_ready std_srvs/srv/Trigger "{}"
```

## Current Linux Defaults

The code currently uses Linux-friendly defaults:

- Serial port: `/dev/ttyACM0`
- Camera index: `2`
- Camera backend: `v4l2`
- Debug window: enabled by default

These replace the older Windows-only values such as `COM9` and DirectShow camera capture.

## Repository Layout

- `src/dobot_sorter/`
  ROS 2 package containing the sorter node, calibration utilities, and package documentation
- `src/magician_lite_driver/`
  ROS 2 package for Dobot state publishing and driver integration
- `src/dobot_description/`
  Robot description, meshes, and visualization assets

## Notes

- Core hardware behavior is intentionally preserved from the working sorter script.
- Vision thresholds, timings, motion sequence, and stack logic are not redesigned.
- The focus of the ROS integration is clean control, usability, and maintainability without changing the robot behavior.

