# Dobot Sorter

`dobot_sorter` is a ROS 2 Python package for sorting colored cubes with a Dobot Magician Lite and a USB camera.

The sorter behavior is based on a hardware-working script and keeps the same:

- HSV color detection thresholds
- 3x3 grid scan logic
- ROI box
- pick points and drop points
- timing values
- pick/place motion order
- per-color stack counting
- reset-after-5-cubes behavior

ROS is used only to expose control through services instead of keyboard keys.

## Current Linux Defaults

The current sorter node is documented against the Linux-ready ROS version of the code, not the original Windows-only script.

- Default Dobot serial port: `/dev/ttyACM0`
- Default camera index: `2`
- Default camera backend: `v4l2`
- OpenCV window control: handled by the ROS node without keyboard commands
- Windows-only `winsound.Beep` is treated as an optional beep and safely skipped on Linux if unavailable

## Package Contents

- `dobot_sorter/block_sorter_node.py`
  Main sorter node that connects to the camera and Dobot, detects block colors, and runs the pick-and-place cycle.
- `dobot_sorter/calibration.py`
  Existing calibration utility in this package.

## How It Works

The sorter watches a fixed 3x3 grid inside the camera image.

1. Each cell is checked for `red`, `green`, `blue`, or `yellow`.
2. A detected color must remain stable for `STABLE_TIME` seconds before that cell becomes ready.
3. When sorting is running, the node picks the first ready cell that is not already marked as picked and that passes the `PICK_DELAY` timing gate.
4. The block is moved to the color-specific drop location.
5. Each color stack is counted independently.
6. After 5 cubes in one color stack, that stack counter is reset to `0` after the alert sequence.

## Preserved Hardware Constants

These values are intentionally preserved from the working sorter script inside `block_sorter_node.py`:

- `HOME`
- `SAFE_Z`
- `PICK_Z`
- `CUBE_HEIGHT`
- `STABLE_TIME`
- `PICK_DELAY`
- `DROP_POINTS`
- `PICK_POINTS`
- `COLOR_RANGES`
- ROI box: `120, 60, 520, 420`

## ROS Interfaces

The sorter node provides these services:

- `/sorter/start`
  Starts automatic sorting.
- `/sorter/pause`
  Pauses sorting without shutting the node down.
- `/sorter/stop`
  Stops sorting safely and moves the robot to home.
- `/sorter/go_home`
  Moves the robot to the home pose.
- `/sorter/reset_counters`
  Resets `total_picked` and all per-color counters.
- `/sorter/get_status`
  Returns current node status in the `message` field as JSON.
- `/sorter/pick_next_ready`
  Optional manual pick service that triggers one pick if a ready cell is available.

## Status Response

`/sorter/get_status` returns JSON in the `std_srvs/srv/Trigger` response message.

Example:

```json
{
  "note": "status",
  "status": "paused",
  "running": false,
  "total_picked": 3,
  "stack_count": {
    "red": 1,
    "green": 1,
    "blue": 1,
    "yellow": 0
  },
  "robot_connected": true,
  "camera_connected": true
}
```

## Requirements

Before running the sorter, make sure:

- ROS 2 is installed and sourced
- the workspace is built
- the Dobot is connected and accessible through the configured serial port
- the USB camera is connected and visible to OpenCV
- `pydobot` and OpenCV are installed in the environment used by ROS 2

## Build

From the workspace root:

```bash
cd /home/siddharth/magician_lite_ws
colcon build --packages-select dobot_sorter
source install/setup.bash
```

## Run

Run the sorter node:

```bash
ros2 run dobot_sorter block_sorter
```

Run with explicit Linux parameters if needed:

```bash
ros2 run dobot_sorter block_sorter --ros-args \
  -p port:=/dev/ttyACM0 \
  -p camera_index:=2 \
  -p camera_backend:=v4l2 \
  -p show_debug_window:=true
```

If your Dobot appears on a different serial device, use that instead, for example:

```bash
ros2 run dobot_sorter block_sorter --ros-args -p port:=/dev/ttyUSB0
```

## Common Service Commands

Start sorting:

```bash
ros2 service call /sorter/start std_srvs/srv/Trigger "{}"
```

Pause sorting:

```bash
ros2 service call /sorter/pause std_srvs/srv/Trigger "{}"
```

Stop safely:

```bash
ros2 service call /sorter/stop std_srvs/srv/Trigger "{}"
```

Move home:

```bash
ros2 service call /sorter/go_home std_srvs/srv/Trigger "{}"
```

Reset counters:

```bash
ros2 service call /sorter/reset_counters std_srvs/srv/Trigger "{}"
```

Read status:

```bash
ros2 service call /sorter/get_status std_srvs/srv/Trigger "{}"
```

Pick one ready cell manually:

```bash
ros2 service call /sorter/pick_next_ready std_srvs/srv/Trigger "{}"
```

## Typical Usage Flow

1. Build the workspace.
2. Source `install/setup.bash`.
3. Start the sorter node.
4. Confirm the camera and Dobot are connected.
5. Call `/sorter/start`.
6. Monitor the OpenCV window and logs.
7. Use `/sorter/pause` or `/sorter/stop` when needed.

## Notes

- The sorter is intended to preserve the behavior of the original hardware-working script.
- If the camera or Dobot is not connected, `/sorter/start` will fail.
- `/sorter/stop` is the safe way to stop the robot and return it home.
- The OpenCV window is for visual monitoring only; control is done through ROS services.
- The README intentionally reflects the current Linux ROS node defaults rather than the older Windows values such as `COM9`.
