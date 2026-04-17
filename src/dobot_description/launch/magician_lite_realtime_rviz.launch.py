import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, Command

from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Args
    port = LaunchConfiguration('port')
    dof = LaunchConfiguration('DOF')
    tool = LaunchConfiguration('tool')
    use_camera = LaunchConfiguration('use_camera')
    use_gui = LaunchConfiguration('use_gui')

    # Package share
    desc_pkg = get_package_share_directory('dobot_description')

    # ✅ Update this filename to your actual xacro file name
    # Example: model/dobot_magician_lite.urdf.xacro OR urdf/magician_lite.urdf.xacro
    xacro_path = os.path.join(desc_pkg, 'model', 'magician_lite_ros2.urdf.xacro')

    # Optional RViz config
    rviz_config = os.path.join(desc_pkg, 'rviz', 'display.rviz')
    rviz_args = ['-d', rviz_config] if os.path.exists(rviz_config) else []

    robot_description = Command([
        'xacro ', xacro_path,
        ' DOF:=', dof,
        ' tool:=', tool,
        ' use_camera:=', use_camera
    ])

    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('DOF', default_value='4'),
        DeclareLaunchArgument('tool', default_value='gripper'),
        DeclareLaunchArgument('use_camera', default_value='false'),
        DeclareLaunchArgument('use_gui', default_value='false'),  # manual joint GUI (optional)

        # Publishes TF from robot_description + /joint_states
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': robot_description
            }]
        ),

        # Optional manual slider GUI (do NOT use if driver is running)
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            name='joint_state_publisher_gui',
            output='screen',
            condition=IfCondition(use_gui)
        ),

        # ✅ Your real-time Dobot driver
        Node(
            package='magician_lite_driver',
            executable='driver_node',
            name='magician_lite_driver',
            output='screen',
            parameters=[{
                'port': port,
                'publish_rate_hz': 15.0,  # stable polling; change to 30 if your pose() is reliable
                'joint_names': [
                    'magician_joint_1',
                    'magician_joint_2',
                    'magician_joint_3',
                    'magician_joint_4'
                ],
                # ✅ calibration (deg) so this physical pose becomes "zero" in RViz
                'joint_offsets_deg': [-0.0946, 0.3549, -49.3986, 0.0],
                # ✅ flip any joint direction by setting -1.0
                'joint_signs': [1.0, 1.0, -1.0, 1.0],
            }
            ]
        ),

        # RViz
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=rviz_args
        ),
    ])