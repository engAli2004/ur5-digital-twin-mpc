"""
Launch UR5 in Gazebo Classic with custom gripper
"""

from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node


def generate_launch_description():
    # Start Gazebo
    gazebo = ExecuteProcess(
        cmd=['gazebo', '--verbose', '-s', 'libgazebo_ros_factory.so'],
        output='screen'
    )
    
    # Spawn UR5
    spawn_ur5 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('ur_description'),
                'launch',
                'ur5e.launch.py'
            ])
        ])
    )
    
    # Our nodes
    planner = Node(
        package='ur5_control',
        executable='trajectory_planner',
        name='trajectory_planner'
    )
    
    mpc = Node(
        package='ur5_control',
        executable='mpc_controller',
        name='mpc_controller'
    )
    
    mission = Node(
        package='ur5_control',
        executable='mission_manager',
        name='mission_manager'
    )
    
    return LaunchDescription([
        gazebo,
        spawn_ur5,
        planner,
        mpc,
        mission,
    ])
