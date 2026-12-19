"""
Master Launch File: UR5 Digital Twin
Ali Nasser Aldine - Mechanical Engineering
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node


def generate_launch_description():
    rviz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('ur_description'),
                'launch',
                'view_ur.launch.py'
            ])
        ]),
        launch_arguments={'ur_type': 'ur5e'}.items()
    )
    
    playback = Node(
        package='ur5_control',
        executable='trajectory_playback',
        name='trajectory_playback',
        output='screen'
    )
    
    planner = TimerAction(
        period=3.0,
        actions=[Node(
            package='ur5_control',
            executable='trajectory_planner',
            name='trajectory_planner',
            output='screen'
        )]
    )
    
    neural = TimerAction(
        period=4.0,
        actions=[Node(
            package='ur5_control',
            executable='neural_estimator',
            name='neural_estimator',
            output='screen'
        )]
    )
    
    telemetry = Node(
        package='ur5_control',
        executable='telemetry_bridge',
        name='telemetry_bridge',
        output='screen'
    )
    
    return LaunchDescription([rviz, playback, planner, neural, telemetry])
