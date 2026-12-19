from setuptools import setup

package_name = 'ur5_control'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch',
            ['launch/ur5_digital_twin.launch.py',
             'launch/ur5_gazebo.launch.py']),
        ('share/' + package_name + '/urdf',
            ['urdf/gripper.urdf']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Ali Nasser Aldine',
    maintainer_email='eng.naserddine2004@gmail.com',
    description='UR5 Digital Twin with MPC and Neural Gravity Compensation',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'trajectory_planner = ur5_control.planner_node:main',
            'mpc_controller = ur5_control.mpc_node:main',
            'mission_manager = ur5_control.mission_node:main',
            'trajectory_playback = ur5_control.playback_node:main',
            'neural_estimator = ur5_control.neural_node:main',
            'telemetry_bridge = ur5_control.telemetry_node:main',
        ],
    },
)
