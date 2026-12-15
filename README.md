# AMARSMER ROS2

This repository contains the robot description and necessary launch files to describe and simulate the Plasmar2 (uncrewed underwater vehicle) with Gazebo and its hydrodynamics plugins under ROS2.

Additionnal steps are included to make sure this can be used starting from a fresh Ubuntu install.

NOTE: This package is a modified version of the original [BlueROV2](https://github.com/CentraleNantesROV/bluerov2/tree/main)

# Requirements

## ROS2
The current recommended ROS2 version is Jazzy. All the related info can be found [here](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)

## Gazebo
- The recommended gazebo version is GZ Harmonic (LTS). More info and step-by-step installation guide are found [here](https://gazebosim.org/docs/latest/ros_installation/)
- [pose_to_tf](https://github.com/oKermorgant/pose_to_tf), to get the ground truth from Gazebo if needed.

## For the description

- [Xacro](https://github.com/ros/xacro/tree/ros2) , installable through `apt install ros-${ROS_DISTRO}-xacro`
- [simple_launch](https://github.com/oKermorgant/simple_launch), installable through `apt install ros-${ROS_DISTRO}-simple-launch`

## For the control part

- [slider_publisher](https://github.com/oKermorgant/slider_publisher), installable through `apt install ros-${ROS_DISTRO}-slider-publisher`
- ~~[auv_control](https://github.com/CentraleNantesROV/auv_control) for basic control laws~~
- [urdf_parser](https://github.com/ros/urdf_parser_py) intended to have the controller work with any robot description

# Installation

- Clone the package and its dependencies (if from source) in your ROS 2 workspace `src` and compile with `colcon build`, make sure you are in the parent folder of `src` when compiling.

# Running 
- Make sure to source the terminal if you did not modify the bashrc file.

    `source /opt/ros/jazzy/setup.bash`

    `source install/setup.bash`

- To run a demonstration with the vehicle, you can run a Gazebo scenario, and spawn the robot with a GUI to control the thrusters:

    `ros2 launch amarsmer_description world_launch.py sliders:=true`

# Input / output

Gazebo will:

- Subscribe to /amarsmer/cmd_thruster[i] and /amarsmer/cmd_thruster[i]_steering, and expect std_msgs/Float64 messages (for both), respectively being the thrust in Newton and the angle in radians.
- ~~Publish sensor data to various topics (image, mpu+lsm for IMU, cloud for the sonar, odom)~~ (Not available)
- Publish the ground truth on /amarsmer/pose_gt. This pose is forwarded to /tf if pose_to_tf is used.

# High-level control (simulation)
The simulation is ran through the Sim_launch.py file, the controller is then chosen as a parameter.

## Robot architecture
Multiple robot architecture are available:
- 'ur' : two thrusters, able to move in surge and yaw, meant for surface applications
- 'uvr' : three thrusters, surge sway and yaw, surface applications
- 'blueROV2' : 6 thrusters, all DoF except pitch
- 'blueROV2Heavy' : 8 thrusters, holonomic
- 'plasmar2' : four reconfigurable thrusters

The architecture is selected with the 'robot' parameter

## Launch parameters
Some parameters can be set at launch for ease of use.

### General parameters
- robot: select the robot's architecture (either 'uv', 'uvr', 'blueROV2', 'blueROV2Heavy', or 'plasmar2')
- spawn_pose: the robot's initial pose in the world frame, written as 'x y z phi theta psi'
- current: sets irrotational currents as disturbances, written as an 'x y z' vector
- trajectory: the trajectory to be followed by the controller, the full list is available in the path_generation.py file
- controller_type: the controller to be used, either 'PID', 'MPC', or 'AI', supported robot architectures may vary
- comment: various data are recorded during the simulation, the comment parameter is added in the file name
- dt: the time period at which every node is expected to run

### AI specific parameters
- network name: the name of a saved neural network to be loaded
- train: if True, will update the neural network while moving
- automate: meant for training, if set, will manually move the robot at different positions when the criteria is low enough for a given time window. Choices are 'circle', 'poses', and 'random'
- order: it is possible to add the previous network input errors by changing order. For example: order:=3 will input e(k), e(k-1) and e(k-2) in the network

## Controllers
### PID
The PID controller is ran with:

`ros2 launch amarsmer_control Sim_launch.py controller_type:='PID'` 

It currently only supports ur architecture.

### MPC
The MPC controller is ran with:

`ros2 launch amarsmer_control Sim_launch.py controller_type:='MPC'`

Below is a launch example using every parameter:

`ros2 launch amarsmer_control Sim_launch.py controller_type:='MPC' robot:= 'blueROV2' spawn_pose:='0. 0. -5. 0. 0. 0.' current:='0. -1. 0.' trajectory:='sin' dt:='0.1' comment:='testing'`

### AI
The full launch file for AI training and control (including world launch) is ran with:

`ros2 launch amarsmer_control Sim_launch.py`

Below is a launch example using every parameter:

`ros2 launch amarsmer_control Sim_launch.py controller_type:='MPC' robot:= 'blueROV2' spawn_pose:='0. 0. -5. 0. 0. 0.' current:='0. -1. 0.' trajectory:='sin' dt:='0.1' network_name:='name' train:=True automate:='random' comment:='testing' order:=1`

Currently the training starts automatically. If considered satisfactory, it can be stopped and the associated network saved with the following command:

`ros2 topic pub --once /amarsmer/input_str std_msgs/msg/String "data: stop [network_name]"`

# License
Amarsmer package is open-sourced under the MIT License. See the LICENSE file for details.
