#!/usr/bin/env python3

# rclpy
from rclpy.node import Node
import rclpy

# Common python libraries
import numpy as np

# ROS2 msg libraries
from std_msgs.msg import String, Float32MultiArray

# Custom libraries
import custom_functions as cf
from amarsmer_interfaces.msg import InCtrl

# Training specific custom librairies
from backprop import NN
from online_training_plasmar import PyTorchOnlineTrainerServo

# Training specific librairies
import json


class Controller(Node):
    def __init__(self):

        super().__init__('ai_control', namespace='amarsmer')

        self.declare_parameter('network_name', '')       # Will load a saved network file if specified, otherwise will initialize one
        self.declare_parameter('train', True)            # Whether the network is updated, 'False' implies testing
        self.declare_parameter('automate', '')           # Test automation will change the robot's pose if some loss requirements are met
        self.input_string = ['', '']                     # Meant to be used as ['instruction', 'argument']
        # The servo robot has 4 thrusters, each mounted on a servomotor
        self.declare_parameter('nb_thrusters', 4)
        self.declare_parameter('dt', 0.05)
        self.declare_parameter('order', 1)

        self.nb_thrusters = self.get_parameter('nb_thrusters').get_parameter_value().integer_value
        self.order = self.get_parameter('order').get_parameter_value().integer_value
        if self.nb_thrusters != 4:
            raise ValueError(f"The servo robot has 4 thrusters, got {self.nb_thrusters}")

        ####################################
        #
        # ROS2 Communication
        #
        ####################################

        self.aiData_publisher = self.create_publisher(Float32MultiArray, "/amarsmer/ctrlData", 10)
        self.thruster_input_publisher = self.create_publisher(Float32MultiArray, "/thruster_input", 10)
        self.servo_input_publisher = self.create_publisher(Float32MultiArray, "/servo_input", 10)

        self.InCtrl_subscriber = self.create_subscription(InCtrl, '/amarsmer/InCtrl', self.ctrl_callback, 10)
        self.str_subscriber = self.create_subscription(String, '/amarsmer/input_str', self.str_input_callback, 10)

        self.dt = self.get_parameter('dt').get_parameter_value().double_value  # Used both for run and gradient computation
        self.timer = self.create_timer(self.dt, self.run)

        ####################################
        #
        # Initiating variables
        #
        ####################################

        self.training_done = False

        self.state = None  # x, y, z, qw, qx, qy, qz, u, v, w, p, q, r
        self.target = None
        self.ai_path = None
        self.new_state_available = False  # Set by ctrl_callback, consumed by run
        self.u = np.zeros(self.nb_thrusters)
        self.beta = np.zeros(self.nb_thrusters)  # Last commanded servomotor angles

        # Weighting matrices
        self.Q_weight = np.diag([40,    # x
                                 40,   # y
                                 40,    # z
                                 10,  # qw
                                 10,  # qx
                                 10,  # qy
                                 10,  # qz
                                 1,    # u
                                 1,    # v
                                 1,    # w
                                 1,    # p
                                 1,    # q
                                 1     # r
                                 ])

        self.R_weight = np.diag([0.1]*self.nb_thrusters)

        # Servomotor parameters (placeholder values, same as the MPC)
        self.beta_bounds = {"min": -np.pi/2,  # [rad]
                            "max":  np.pi/2,  # [rad]
                            "max_rate": 5.   # [rad/s]
                            }
        self.Q_beta = np.array([0]*self.nb_thrusters)         # weight on the distance to beta = 0 (0 = angles are free)
        self.R_beta_dot = np.array([0.01]*self.nb_thrusters)   # weight on the servomotors' angular speed

        # Thruster geometry used in the thrust allocation matrix (placeholder values)
        self.R_arm = 0.15
        self.l_arm = 0.3

        ### Create pytorch network

        # Network parameters
        self.HL_size = 80
        input_size = PyTorchOnlineTrainerServo.INPUT_DIM*self.order  # x, y, z, qw, qx, qy, qz, u, v, w, p, q, r errors + servomotor angles
        output_size = 2*self.nb_thrusters  # u1, u2, ..., beta1, beta2, ...
        self.learning_rate = 1e-3

        network_name = self.get_parameter('network_name').get_parameter_value().string_value
        # network loading
        if network_name == '':
            self.get_logger().info(f"No network loaded. Initializing random network weights with hidden layer size: {self.HL_size}.")
            self.network = NN(input_size, self.HL_size, output_size)

        else:
            # Check if the file exists
            try:
                with open(f'saved_networks/{network_name}.json') as fp:
                    json_obj = json.load(fp)

            # If it does not, display error message and create a new network
            except Exception:
                self.get_logger().info(f"#################### ERROR: no network file with the name: {network_name}. Initializing random network with hidden layer size: {self.HL_size}. ####################")
                self.network = NN(input_size, self.HL_size, output_size)

            # If it exists, adjust the hidden layer size and load the network
            else:
                self.HL_size = len(json_obj["input_weights"][0][:])
                self.network = NN(input_size, self.HL_size, output_size)
                self.network.load_network_from_json(json_obj)
                self.get_logger().info(f"Loading network json: {network_name}.")

        ####################################
        #
        # Trainer
        #
        ####################################

        self.train = self.get_parameter('train').get_parameter_value().bool_value
        self.trainer = PyTorchOnlineTrainerServo(self.network,
                                                 self.learning_rate,
                                                 self.order,
                                                 self.Q_weight,
                                                 self.R_weight,
                                                 self.nb_thrusters,
                                                 dt=self.dt,
                                                 Q_beta = self.Q_beta,
                                                 R_beta_dot = self.R_beta_dot,
                                                 beta_bounds = self.beta_bounds,
                                                 R_arm = self.R_arm,
                                                 l_arm = self.l_arm)
        self.trainer.training = self.train

        self.t0 = self.get_time()  # Initial time for data collection
        self.get_logger().info("\n Starting session")
        self.get_logger().info(f"\n Training is currently set to: {self.train}")

        ####################################
        #
        # Test automation
        #
        ####################################
        # If the loss is below the threshold for the entire set duration, the robot is moved to the next pose
        self.automate = self.get_parameter('automate').get_parameter_value().string_value
        self.automate_valid = False

        if self.automate in ['random', 'poses', 'circle']: # Check if the keyword is valid
            self.automate_valid = True
            self.loss_threshold = 2
            self.previous_loss = 1e10  # Initialized at an arbitrarily high value instead of None to reduce the number of if statements
            self.minimal_loss_timer = None
            self.acceptable_loss_delay = 10.  # If the loss is below the threshold for this amount of time (s), the robot is moved

            # Poses to be parsed, [x, y, z, roll, pitch, yaw]
            self.pose_index = 0
            if self.automate == 'poses':
                self.initial_poses = [np.array([3., 3., 0., 0., 0., 1.]),
                                      np.array([-3., -3., 0., 0., 0., 4.]),
                                      np.array([4., -4., 0., 0., 0., 1.]),
                                      np.array([-4., 4., 0., 0., 0., np.pi/2]),
                                      np.array([0., -4., 0., 0., 0., np.pi/2.]),
                                      np.array([-5., 5., 0., 0., 0., -np.pi/2]),
                                      np.array([0., -5., 0., 0., 0., -np.pi/2.]),
                                      np.array([5., 0., 0., 0., 0., 0.]),
                                      np.array([-5., 0., 0., 0., 0., 0.])]

            if self.automate == 'circle':
                angles = np.arange(12)*np.pi/6
                self.initial_poses = []
                for i in range(len(angles)):
                    d = 5
                    x = d * np.cos(angles[i]) #*(-1)**i
                    y = d * np.sin(angles[i]) #*(-1)**i
                    psi = np.arctan(y/x)
                    self.initial_poses.append(np.array([x, y, 0., 0., 0., psi]))

        elif self.automate != '':
            self.get_logger().info('ERROR: Automate keyword is not recognized, feature disabled for this run.')

        self.current_time = self.get_time()

    ####################################
    #
    # Functions
    #
    ####################################

    def random_pose(self, range = 4):
        random_vector = np.random.rand(1, 6)[0].ravel()*range*2 - range  # Randomize between -range and +range
        random_vector[2:5] = [0, 0, 0]

        return random_vector

    def get_time(self):
        s, ns = self.get_clock().now().seconds_nanoseconds()
        return s + ns*1e-9

    def ctrl_callback(self, msg):
        self.state = np.array(msg.state.data).reshape(-1, 1)
        self.ai_path = msg.path
        self.new_state_available = True

    def str_input_callback(self, msg: String):
        self.input_string = msg.data.split()

    def run(self):
        self.current_time = self.get_time()

        ####################################
        #
        # Control + training step, exactly once per new state
        #
        ####################################

        if (self.new_state_available
                and self.state is not None
                and self.ai_path is not None
                and self.ai_path.poses):  # Make sure the path is not empty

            self.new_state_available = False

            self.target = cf.compute_target(self.ai_path, self.dt, quat=True)  # Expected: x, y, z, qw, qx, qy, qz, u, v, w, p, q, r
            self.u, self.beta = self.trainer.step(self.state, self.target)

        ####################################
        #
        # Training automation
        #
        ####################################

        if self.trainer.loss is not None and self.automate_valid:  # Make sure the loss has been initialized

            # Detect when loss is below threshold (edge detection)
            if self.trainer.loss < self.loss_threshold:
                if self.previous_loss >= self.loss_threshold:
                    self.minimal_loss_timer = self.current_time
            else:
                self.minimal_loss_timer = None  # Prevents false positives if robot briefly gets below threshold

            # Change robot's pose after loss remains under threshold for a set time
            if self.minimal_loss_timer and (self.current_time - self.minimal_loss_timer) > self.acceptable_loss_delay:
                self.pose_index += 1
                if self.automate == 'random':
                    new_pose = self.random_pose()
                else:  # 'poses' or 'circle'
                    new_pose = self.initial_poses[self.pose_index % len(self.initial_poses)]

                    if self.pose_index == len(self.initial_poses):
                        self.trainer.training = False
                        self.training_done = True
                        self.get_logger().info("All initial training poses have been parsed. Training stopped")

                cf.set_pose_gz(new_pose)
                self.trainer.reset()  # Input history is no longer valid after a teleport

                self.minimal_loss_timer = None
                self.get_logger().info(f"\n Loss requirements met. Moving robot at {self.automate} ({self.pose_index}).")

            self.previous_loss = self.trainer.loss

        ####################################
        #
        # Publish control (last u is held between new states) and monitoring data
        #
        ####################################

        if not self.training_done:
            publisher_msg = Float32MultiArray()
            publisher_msg.data = [float(v) for v in self.u]
            self.thruster_input_publisher.publish(publisher_msg)

            publisher_msg = Float32MultiArray()
            publisher_msg.data = [float(v) for v in self.beta]
            self.servo_input_publisher.publish(publisher_msg)

            if not self.trainer.trainer_set:
                return

            grad = self.trainer.gradient_display.ravel()
            loss = self.trainer.loss_display.ravel()

            publisher_msg = Float32MultiArray()
            publisher_msg.data = [float(v) for v in [*grad, *loss]]
            self.aiData_publisher.publish(publisher_msg)

        else:
            publisher_msg = Float32MultiArray()
            publisher_msg.data = [0.]*self.nb_thrusters
            self.thruster_input_publisher.publish(publisher_msg)

        # Debug info
        # self.get_logger().info(f"Grad: {self.trainer.gradient_display}")
        # self.get_logger().info(f"Coordinates in target frame: \n{self.trainer.target_frame}")
        # self.get_logger().info(f"Skew: \n{self.trainer.skew_display}")

        ####################################
        #
        # Stop training and record network
        #
        ####################################

        if self.input_string[0] == 'stop':  # Stop training session from terminal
            network_name = self.input_string[1]
            self.input_string = ['', '']
            self.trainer.training = False  # No thread to join anymore, just stop updating

            # Save the network
            json_obj = self.network.save_network_to_json()
            robot = 'plasmar2'
            saved_name = f'{robot}_{self.order}-order_{network_name}'
            with open(f'saved_networks/{saved_name}.json', 'w') as fp:
                json.dump(json_obj, fp)

            self.get_logger().info(f"Training stopped, network saved as: {saved_name}")


rclpy.init()
node = Controller()
rclpy.spin(node)
node.destroy_node()
rclpy.shutdown()