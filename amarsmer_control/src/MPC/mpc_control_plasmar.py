#!/usr/bin/env python3

# rclpy
from rclpy.node import Node, QoSProfile
from rclpy.qos import QoSDurabilityPolicy
import rclpy

# Common python libraries
import numpy as np
import time

# ROS2 msg libraries
from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import Pose

# Custom libraries
import mpc_plasmar
from amarsmer_interfaces.msg import InCtrl
import custom_functions as cf

class Controller(Node):
    def __init__(self):

        super().__init__('mpc_control', namespace='amarsmer')

        # The servo MPC is built for 4 thrusters, each mounted on a servomotor
        self.declare_parameter('nb_thrusters', 4) 
        self.nb_thrusters = self.get_parameter('nb_thrusters').get_parameter_value().integer_value
        if self.nb_thrusters != 4:
            raise ValueError(f"mpc_plasmar supports 4 thrusters, got {self.nb_thrusters}")

        self.declare_parameter('dt', 0.05)
        self.dt = self.get_parameter('dt').get_parameter_value().double_value

        self.InCtrl_subscriber = self.create_subscription(InCtrl, '/amarsmer/InCtrl', self.ctrl_callback, 10)
        self.mpcData_publisher = self.create_publisher(Float32MultiArray, "/amarsmer/ctrlData", 10)
        self.thruster_input_publisher = self.create_publisher(Float32MultiArray, "/thruster_input", 10)
        self.servo_input_publisher = self.create_publisher(Float32MultiArray, "/servo_input", 10)

        self.timer = self.create_timer(self.dt, self.move)

        # MPC Parameters
        self.mpc_horizon = 40
        self.mpc_time = 2.
        self.mpc_path = Path()
        linear_bound = 40.0 # [Newton]
        self.input_bounds = {"lower": np.array([-linear_bound]*self.nb_thrusters),
                             "upper": np.array([linear_bound]*self.nb_thrusters),
                             "idx":   np.arange(self.nb_thrusters)
                             }

        # Servomotor parameters (placeholder values)
        self.beta_bounds = {"min": -np.pi/2,  # [rad]
                            "max":  np.pi/2,  # [rad]
                            "max_rate": 0.3   # [rad/s]
                            }
        self.Q_beta = np.array([0]*self.nb_thrusters)             # weight on the distance to beta_ref (0 = angles are free)
        self.R_beta_dot = np.array([0.5]*self.nb_thrusters)  # weight on the servomotors' angular speed

        # Thruster geometry used in the thrust allocation matrix (placeholder values)
        self.R_arm = 0.15
        self.l_arm = 0.3
                             
        self.Q_weight = np.diag([70, # x
                                 70, # y 
                                 70, # z
                                 15, # qw
                                 15, # qx
                                 15, # qy
                                 15, # qz
                                 1, # u
                                 1, # v
                                 1, # w
                                 1, # p
                                 1, # q
                                 1  # r
                                 ])
        
        self.R_weight = np.diag([0.008]*self.nb_thrusters) # equal for every thruster

        # Initialize MPC solver
        self.controller = None #Updated at the start of spin
        self.state = None

        # Last commanded servomotor angles
        self.beta = np.zeros(self.nb_thrusters)

    def get_time(self):
        s,ns = self.get_clock().now().seconds_nanoseconds()
        return s + ns*1e-9

    def ctrl_callback(self, msg):
        # State and path are published by the manager already in NED/FRD
        # State: x,y,z,qw,qx,qy,qz,u,v,w,p,q,r
        self.state = np.array(msg.state.data)

        # Renormalize (the message is Float32, so the norm can drift slightly)
        self.state[3:7] /= np.linalg.norm(self.state[3:7])

        self.mpc_path = msg.path

    def move(self):

        if self.controller is None:
            self.controller = mpc_plasmar.MPCController(horizon = self.mpc_horizon,
                                                      time = self.mpc_time,
                                                      Q_weight = self.Q_weight,
                                                      R_weight = self.R_weight,
                                                      input_bounds = self.input_bounds,
                                                      beta_bounds = self.beta_bounds,
                                                      Q_beta = self.Q_beta,
                                                      R_beta_dot = self.R_beta_dot,
                                                      R_arm = self.R_arm,
                                                      l_arm = self.l_arm
                                                      )

        if self.state is None:
            return

        # MPC control
        u = np.zeros(self.nb_thrusters).reshape(-1,1)

        if self.mpc_path.poses: # Make sure the path is not empty
            # If the servomotor angles are measured, pass them with beta_current=...
            # Otherwise the previously commanded angles are used
            u, self.beta = self.controller.solve(path=self.mpc_path, x_current=self.state)
            
        # Check for solver error
        status = self.controller.error_msg
        if status != "":
            self.get_logger().info(f'Status error: {status}\nDefaulting to previous output')

        # Compute loss function
        target_temp = cf.compute_target(self.mpc_path, self.dt, quat = True)
        target = np.array(target_temp).reshape(-1,1)

        # q and -q are the same orientation: put the target quaternion on the
        # same side as the state so the loss doesn't see a fake error
        if np.dot(target[3:7, 0], self.state[3:7]) < 0:
            target[3:7] = -target[3:7]

        error = self.state.reshape(-1,1) - target
        
        crit_x = error.transpose() @ self.Q_weight @ error
        crit_u = u.transpose() @ self.R_weight @ u
        loss = [crit_x, crit_u]

        # Publish controller data
        publisher_msg = Float32MultiArray()
        publisher_msg.data = loss
        self.mpcData_publisher.publish(publisher_msg)

        # Publish thruster input
        publisher_msg = Float32MultiArray()
        publisher_msg.data = u
        self.thruster_input_publisher.publish(publisher_msg)

        # Publish servomotor angles
        publisher_msg = Float32MultiArray()
        publisher_msg.data = self.beta
        self.servo_input_publisher.publish(publisher_msg)

rclpy.init()
node = Controller()
rclpy.spin(node)
node.destroy_node()
rclpy.shutdown()