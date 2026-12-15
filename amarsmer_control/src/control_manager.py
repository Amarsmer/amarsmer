#!/usr/bin/env python3

# rclpy
from rclpy.node import Node, QoSProfile
from rclpy.qos import QoSDurabilityPolicy
import rclpy

# Common python libraries
import numpy as np
from datetime import datetime

# ROS2 msg libraries
from std_msgs.msg import String, Bool, Float32, Float32MultiArray
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Pose, Twist, Point, Quaternion, Vector3
from visualization_msgs.msg import Marker

# Custom libraries
from urdf_parser_py import urdf
from amarsmer_interfaces.srv import RequestPath
from amarsmer_interfaces.msg import InCtrl
import custom_functions as cf

class Controller(Node):
    def __init__(self):

        super().__init__('control_manager', namespace='amarsmer')

        # Parameters
        self.declare_parameter('controller_type', 'MPC') 
        self.controller_type = self.get_parameter('controller_type').get_parameter_value().string_value

        self.declare_parameter('network_name', '') # Used by the AI controller, relevant here for data name
        network = self.get_parameter('network_name').get_parameter_value().string_value
        if network != '':
            network = f'_{network}'

        self.declare_parameter('comment', '')
        comment = self.get_parameter('comment').get_parameter_value().string_value
        if comment != '':
            comment = f'_{comment}'

        self.declare_parameter('nb_thrusters', 2) 
        self.nb_thrusters = self.get_parameter('nb_thrusters').get_parameter_value().integer_value

        self.declare_parameter('simulation', True) 
        self.isSimulation = self.get_parameter('simulation').get_parameter_value().bool_value

        self.declare_parameter('dt', 0.05)
        self.dt = self.get_parameter('dt').get_parameter_value().double_value

        # Subscribers
        self.odom_subscriber = self.create_subscription(Odometry, '/amarsmer/odom', self.odom_callback, 10)
        self.ready_subscriber = self.create_subscription(Bool, '/amarsmer/controller_ready', self.ready_callback, 10)
        self.thruster_input_sub = self.create_subscription(Float32MultiArray, "/thruster_input", self.thr_input_callback,10)

        if self.nb_thrusters == 4:
            self.servo_input_sub = self.create_subscription(Float32MultiArray, "/servo_input", self.servo_input_callback, 10)
            self.servo_input = None

        # Publishers
        self.controller_publisher = self.create_publisher(InCtrl, "/amarsmer/InCtrl", 10)
        self.pose_arrow_publisher = self.create_publisher(Marker, "/pose_arrow", 10)
        self.data_publisher = self.create_publisher(Float32MultiArray, "/monitoring_data", 10)

        # Create a client for path request
        self.client = self.create_client(RequestPath, '/path_request')

        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for service...")
            
        self.future = None # Used for client requests

        # Initiate variables
        self.time_set = False
        self.initial_time = None
        self.timer = self.create_timer(self.dt, self.timer_callback)

        self.current_pose = None
        self.current_twist = None

        self.data_pose = None

        self.ready = False
        self.init = False

        self.u = None

        self.pqr_filter = cf.PQRFilter(fs=1.0 / self.dt,
                                    cutoff=3.0,
                                    order=2,
                                    spike_threshold=2.0,
                                    )

        # Initialize controller 
        self.controller_path = Path()
        self.controller_path_ned = Path()

        # Path computation parameters
        if self.controller_type in ['MPC']:
            self.path_time = 2.5 # self.mpc_time 
            self.path_steps = 15 # self.mpc_horizon

        elif self.controller_type == 'AI': # send current target and next step target for gradient computation
            self.path_time = self.dt
            self.path_steps = 2

        # Initialize monitoring values
        self.monitoring = []

        column_names = ['t','x','y','z','phi','theta','psi','u','v','w','p','q','r','x_d','y_d','z_d','phi_d','theta_d','psi_d','u_d','v_d','w_d','p_d','q_d','r_d']
        column_names.extend([f'u{i+1}' for i in range(self.nb_thrusters)])

        if self.controller_type in ['AI','MPC']:
            self.ctrlData_subscriber = self.create_subscription(Float32MultiArray, '/amarsmer/ctrlData', self.ctrlData_callback, 10)

            if self.controller_type == 'AI':
                if self.nb_thrusters == 4: # servo robot, gradient on the thrusts and on the angles
                    ext_col = [*[f'beta{i+1}' for i in range(self.nb_thrusters)],
                               *[f'grad_u{i+1}' for i in range(self.nb_thrusters)],
                               *[f'grad_beta{i+1}' for i in range(self.nb_thrusters)], 'loss_x', 'loss_u']
                else:
                    ext_col = [*[f'grad{i+1}' for i in range(self.nb_thrusters)], 'loss_x', 'loss_u']
            
            elif self.controller_type in ['MPC']:
                if self.nb_thrusters == 4: # servo robot, gradient on the thrusts and on the angles
                    ext_col = [*[f'beta{i+1}' for i in range(self.nb_thrusters)], 'loss_x', 'loss_u']  

                else:
                    ext_col = ['loss_x', 'loss_u']  

            column_names.extend(ext_col)
            self.ctrl_data = [0]*len(ext_col)

        self.monitoring.append(column_names)

        self.t_record = self.get_time()
        self.t_copy_record = self.t_record

        robot_dict = {2 : 'ur',
                      3 : 'uvr',
                      4 : 'plasmar2',
                      6 : 'blueROV2',
                      8 : 'blueROV2Heavy'}

        ctrl = self.controller_type # Inefficient but more readable
        date = datetime.today().strftime('%Y_%m_%d-%H_%M_%S')
        sim = 'simulation' if self.isSimulation else 'real'
        robot = robot_dict[self.nb_thrusters]
        self.title = f'data/{ctrl}_data/{date}-{ctrl}_{robot}_{sim}{network}{comment}_data'

    def get_time(self):
        s,ns = self.get_clock().now().seconds_nanoseconds()
        return s + ns*1e-9

    def odom_callback(self, msg: Odometry):
        pose, twist = cf.odometry(msg, quat = True, NED=True)

        data_pose, data_twist = cf.odometry(msg, quat = False, NED=True)

        # Filter angular velocity [p, q, r]
        twist[3:6] = self.pqr_filter.update(twist[3:6])

        self.data_pose = data_pose
        self.data_twist = data_twist

        self.current_pose = pose
        self.current_twist = twist

    def ready_callback(self, msg: Bool):
        self.ready = msg.data
        if msg.data:
            self.get_logger().info(f'Controller ready')

    def ctrlData_callback(self, msg):
        self.ctrl_data = msg.data

    def thr_input_callback(self, msg):
        self.u = msg.data

    def servo_input_callback(self, msg):
        self.servo_input =  msg.data

    def timer_callback(self):
        if not self.ready:
            return

        if not self.init:
            self.get_logger().info('Controller node initiated')
            self.init = True

        if not self.time_set:
            self.initial_time = self.get_time()
            self.time_set = True
        
        current_time = self.get_time() - self.initial_time

        ## Update path
        # Check if previous future is still pending
        if self.future is not None:
            if self.future.done():
                try:
                    result = self.future.result()
                    if result is not None:
                        self.controller_path = result.path
                        self.controller_path_ned = cf.path_enu_to_ned(result.path)
                    else:
                        self.get_logger().error("Service returned None.")
                except Exception as e:
                    self.get_logger().error(f"Service call raised exception: {e}")
                finally:
                    self.future = None
                return

        # Send new request
        request = RequestPath.Request()
        request.path_request.data = np.linspace(current_time, current_time + self.path_time, int(self.path_steps), dtype=float)

        self.future = self.client.call_async(request)

        if self.current_pose is None or self.current_twist is None:
            return
        
        current_state = [*self.current_pose, 
                         *self.current_twist] 

        if self.controller_path.poses: # Make sure the path is not empty
            # Display the current desired pose if using gazebo
            if self.isSimulation:
                desired_pose = self.controller_path.poses[0].pose
                cf.create_pose_marker(desired_pose, self.pose_arrow_publisher) 

            # Send state and path to controller
            msg = InCtrl()
            msg.state = Float32MultiArray()
            msg.state.data = current_state
            msg.path = self.controller_path_ned
            self.controller_publisher.publish(msg)

        if self.u is None or (self.nb_thrusters == 4 and self.servo_input is None):
            return  

        # Update and save monitoring metrics to be graphed later
        if self.controller_path.poses:
            data_state = [*self.data_pose, 
                          *self.data_twist] 
                        
            data_target = cf.compute_target(self.controller_path_ned, self.dt, quat=False)

            data_array = [current_time, *data_state, *data_target, *self.u]

            if self.nb_thrusters == 4:
                data_array.extend(self.servo_input)

            if self.controller_type in ['AI','MPC']:
                data_array.extend(self.ctrl_data)

            if len(data_array) != len(self.monitoring[0]):
                self.get_logger().error(f'Monitoring row has {len(data_array)} values for {len(self.monitoring[0])} columns '
                                        f'(u: {len(self.u)}, ctrl_data: {len(self.ctrl_data)})')

                self.get_logger().info(f'Monitoring columns: {self.monitoring[0]}')
                return

            self.monitoring.append(data_array)

            publisher_msg = Float32MultiArray()
            publisher_msg.data = data_array
            self.data_publisher.publish(publisher_msg)

            if (current_time - self.t_record) > self.dt: # Update the saved file at set interval as doing so every step may corrupt the file if the callback is too frequent
                self.t_record = current_time
                np.save(self.title, self.monitoring)

            if (current_time - self.t_copy_record) > 10: # Larger files take longer to record and may get corrupted if the process is interrupted when writing. Saving a copy at reduced frequency reduces that risk.abs
                self.t_copy_record = current_time
                np.save(self.title+'_backup', self.monitoring)

rclpy.init()
node = Controller()
rclpy.spin(node)
node.destroy_node()
rclpy.shutdown()