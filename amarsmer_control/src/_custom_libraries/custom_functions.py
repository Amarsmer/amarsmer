#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from visualization_msgs.msg import Marker
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfilt
from collections import deque
import numpy as np
import sympy as sp
import os
from ament_index_python.packages import get_package_share_directory
import yaml
import copy

########################################
# 
# Yaml reading 
# 
########################################

def read_model(file = "robot.yaml"):
    # Locate YAML file
    pkg_path = get_package_share_directory("amarsmer_control")

    yaml_path = os.path.join(
        pkg_path,
        "config",
        file
    )

    ## Load YAML
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)

    ## Robot properties
    robot = cfg["robot"]

    mass = robot["mass"]
    cog = robot["cog"]
    cob = robot["cob"]

    # Inertia tensor coefficients
    inertia = np.array(list(
    robot["inertia"].values()
    ))

    ## Hydrodynamics
    hydro = cfg["hydrodynamics"]

    # Added mass coefficients
    added_mass = np.array(list(
        hydro["added_mass"].values()
    ))

    # Linear damping coefficients
    linear_damping = np.array(list(
        hydro["linear_damping"].values()
    ))

    # Quadratic damping coefficients
    quadratic_damping = np.array(list(
        hydro["quadratic_damping"].values()
    ))

    return mass, inertia, added_mass, linear_damping, quadratic_damping, cog, cob

########################################
# 
# Gradient computation
# 
########################################

def build_grad(B, mass, added_mass, inertia, dampening, radius, half_length, Qw, Rw):

    ########## Variable init ########

    cos = sp.cos
    sin = sp.sin

    # Time
    t = sp.Symbol('t')

    # State variables
    x = sp.Function('x')(t)
    y = sp.Function('y')(t)
    psi = sp.Function('psi')(t)

    # Position derivatives
    x_dot, y_dot, psi_dot = sp.symbols('x_dot y_dot psi_dot')

    # Speeds
    u = sp.Function('u')(t)
    v = sp.Function('v')(t)
    r = sp.Function('r')(t)

    # Accelerations
    u_dot, v_dot, r_dot = sp.symbols('u_dot v_dot r_dot')

    # Dynamic parameters
    m = sp.Symbol('m')

    Xu_dot, Yv_dot, Nr_dot, Iz = sp.symbols('Xu_dot Yv_dot Nr_dot Iz')

    Xu, Yv, Nr = sp.symbols('Xu Yv Nr')

    # Control input / thruster geometry parameter
    R = sp.Symbol('R')
    hl = sp.Symbol('hl')

    # Control inputs
    nb_thr = B.shape[1]

    U = sp.Matrix(
        sp.symbols(f'U1:{nb_thr + 1}')
    )

    ########## Model ##########

    # Kinematic model
    eta = sp.Matrix([x,
                     y,
                     psi])

    nu = sp.Matrix([u,
                    v,
                    r])

    J = sp.Matrix([[cos(psi), -sin(psi), 0],
                   [sin(psi),  cos(psi), 0],
                   [0,         0,        1]])

    eta_dot = J * nu

    x_dot, y_dot, psi_dot = eta_dot

    # Dynamic model
    M = sp.Matrix([[m - Xu_dot, 0,          0],
                   [0,          m - Yv_dot, 0],
                   [0,          0,          Iz - Nr_dot]])

    C = sp.Matrix([[0,       -m*r,        Yv_dot*v],
                   [m*r,      0,          -Xu_dot*u],
                   [-Yv_dot*v, Xu_dot*u,  0]])

    D = -sp.Matrix([[Xu, 0,  0],
                    [0,  Yv, 0],
                    [0,  0,  Nr]])

    Tau = B * U

    nu_dot = M.inv() * (Tau - C * nu - D * nu)

    u_dot, v_dot, r_dot = nu_dot

    ########## Physical state ##########

    X = sp.Matrix([x,
                   y,
                   psi,
                   u,
                   v,
                   r])

    X_dot = sp.Matrix([x_dot,
                       y_dot,
                       psi_dot,
                       u_dot,
                       v_dot,
                       r_dot])

    ########## Cost state ##########

    # psi itself is retained in the physical state, but the cost
    # representation uses cos(psi) and sin(psi).

    X_cost = sp.Matrix([x,
                        y,
                        cos(psi),
                        sin(psi),
                        u,
                        v,
                        r])

    # Time derivative of the cost state
    X_cost_dot = sp.Matrix([x_dot,
                            y_dot,
                            -sin(psi) * psi_dot,
                            cos(psi) * psi_dot,
                            u_dot,
                            v_dot,
                            r_dot])

    ########## Second derivative ##########

    X_cost_ddot = sp.diff(X_cost_dot, t)

    X_cost_ddot = X_cost_ddot.subs({sp.diff(x, t): x_dot,
                                    sp.diff(y, t): y_dot,
                                    sp.diff(psi, t): psi_dot,
                                    sp.diff(u, t): u_dot,
                                    sp.diff(v, t): v_dot,
                                    sp.diff(r, t): r_dot})

    ########## Target ##########

    x_d, y_d, psi_d, u_d, v_d, r_d = sp.symbols('x_d y_d psi_d u_d v_d r_d')

    T = sp.Matrix([x_d,
                   y_d,
                   psi_d,
                   u_d,
                   v_d,
                   r_d])

    T_cost = sp.Matrix([x_d,
                        y_d,
                        cos(psi_d),
                        sin(psi_d),
                        u_d,
                        v_d,
                        r_d])

    ########## Gradient computation ##########

    # Cost parameters
    dt, alpha1, alpha2 = sp.symbols('dt alpha1 alpha2')

    # Next state approximation
    X_k1_cost = X_cost + X_cost_dot * dt + X_cost_ddot * 0.5* dt**2

    # First-order state/control gradient
    grad_U = sp.Matrix.hstack(*(sp.diff(X_cost_dot, control) for control in U))

    # Second-order state/control gradient
    gradd_U = sp.Matrix.hstack(*(sp.diff(X_cost_ddot, control) for control in U))

    # State cost gradient
    gradxJ = 2 * (Qw * (X_k1_cost - T_cost))

    # Control cost gradient
    graduJ = 2 * (Rw * U)

    # Time-dependent gradient
    time_gradient = alpha1 * dt * grad_U + alpha2 * 0.5 * dt**2 * gradd_U

    # Complete gradient
    full_gradient = time_gradient.T * gradxJ + graduJ

    # Copy full symbolic expression for supervision purposes
    symb_Ud = grad_U.copy()
    symb_Udd = gradd_U.copy()
    symb_full = full_gradient.copy()

    # Substitute parameters with given values
    added_mass_symbols = (Xu_dot,Yv_dot,Nr_dot)
    damping_symbols = (Xu,Yv,Nr)

    subs = {}
    subs.update({m: mass})
    subs.update(zip(added_mass_symbols,added_mass))
    subs.update({Iz: inertia})
    subs.update(zip(damping_symbols,dampening))
    subs.update({R: radius})
    subs.update({hl: half_length})

    # Lambdify
    f_num = full_gradient.subs(subs)
    f = sp.lambdify([X_cost, T_cost, U, dt, alpha1, alpha2],f_num,modules='numpy')

    return f, symb_full, symb_Ud, symb_Udd

########################################
# 
# Filter
# 
########################################

class PQRFilter: # Gazebo sometime outputs abnormal values for rotational speeds that need to be filtered
    def __init__(
        self,
        fs,
        cutoff=3.0,
        order=2,
        spike_threshold=2.0,
    ):
        self.fs = fs
        self.spike_threshold = spike_threshold

        # Butterworth low-pass filter
        self.sos = butter(
            order,
            cutoff,
            fs=fs,
            btype='low',
            output='sos'
        )

        # Filter state for p, q, r
        self.zi = np.zeros((self.sos.shape[0], 2, 3))

        # Previous samples for spike detection
        self.history = deque(maxlen=2)

    def update(self, pqr):
        """
        Input:
            pqr = [p, q, r]

        Output:
            filtered [p, q, r]
        """
        x = np.asarray(pqr, dtype=float)

        # First samples: nothing to compare against yet
        if len(self.history) < 2:
            self.history.append(x.copy())
            y, self.zi = sosfilt(
                self.sos,
                x.reshape(1, 3),
                axis=0,
                zi=self.zi
            )
            return y[0]

        x1 = self.history[-1]
        x2 = self.history[-2]

        # Linear prediction from the previous two samples
        prediction = x1 + (x1 - x2)

        # Detect isolated spikes
        deviation = np.abs(x - prediction)
        spike = deviation > self.spike_threshold

        # Replace only the channels containing a spike
        x_filtered = x.copy()
        x_filtered[spike] = prediction[spike]

        # Update history with the corrected sample
        self.history.append(x_filtered.copy())

        # Butterworth filtering
        y, self.zi = sosfilt(
            self.sos,
            x_filtered.reshape(1, 3),
            axis=0,
            zi=self.zi
        )

        return y[0]

########################################
# 
# Gazebo interaction
# 
########################################

def pause_gz(pause):
    os.system(f'gz service -s /world/ocean/control --reqtype gz.msgs.WorldControl --reptype gz.msgs.Boolean --req \'pause: {pause}\' --timeout 1000')

def set_pose_gz(pose):
    x,y,z,phi,theta,psi = pose.astype(float)
    qx, qy, qz, qw = R.from_euler('xyz',[phi, theta, psi]).as_quat()
    
    pause_gz(True)
    os.system(f'gz service -s /world/ocean/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req \'name: "amarsmer" position: {{ x: {x}, y: {y}, z: {z} }} orientation: {{ x: {qx}, y: {qy}, z: {qz}, w: {qw} }}\' --timeout 1000')
    pause_gz(False)

def set_current_gz(current_vector):
    x,y,z = current_vector
    os.system(f'gz topic -t "/ocean_current" -m gz.msgs.Vector3d -p "x: {x}, y: {y}, z: {z}"')

########################################
# 
# ROS2 interaction
# 
########################################

def odometry(msg, quat = False):
    # Extract pose
    msg_pose = msg.pose.pose

    # Extract position
    x = msg_pose.position.x
    y = msg_pose.position.y
    z = msg_pose.position.z

    # Extract orientation (quaternion)
    qx = msg_pose.orientation.x
    qy = msg_pose.orientation.y
    qz = msg_pose.orientation.z
    qw = msg_pose.orientation.w

    if quat: # Use quaternion directly
        pose = [x,y,z,qx,qy,qz,qw]

    else:
        # Convert quaternion to roll, pitch, yaw
        rot = R.from_quat([qx, qy, qz, qw])
        roll, pitch, yaw = rot.as_euler('xyz', degrees=False)

        pose = [x,y,z,roll,pitch,yaw]

    # Extract twist
    twist = msg.twist.twist

    u = twist.linear.x
    v = twist.linear.y
    w = twist.linear.z

    p = twist.angular.x
    q = twist.angular.y
    r = twist.angular.z

    twist = [u,v,w,p,q,r]

    return pose, twist

########################################
# 
# Quaternion
# 
########################################

def planeFromQuaternion(inState):
    # Extract position
    x,y,z = inState[0:3]

    #Convert and extract euler angles
    phi,theta,psi = R.from_quat(inState[3:7]).as_euler('xyz')

    # Extract robot frame's speeds
    u,v,r = inState[7:]

    return np.array([x,y,psi,u,v,r]).reshape(-1,1)

def quaternion_multiply(q0, q1): # From https://docs.ros.org/en/foxy/Tutorials/Intermediate/Tf2/Quaternion-Fundamentals.html
    """
    Multiplies two quaternions.

    Input
    :param q0: A 4 element array containing the first quaternion (q01, q11, q21, q31)
    :param q1: A 4 element array containing the second quaternion (q02, q12, q22, q32)
    Output

    :return: A 4 element array containing the final quaternion (q03,q13,q23,q33)

    """
    # Extract the values from q0
    w0 = q0[0]
    x0 = q0[1]
    y0 = q0[2]
    z0 = q0[3]

    # Extract the values from q1
    w1 = q1[0]
    x1 = q1[1]
    y1 = q1[2]
    z1 = q1[3]

    # Computer the product of the two quaternions, term by term
    q0q1_w = w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1
    q0q1_x = w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1
    q0q1_y = w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1
    q0q1_z = w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1

    # Create a 4 element array containing the final quaternion
    final_quaternion = np.array([q0q1_w, q0q1_x, q0q1_y, q0q1_z])

    # Return a 4 element array containing the final quaternion (q02,q12,q22,q32)
    return final_quaternion

def quaternion_error(q2, q1): # Returns "q2-q1"
    q1[3] *= -1 # Negate for inverse

    return quaternion_multiply(q2, q1)

def quat_enu_to_ned(q):
    S = 1.0 / np.sqrt(2.0)
    Q_ENU_TO_NED = np.array([0.0, S, S, 0.0])
    Q_FRD_CONJ   = np.array([0.0, -1.0, 0.0, 0.0])   # conjugate of the 180 deg x-rotation

    return quaternion_multiply(quaternion_multiply(Q_ENU_TO_NED, q), Q_FRD_CONJ)

def path_enu_to_ned(path):
    path = copy.deepcopy(path)
    for ps in path.poses:
        pos = ps.pose.position
        pos.x, pos.y, pos.z = pos.y, pos.x, -pos.z

        o = ps.pose.orientation
        qn = quat_enu_to_ned(np.array([o.w, o.x, o.y, o.z]))
        o.w, o.x, o.y, o.z = map(float, qn)
    return path

def quat_to_euler(q):
    rot = R.from_quat(q)
    phi, theta, psi = rot.as_euler('xyz', degrees=False)
    return phi, theta, psi

# Utility to get quaternion as [w, x, y, z] (ROS stores it as x, y, z, w)
def get_quaternion(q):
    arr = np.array([q.w, q.x, q.y, q.z])
    return arr / np.linalg.norm(arr)

# Utility: conjugate (= inverse for a unit quaternion)
def quaternion_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def make_pose(pose_list, quat = False): #TODO: Make it usable in 3D
    pose = Pose()

    if quat:
        # Position
        pose.position.x = float(pose_list[0])
        pose.position.y = float(pose_list[1])
        pose.position.z = float(pose_list[2])

        pose.orientation.x = float(pose_list[3])
        pose.orientation.y = float(pose_list[4])
        pose.orientation.z = float(pose_list[5])
        pose.orientation.w = float(pose_list[6])

    else:
        x = pose_list[0]
        y = pose_list[1]
        theta = pose_list[2]

        # Position
        pose.position.x = x
        pose.position.y = y
        pose.position.z = 0.0

        # Orientation from yaw (theta)
        qz = np.sin(theta / 2.0)
        qw = np.cos(theta / 2.0)

        pose.orientation.x = 0.0
        pose.orientation.y = 0.0
        pose.orientation.z = qz
        pose.orientation.w = qw

    return pose

def create_pose_marker(inPose, inPub):
    marker = Marker()
    marker.header.frame_id = "world"
    marker.type = Marker.ARROW
    marker.action = Marker.ADD
    marker.scale.x = 0.5  # shaft length
    marker.scale.y = 0.05  # shaft diameter
    marker.scale.z = 0.05  # head diameter
    marker.color.a = 1.0
    marker.color.r = 0.0
    marker.color.g = 0.0
    marker.color.b = 1.0
    marker.pose = inPose

    marker.id = 0
    marker.lifetime.sec = 0  # persistent

    inPub.publish(marker)

def compute_target_old(path, dt, shift = 0, quat = False):

        def get_yaw_from_quaternion(q):
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            return np.arctan2(siny_cosp, cosy_cosp)

        # Extract current target and next step target
        poses = path.poses[shift:shift+2]
        present = poses[0].pose
        future = poses[1].pose

        # Compute position
        x = future.position.x
        y = future.position.y
        psi = get_yaw_from_quaternion(future.orientation)
        psi = (psi + np.pi) % (2 * np.pi) - np.pi

        # Compute speeds
        dx = x - present.position.x
        dy = y - present.position.y
        u = np.hypot(dx, dy) / dt

        psi_prev = get_yaw_from_quaternion(present.orientation)

        psi_mid = (psi + psi_prev) / 2.0
        dx_b =  np.cos(psi_mid) * dx + np.sin(psi_mid) * dy
        dy_b = -np.sin(psi_mid) * dx + np.cos(psi_mid) * dy
        v = dy_b / dt 

        dpsi = (psi - psi_prev + np.pi) % (2 * np.pi) - np.pi
        r = dpsi / dt
        
        if sc:
            return [x, y, np.cos(psi), np.sin(psi), u, v, r]
        else:
            return [x, y, psi, u, v, r]

def compute_target(path, dt, shift = 0, quat = False):

    # Extract current target and next step target
    poses = path.poses[shift:shift+2]
    present = poses[0].pose
    future = poses[1].pose

    # Compute position
    pos_prev = np.array([present.position.x, present.position.y, present.position.z])
    pos = np.array([future.position.x, future.position.y, future.position.z])
    x, y, z = pos

    # Compute orientation
    quat_prev = get_quaternion(present.orientation)
    quat_next = get_quaternion(future.orientation)

    # q and -q are the same orientation: keep both on the same side
    if np.dot(quat_next, quat_prev) < 0:
        quat_next = -quat_next

    # Compute speeds
    d = pos - pos_prev

    # Body-frame linear velocity (mid-orientation between samples)
    # v_body = conj(q_mid) * [0, d] * q_mid
    quat_mid = quat_prev + quat_next
    quat_mid /= np.linalg.norm(quat_mid)
    d_quat = np.array([0.0, *d])
    d_body = quaternion_multiply(quaternion_multiply(quaternion_conjugate(quat_mid), d_quat), quat_mid)
    u, v, w = d_body[1:] / dt

    # Body-frame angular velocity from dq = conj(q_prev) * q_next
    dq = quaternion_multiply(quaternion_conjugate(quat_prev), quat_next)
    if dq[0] < 0:
        dq = -dq
    vec = dq[1:]
    n = np.linalg.norm(vec)
    if n < 1e-9:
        rotvec = 2.0 * vec
    else:
        rotvec = 2.0 * np.arctan2(n, dq[0]) * vec / n
    p, q, r = rotvec / dt

    if quat:
        return [x, y, z, *quat_next, u, v, w, p, q, r]
    else:
        phi, theta, psi = quat_to_euler(quat_next)
        return [x, y, z, phi, theta, psi, u, v, w, p, q, r]


########################################
# 
# Trajectory generation
# 
########################################

def seabed_scanning(t):
    """
    Calculate non-differentiated reference positions at a single time t.
    
    Parameters
    ----------
    t : float
        Time at which to evaluate the trajectory.
    
    Returns
    -------
    xr, yr, zr, phir, thetar, psir : float
        Reference positions and orientations at time t.
    """
    velmin = 0.5
    r = velmin / (np.pi / 4)
    R = r
    rr = 1.0
    pas = 0.25

    # --- Positions ---
    if t <= 4:
        xr = velmin * t
        yr = 0.0
    elif t <= 6:
        xr = velmin*4 + r*np.sin((t-4)*np.pi/4)
        yr = r - r*np.cos((t-4)*np.pi/4)
    elif t <= 16:
        xr = r + velmin*4
        yr = r + velmin*(t-6)
    elif t <= 20:
        xr = velmin*4 + 2*r - r*np.cos((t-16)*np.pi/4)
        yr = r + velmin*10 + r*np.sin((t-16)*np.pi/4)
    elif t <= 30:
        xr = 3*r + velmin*4
        yr = r + velmin*10 - velmin*(t-20)
    elif t <= 40:
        xr = 3*r + velmin*4 + (velmin/np.sqrt(3))*(t-30)
        yr = r + (velmin/np.sqrt(3))*(t-30)
    elif t <= 40+12*np.pi:
        xr = 3*r + velmin*4 + 10*velmin/np.sqrt(3) + R*(1 + np.cos(np.pi + rr*velmin*(t-40)))
        yr = r + 10*velmin/np.sqrt(3) + R*np.sin(np.pi + rr*velmin*(t-40))
    else:
        # Default to last known point
        xr = 3*r + velmin*4 + 10*velmin/np.sqrt(3) - R
        yr = r + 10*velmin/np.sqrt(3)

    # --- Z position ---
    if t <= 30:
        zr = 1.0
    elif t <= 40:
        zr = 1.0 + (velmin/np.sqrt(3))*(t-30)
    elif t <= 40+4*np.pi:
        zr = 1.0 + 10*velmin/np.sqrt(3)
    elif t <= 40+12*np.pi:
        zr = 1.0 + 10*velmin/np.sqrt(3) - pas*velmin*(t-40-4*np.pi)
    else:
        zr = 1.0 + 10*velmin/np.sqrt(3) - pas*velmin*8*np.pi  # last known point

    # --- Rotations ---
    phir = 0.0  # Roll is zero in all phases

    if t <= 30:
        thetar = 0.0
    elif t <= 40:
        thetar = -np.arcsin(1/np.sqrt(3))
    elif t <= 40+4*np.pi:
        thetar = -np.pi/6
    elif t <= 40+12*np.pi:
        thetar = -np.pi/6 + (np.pi/3)*((t-40-4*np.pi)/(8*np.pi))
    else:
        thetar = np.pi/6  # last known

    if t <= 4:
        psir = 0.0
    elif t <= 6:
        psir = (t-4)*np.pi/4
    elif t <= 16:
        psir = np.pi/2
    elif t <= 20:
        psir = np.pi/2 - (t-16)*np.pi/4
    elif t <= 30:
        psir = -np.pi/2
    elif t <= 40:
        psir = np.pi/4
    elif t <= 40+12*np.pi:
        psir = rr*velmin*(t-40)
    else:
        psir = rr*velmin*12*np.pi 

    return xr, yr, zr, phir, thetar, psir
