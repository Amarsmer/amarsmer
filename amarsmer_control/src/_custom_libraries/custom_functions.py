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

def build_grad(B, mass, added_mass, inertia, drag, quad_drag, cog, cob, Qw, Rw, servo_arms=None):

    ########## Variable init ########

    # All the numerical parameters are injected from the start: with the full
    # 6x6 mass matrix (cog offset) a fully symbolic inversion would be huge.

    # numpy scalars (np.float64) have a .shape and sympy treats them as matrices
    # (sp.diag, scalar * Matrix, ...), so everything is cast to python floats
    mass = float(mass)
    added_mass = [float(a) for a in added_mass]
    inertia = [float(i) for i in inertia]
    drag = [float(d) for d in drag]
    quad_drag = [float(d) for d in quad_drag]
    cog = [float(c) for c in cog]
    cob = [float(c) for c in cob]
    if servo_arms is None:
        B = np.array(B, dtype=float)

    # Same frame convention as the MPC: cog and cob are flipped to FRD
    cog = [cog[0], -cog[1], -cog[2]]
    cob = [cob[0], -cob[1], -cob[2]]

    # Time
    t = sp.Symbol('t')

    # Position
    x = sp.Function('x', real=True)(t)
    y = sp.Function('y', real=True)(t)
    z = sp.Function('z', real=True)(t)

    # Orientation as a unit quaternion (body -> world)
    qw = sp.Function('qw', real=True)(t)
    qx = sp.Function('qx', real=True)(t)
    qy = sp.Function('qy', real=True)(t)
    qz = sp.Function('qz', real=True)(t)

    # Speeds
    u = sp.Function('u', real=True)(t)
    v = sp.Function('v', real=True)(t)
    w = sp.Function('w', real=True)(t)
    p = sp.Function('p', real=True)(t)
    q = sp.Function('q', real=True)(t)
    r = sp.Function('r', real=True)(t)

    # Control inputs
    nb_thr = B.shape[1] if servo_arms is None else 4  # Servo robot: one servomotor per thruster

    U_thr = sp.Matrix(
        sp.symbols(f'U1:{nb_thr + 1}')
    )
    U = U_thr

    if servo_arms is not None: # The servomotor angles are controls too, [thrusts, angles]
        R_arm, l_arm = servo_arms
        beta = sp.Matrix(sp.symbols(f'beta1:{nb_thr + 1}'))
        U = sp.Matrix([*U_thr, *beta])

    # Weights
    Qw = sp.Matrix(Qw)
    Rw = sp.Matrix(Rw)

    ########## Model ##########

    def skew(a):
        return sp.Matrix([[0,     -a[2],  a[1]],
                          [a[2],   0,    -a[0]],
                          [-a[1],  a[0],  0]])

    # Kinematic model
    nu1 = sp.Matrix([u, v, w])
    nu2 = sp.Matrix([p, q, r])
    nu = sp.Matrix([u, v, w, p, q, r])

    R = sp.Matrix([[1 - 2*(qy*qy + qz*qz),         2*(qx*qy - qw*qz),         2*(qx*qz + qw*qy)],
                   [    2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz),         2*(qy*qz - qw*qx)],
                   [    2*(qx*qz - qw*qy),         2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)]])

    pos_dot = R * nu1

    # q_dot = 0.5 * q (x) [0, p, q, r]
    quat_dot = sp.Matrix([0.5 * (-qx*p - qy*q - qz*r),
                          0.5 * ( qw*p + qy*r - qz*q),
                          0.5 * ( qw*q - qx*r + qz*p),
                          0.5 * ( qw*r + qx*q - qy*p)])

    # Mass matrices
    a_u, a_v, a_w, a_p, a_q, a_r = added_mass
    ix, ixy, ixz, iy, iyz, iz = inertia

    Ib = sp.Matrix([[ ix,  -ixy, -ixz],
                    [-ixy,  iy,  -iyz],
                    [-ixz, -iyz,  iz]])

    cog_skew = skew(cog)

    M_rb = sp.Matrix(sp.BlockMatrix([[mass * sp.eye(3), -mass * cog_skew],
                                     [mass * cog_skew,   Ib]]))

    A_11 = -sp.diag(a_u, a_v, a_w)
    A_22 = -sp.diag(a_p, a_q, a_r)

    M_a = sp.diag(A_11, A_22)

    M = M_rb + M_a

    # M is constant, inverse is computed numerically
    M_inv = sp.Matrix(np.linalg.inv(np.array(M.tolist(), dtype=float)))

    # Coriolis / centripetal
    C_rb = sp.Matrix(sp.BlockMatrix([[mass * skew(nu2),              -mass * skew(nu2) * cog_skew],
                                     [mass * skew(nu2) * cog_skew,           skew(nu2) * Ib]]))

    m1 = A_11 * nu1
    m2 = A_22 * nu2

    C_a = sp.Matrix(sp.BlockMatrix([[sp.zeros(3, 3), -skew(m1)],
                                    [-skew(m1),      -skew(m2)]]))

    C = C_rb + C_a

    # Damping (linear + quadratic)
    d_u, d_v, d_w, d_p, d_q, d_r = drag
    dq_u, dq_v, dq_w, dq_p, dq_q, dq_r = quad_drag

    Dv = -sp.diag(d_u, d_v, d_w, d_p, d_q, d_r)

    Dq = -sp.diag(dq_u * sp.Abs(u),
                  dq_v * sp.Abs(v),
                  dq_w * sp.Abs(w),
                  dq_p * sp.Abs(p),
                  dq_q * sp.Abs(q),
                  dq_r * sp.Abs(r))

    D = Dv + Dq

    # Restoring forces
    xg, yg, zg = cog
    xb, yb, zb = cob

    W = mass * 9.81
    Buoy = 1.01**3 * (mass + 6*0.07) * 9.81

    # Euler terms taken from the rotation matrix
    s_theta = -R[2, 0]
    c_theta_s_phi = R[2, 1]
    c_theta_c_phi = R[2, 2]

    G = sp.Matrix([(W - Buoy) * s_theta,
                   -(W - Buoy) * c_theta_s_phi,
                   -(W - Buoy) * c_theta_c_phi,
                   -(yg * W - yb * Buoy) * c_theta_c_phi + (zg * W - zb * Buoy) * c_theta_s_phi,
                   (zg * W - zb * Buoy) * s_theta + (xg * W - xb * Buoy) * c_theta_c_phi,
                   -(xg * W - xb * Buoy) * c_theta_s_phi - (yg * W - yb * Buoy) * s_theta])

    # B is written for FLU, T maps it to FRD (the state is NED / FRD)
    T_frd = sp.diag(1, -1, -1, 1, -1, -1)

    if servo_arms is None:
        B_mat = sp.Matrix(B)

    else: # Thrust allocation depends on the servomotor angles
        cos = sp.cos
        sin = sp.sin
        b1, b2, b3, b4 = beta

        # in build_grad (servo branch), replacing B_mat and the spin line
        B_mat = sp.Matrix([[       cos(b1),          cos(b2),          sin(b3),         -sin(b4)],
                           [       0      ,          0      ,         -cos(b3),         -cos(b4)],
                           [      -sin(b1),          sin(b2),          0      ,          0      ],
                           [-R_arm*sin(b1),   -R_arm*sin(b2),    R_arm*cos(b3),   -R_arm*cos(b4)],
                           [-l_arm*sin(b1),    l_arm*sin(b2),    R_arm*sin(b3),    R_arm*sin(b4)],
                           [-R_arm*cos(b1),    R_arm*cos(b2),          0      ,          0      ]])

    Tau = B_mat * U_thr

    nu_dot = M_inv * (Tau - C * nu - D * nu - G)

    ########## State ##########

    # The quaternion is directly in the state, so cost state = physical state
    X_cost = sp.Matrix([x, y, z,
                        qw, qx, qy, qz,
                        u, v, w,
                        p, q, r])

    # Time derivative of the state
    X_cost_dot = sp.Matrix.vstack(pos_dot,
                                  quat_dot,
                                  nu_dot)

    ########## Second derivative ##########

    X_cost_ddot = sp.diff(X_cost_dot, t)

    # Replace the derivatives by their expressions
    deriv_subs = {sp.diff(state, t): dstate
                  for state, dstate in zip(X_cost, X_cost_dot)}

    X_cost_ddot = X_cost_ddot.subs(deriv_subs)

    ########## Target ##########

    x_d, y_d, z_d = sp.symbols('x_d y_d z_d')
    qw_d, qx_d, qy_d, qz_d = sp.symbols('qw_d qx_d qy_d qz_d')
    u_d, v_d, w_d, p_d, q_d, r_d = sp.symbols('u_d v_d w_d p_d q_d r_d')

    T_cost = sp.Matrix([x_d, y_d, z_d,
                        qw_d, qx_d, qy_d, qz_d,
                        u_d, v_d, w_d,
                        p_d, q_d, r_d])

    ########## Gradient computation ##########

    # Cost parameters
    dt, alpha1, alpha2 = sp.symbols('dt alpha1 alpha2')

    # Next state approximation
    X_k1_cost = X_cost + X_cost_dot * dt + X_cost_ddot * 0.5 * dt**2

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

    # Lambdify
    f = sp.lambdify([X_cost, T_cost, U, dt, alpha1, alpha2], full_gradient,
                    modules='numpy', cse=True)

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

# Fixed rotations between Gazebo's conventions (ENU world, FLU body) and NED world, FRD body
R_ENU_TO_NED = R.from_matrix([[0., 1., 0.],
                              [1., 0., 0.],
                              [0., 0., -1.]])   # x_ned = y_enu, y_ned = x_enu, z_ned = -z_enu
R_FLU_TO_FRD = R.from_matrix([[1., 0., 0.],
                              [0., -1., 0.],
                              [0., 0., -1.]])   # body: 180 deg about x

def odometry(msg, quat = False, NED = False):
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

    rot = R.from_quat([qx, qy, qz, qw])

    # Extract twist
    twist = msg.twist.twist

    u = twist.linear.x
    v = twist.linear.y
    w = twist.linear.z

    p = twist.angular.x
    q = twist.angular.y
    r = twist.angular.z

    if NED: # Gazebo publishes ENU world / FLU body, convert to NED world / FRD body
        x, y, z = y, x, -z
        rot = R_ENU_TO_NED * rot * R_FLU_TO_FRD
        v, w, q, r = -v, -w, -q, -r

    if quat: # Use quaternion directly, [w, x, y, z] like the rest of the code
        qx, qy, qz, qw = rot.as_quat()
        pose = [x,y,z,qw,qx,qy,qz]

    else:
        # Convert quaternion to roll, pitch, yaw
        roll, pitch, yaw = rot.as_euler('xyz', degrees=False)

        pose = [x,y,z,roll,pitch,yaw]

    twist = [u,v,w,p,q,r]

    return pose, twist

########################################
# 
# Quaternion
# 
########################################

def get_quaternion(q):
    # ROS orientation message -> [w, x, y, z]
    arr = np.array([q.w, q.x, q.y, q.z])
    return arr / np.linalg.norm(arr)

def planeFromQuaternion(inState):
    # Extract position
    x,y,z = inState[0:3]
 
    # Convert and extract euler angles, the state quaternion is [w, x, y, z]
    qw, qx, qy, qz = inState[3:7]
    phi,theta,psi = R.from_quat([qx, qy, qz, qw]).as_euler('xyz')
 
    # Extract robot frame's speeds
    u,v,r = inState[7:]
 
    return np.array([x,y,psi,u,v,r]).reshape(-1,1)

# Utility: relative rotation vector (body frame) going from quaternion a to b
def quat_rel_rotvec(a, b):
    # dq = conj(a) * b
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    dw = aw*bw + ax*bx + ay*by + az*bz
    dx = aw*bx - ax*bw - ay*bz + az*by
    dy = aw*by + ax*bz - ay*bw - az*bx
    dz = aw*bz - ax*by + ay*bx - az*bw
    if dw < 0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz
    vec = np.array([dx, dy, dz])
    n = np.linalg.norm(vec)
    if n < 1e-9:
        return 2.0 * vec
    return 2.0 * math.atan2(n, dw) * vec / n


# Utility: rotation matrix (body -> world) from quaternion [w, x, y, z]
def quat_to_rot(quat):
    qw, qx, qy, qz = quat
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)]
    ])

def quaternion_multiply(q0, q1):
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    return np.array([w0*w1 - x0*x1 - y0*y1 - z0*z1,
                     w0*x1 + x0*w1 + y0*z1 - z0*y1,
                     w0*y1 - x0*z1 + y0*w1 + z0*x1,
                     w0*z1 + x0*y1 - y0*x1 + z0*w1])

def quaternion_error(q2, q1): # Returns "q2-q1"
    q1 = quaternion_conjugate(q1)  # inverse of a unit quaternion
    return quaternion_multiply(q2, q1)

def quat_enu_to_ned(q):
    S = 1.0 / np.sqrt(2.0)
    Q_ENU_TO_NED = np.array([0.0, S, S, 0.0])
    Q_FRD_CONJ   = np.array([0.0, 1.0, 0.0, 0.0])   # conjugate of the 180 deg x-rotation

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
    # q is [w, x, y, z], scipy wants [x, y, z, w]
    rot = R.from_quat([q[1], q[2], q[3], q[0]])
    phi, theta, psi = rot.as_euler('xyz', degrees=False)
    return phi, theta, psi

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

def compute_target(path, dt, shift = 0, quat = False):

    # Extract current target and next step target
    poses = path.poses[shift:shift+2]
    present = poses[0].pose
    future = poses[1].pose

    # Compute position
    pos_prev = np.array([present.position.x, present.position.y, present.position.z])
    pos = np.array([future.position.x, future.position.y, future.position.z])

    # Compute orientation
    quat_prev = get_quaternion(present.orientation)
    quat_next = get_quaternion(future.orientation)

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