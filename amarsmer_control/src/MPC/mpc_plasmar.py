# Remove syntax warnings from acados
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

# Regular imports
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import casadi as ca
import numpy as np
import math
import custom_functions as cf

# Number of body states: x, y, z, qw, qx, qy, qz, u, v, w, p, q, r
NX_BODY = 13
# Number of thrusters / servomotors
NB_THR = 4

# Utility to get quaternion as [w, x, y, z] (ROS stores it as x, y, z, w)
def get_quaternion(q):
    quat = np.array([q.w, q.x, q.y, q.z])
    return quat / np.linalg.norm(quat)

# Utility: rotation matrix (body -> world) from quaternion [w, x, y, z]
def quat_to_rot(quat):
    qw, qx, qy, qz = quat
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy)]
    ])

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

# Model export
def skew(a):
    return ca.vertcat(
        ca.horzcat(0.0,   -a[2],  a[1]),
        ca.horzcat(a[2],   0.0,  -a[0]),
        ca.horzcat(-a[1],  a[0],  0.0)
    )

def export_underwater_model(R_arm=0.15, l_arm=0.3):

    robot_mass, inertia, added_masses, drag, quad_drag, cog, cob = cf.read_model()

    cog = [cog[0], -cog[1], -cog[2]]
    cob = [cob[0], -cob[1], -cob[2]]

    model = AcadosModel()
    model.name = "servo_robot_model"

    ############################################################
    # States
    ############################################################

    x = ca.SX.sym('x')
    y = ca.SX.sym('y')
    z = ca.SX.sym('z')

    # Orientation as a unit quaternion (body -> world)
    qw = ca.SX.sym('qw')
    qx = ca.SX.sym('qx')
    qy = ca.SX.sym('qy')
    qz = ca.SX.sym('qz')

    u = ca.SX.sym('u')
    v = ca.SX.sym('v')
    w = ca.SX.sym('w')
    p = ca.SX.sym('p')
    q = ca.SX.sym('q')
    r = ca.SX.sym('r')

    # Servomotor angles (one per thruster)
    beta1 = ca.SX.sym('beta1')
    beta2 = ca.SX.sym('beta2')
    beta3 = ca.SX.sym('beta3')
    beta4 = ca.SX.sym('beta4')

    X = ca.vertcat(
        x, y, z,
        qw, qx, qy, qz,
        u, v, w,
        p, q, r,
        beta1, beta2, beta3, beta4
    )

    ############################################################
    # State derivatives
    ############################################################

    Xdot = ca.SX.sym('Xdot', NX_BODY + NB_THR)

    ############################################################
    # Controls
    ############################################################

    # Thrust of each thruster
    U_thr = ca.vertcat(*[
        ca.SX.sym(f'u{i+1}')
        for i in range(NB_THR)
    ])

    # Angular speed of each servomotor. The rate is the control (and not the
    # angle) so that a maximum angular speed is a simple bound on the input.
    U_beta = ca.vertcat(*[
        ca.SX.sym(f'beta_dot{i+1}')
        for i in range(NB_THR)
    ])

    U = ca.vertcat(U_thr, U_beta)

    ############################################################
    # Kinematics
    ############################################################

    # Rotation matrix from the quaternion (body -> world)
    R = ca.vertcat(
        ca.horzcat(1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)),
        ca.horzcat(2*(qx*qy + qw*qz),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)),
        ca.horzcat(2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx*qx + qy*qy))
    )

    nu1 = ca.vertcat(u, v, w)
    nu2 = ca.vertcat(p, q, r)

    pos_dot = ca.mtimes(R, nu1)

    # q_dot = 0.5 * q (x) [0, p, q, r]
    qw_dot = 0.5 * (-qx * p - qy * q - qz * r)
    qx_dot = 0.5 * ( qw * p + qy * r - qz * q)
    qy_dot = 0.5 * ( qw * q - qx * r + qz * p)
    qz_dot = 0.5 * ( qw * r + qx * q - qy * p)

    quat_dot = ca.vertcat(qw_dot, qx_dot, qy_dot, qz_dot)

    ############################################################
    # Mass matrices
    ############################################################

    a_u, a_v, a_w, a_p, a_q, a_r = added_masses
    ix,ixy,ixz,iy,iyz,iz= inertia

    Ib = ca.DM([[ ix,  -ixy, -ixz],
                [-ixy,  iy,  -iyz],
                [-ixz, -iyz,  iz]])

    M_11 = robot_mass * ca.DM.eye(3)
    M_12 = -robot_mass * skew(cog)
    M_21 = robot_mass * skew(cog)
    M_22 = Ib

    M_rb = ca.vertcat(ca.horzcat(M_11, M_12),
                      ca.horzcat(M_21, M_22))

    A_11 = -ca.DM([[a_u, 0.0, 0.0],
                  [0.0, a_v, 0.0],
                  [0.0, 0.0, a_w]])

    A_12 = ca.SX.zeros(3, 3) # Currently neglecting off-diagonal components but this makes it easier to edit later on should it change

    A_21 = ca.SX.zeros(3, 3)

    A_22 = -ca.DM([[a_p, 0.0, 0.0],
                  [0.0, a_q, 0.0],
                  [0.0, 0.0, a_r]])

    M_a = ca.vertcat(ca.horzcat(A_11, A_12),
                      ca.horzcat(A_21, A_22))

    M = M_rb + M_a

    ############################################################
    # Coriolis / centripetal matrices
    ############################################################

    Cb_11 = robot_mass * skew(nu2)
    Cb_12 = -robot_mass * ca.mtimes(skew(nu2), skew(cog))
    Cb_21 = robot_mass * ca.mtimes(skew(nu2), skew(cog))
    Cb_22 = ca.mtimes(skew(nu2), Ib)

    # Rigid body
    C_rb = ca.vertcat(ca.horzcat(Cb_11, Cb_12),
                      ca.horzcat(Cb_21, Cb_22))

    # Added mass (diagonal added-mass matrix)
    m11 = ca.mtimes(A_11, nu1)
    m12 = ca.mtimes(A_12, nu2)
    m21 = ca.mtimes(A_21, nu1)
    m22 = ca.mtimes(A_22, nu2)

    Cb_11 = ca.SX.zeros(3, 3)
    Cb_12 = -skew(m11 + m12) 
    Cb_21 = -skew(m11 + m12) # Inefficient but helps remembering this is not a mistake when compiling the matrices
    Cb_22 = -skew(m21 + m22)

    C_a = ca.vertcat(ca.horzcat(Cb_11, Cb_12),
                     ca.horzcat(Cb_21, Cb_22))

    C = C_rb + C_a

    ############################################################
    # Damping
    ############################################################

    d_u, d_v, d_w, d_p, d_q, d_r = drag

    dq_u, dq_v, dq_w, dq_p, dq_q, dq_r = quad_drag

    Dv = -ca.diag(ca.vertcat(d_u,
                             d_v,
                             d_w,
                             d_p,
                             d_q,
                             d_r))

    Dq = -ca.diag(ca.vertcat(dq_u * ca.fabs(u),
                             dq_v * ca.fabs(v),
                             dq_w * ca.fabs(w),
                             dq_p * ca.fabs(p),
                             dq_q * ca.fabs(q),
                             dq_r * ca.fabs(r)))

    D = Dv + Dq

    ############################################################
    # G vector
    ############################################################

    xg,yg,zg = cog
    xb,yb,zb = cob

    W = robot_mass * 9.81                       # Weight - m * g
    # Buoy = 1026 * 9.81 * 0.0135 * 3.14              # Buoyancy - rho * g * (robot's volume approximation)
    Buoy = 1.01**3 * (robot_mass + 6*0.07) * 9.81   # ≈ 153.8 N used by the gazebo simulator

    # Euler terms taken from the rotation matrix (R is body -> world):
    #   sin(theta)            = -R[2,0]
    #   cos(theta)*sin(phi)   =  R[2,1]
    #   cos(theta)*cos(phi)   =  R[2,2]
    s_theta = -R[2, 0]
    c_theta_s_phi = R[2, 1]
    c_theta_c_phi = R[2, 2]

    G = ca.vertcat(
        (W - Buoy) * s_theta,
        -(W - Buoy) * c_theta_s_phi,
        -(W - Buoy) * c_theta_c_phi,
        -(yg * W - yb * Buoy) * c_theta_c_phi + (zg * W - zb * Buoy) * c_theta_s_phi,
        (zg * W - zb * Buoy) * s_theta + (xg * W - xb * Buoy) * c_theta_c_phi,
        -(xg * W - xb * Buoy) * c_theta_s_phi - (yg * W - yb * Buoy) * s_theta
    )

    ############################################################
    # Velocity vector
    ############################################################

    nu = ca.vertcat(u, v, w, p, q, r)

    Cnu = ca.mtimes(C, nu)
    Dnu = ca.mtimes(D, nu)

    ############################################################
    # Thruster allocation matrix
    ############################################################

    # Rows: surge, sway, heave, roll, pitch, yaw
    # B depends on the servomotor angles, which are states of the model

    B = ca.vertcat(
        ca.horzcat( ca.cos(beta1),        ca.cos(beta2),        ca.sin(beta3),       ca.sin(beta4)),
        ca.horzcat( 0.0,                  0.0,                 -ca.cos(beta3),       ca.cos(beta4)),
        ca.horzcat(-ca.sin(beta1),       -ca.sin(beta2),        0.0,                 0.0),
        ca.horzcat(-R_arm*ca.sin(beta1),  R_arm*ca.sin(beta2),  R_arm*ca.cos(beta3), R_arm*ca.cos(beta4)),
        ca.horzcat(-l_arm*ca.sin(beta1), -l_arm*ca.sin(beta2), -R_arm*ca.sin(beta3), R_arm*ca.sin(beta4)),
        ca.horzcat(-R_arm*ca.cos(beta1),  R_arm*ca.cos(beta2),  0.0,                 0.0)
    )

    # +1 = CW, -1 = CCW (flip the columns of the ccw thrusters, if the TAM
    # above does not already account for them)
    spin = ca.diag(ca.DM([1.0, 1.0, -1.0, -1.0]))
    B = ca.mtimes(B, spin)

    ############################################################
    # Forces / moments
    ############################################################

    # B is written for the FLU body frame (Gazebo); T maps it to FRD
    # (remove T if the TAM above is already expressed in FRD)
    T = ca.diag(ca.DM([1.0, -1.0, -1.0, 1.0, -1.0, -1.0]))

    tau = ca.mtimes(T, ca.mtimes(B, U_thr))

    ############################################################
    # Dynamics
    ############################################################

    # M * nu_dot = tau - C*nu - D*nu - G

    nu_dot = ca.solve(
        M,
        tau - Cnu - Dnu - G
    )

    ############################################################
    # Complete state derivative
    ############################################################

    xdot = ca.vertcat(
        pos_dot,
        quat_dot,
        nu_dot,
        U_beta      # beta_dot is the control
    )

    ############################################################
    # acados model
    ############################################################

    model.x = X
    model.xdot = Xdot
    model.u = U

    model.f_expl_expr = xdot

    return model

class MPCController:
    def __init__(self,horizon=20, 
                      time=2.0,
                      Q_weight=None, 
                      R_weight=None, 
                      input_bounds=None,
                      beta_bounds=None,
                      Q_beta=None,
                      R_beta_dot=None,
                      beta_ref=None,
                      R_arm=0.15,
                      l_arm=0.3):

        self.N = horizon
        self.T = time
        self.dt = time / horizon

        self.Q = Q_weight   # 13 x 13 (body states, same as before)
        self.R = R_weight   # 4 x 4 (thrusts)
        self.input_bounds = input_bounds # Thrust bounds, same format as before (4 thrusters)

        # Servomotor limits (scalar or array of 4 for each entry)
        #   "min", "max": angle limits [rad]
        #   "max_rate"  : maximum angular speed [rad/s]
        # The default values are placeholders
        if beta_bounds is None:
            beta_bounds = {"min": -np.pi/2, "max": np.pi/2, "max_rate": 1.0}
        self.beta_min = np.broadcast_to(np.asarray(beta_bounds["min"], dtype=float), NB_THR).copy()
        self.beta_max = np.broadcast_to(np.asarray(beta_bounds["max"], dtype=float), NB_THR).copy()
        self.beta_rate = np.broadcast_to(np.asarray(beta_bounds["max_rate"], dtype=float), NB_THR).copy()

        # Servomotor weights: Q_beta penalizes the distance to beta_ref (zero by default, i.e. angles are free),
        # R_beta_dot penalizes the angular speed (must be > 0 to keep the QP well conditioned)
        self.Q_beta = np.zeros(NB_THR) if Q_beta is None else np.broadcast_to(np.asarray(Q_beta, dtype=float), NB_THR).copy()
        self.R_beta_dot = 1e-3 * np.ones(NB_THR) if R_beta_dot is None else np.broadcast_to(np.asarray(R_beta_dot, dtype=float), NB_THR).copy()
        self.beta_ref = np.zeros(NB_THR) if beta_ref is None else np.broadcast_to(np.asarray(beta_ref, dtype=float), NB_THR).copy()

        self.thrusters = NB_THR

        self.model = export_underwater_model(R_arm, l_arm)
        self.ocp = self._build_ocp()
        self.solver = AcadosOcpSolver(self.ocp, json_file='acados_ocp_servo.json')

        self.error_msg = ''

        self.previous_u = np.zeros(NB_THR)
        self.previous_beta = np.clip(np.zeros(NB_THR), self.beta_min, self.beta_max)
    
    def _build_ocp(self):
        model = self.model
        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = self.N

        nx = model.x.size()[0]   # 13 body states + 4 angles
        nu = model.u.size()[0]   # 4 thrusts + 4 angular speeds
        ny = nx + nu

        # Cost setup
        ocp.cost.cost_type = 'LINEAR_LS'
        ocp.cost.cost_type_e = 'LINEAR_LS'
        ocp.cost.W = np.eye(ny)
        ocp.cost.W[:NX_BODY, :NX_BODY] = self.Q
        ocp.cost.W[NX_BODY:nx, NX_BODY:nx] = np.diag(self.Q_beta)
        ocp.cost.W[nx:nx+NB_THR, nx:nx+NB_THR] = self.R
        ocp.cost.W[nx+NB_THR:, nx+NB_THR:] = np.diag(self.R_beta_dot)
        ocp.cost.W_e = np.eye(nx)
        ocp.cost.W_e[:NX_BODY, :NX_BODY] = self.Q
        ocp.cost.W_e[NX_BODY:, NX_BODY:] = np.diag(self.Q_beta)
        x0 = np.zeros(nx)
        x0[3] = 1.0  # identity quaternion
        ocp.constraints.x0 = x0
        ocp.cost.yref = np.zeros(ny)
        ocp.cost.yref_e = np.zeros(nx)

        ocp.cost.Vx = np.vstack([np.eye(nx), np.zeros((nu, nx))])
        ocp.cost.Vu = np.vstack([np.zeros((nx, nu)), np.eye(nu)])
        ocp.cost.Vx_e = np.eye(nx)

        # Input constraints: thrust bounds + maximum servomotor angular speed
        ocp.constraints.lbu = np.concatenate((self.input_bounds["lower"], -self.beta_rate))
        ocp.constraints.ubu = np.concatenate((self.input_bounds["upper"],  self.beta_rate))
        ocp.constraints.idxbu = np.concatenate((self.input_bounds["idx"], NB_THR + np.arange(NB_THR)))

        # State constraints: servomotor angle limits (on the 4 beta states)
        beta_idx = np.arange(NX_BODY, nx)
        ocp.constraints.lbx = self.beta_min
        ocp.constraints.ubx = self.beta_max
        ocp.constraints.idxbx = beta_idx
        ocp.constraints.lbx_e = self.beta_min
        ocp.constraints.ubx_e = self.beta_max
        ocp.constraints.idxbx_e = beta_idx

        # Solver setup
        ocp.solver_options.qp_solver = 'FULL_CONDENSING_QPOASES'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        ocp.solver_options.tf = self.T

        return ocp
    
    def update_weights(self, Q_weight=None, R_weight=None, Q_beta=None, R_beta_dot=None):
        if Q_weight is not None:
            self.Q = Q_weight
        if R_weight is not None:
            self.R = R_weight
        if Q_beta is not None:
            self.Q_beta = np.broadcast_to(np.asarray(Q_beta, dtype=float), NB_THR).copy()
        if R_beta_dot is not None:
            self.R_beta_dot = np.broadcast_to(np.asarray(R_beta_dot, dtype=float), NB_THR).copy()

        # Rebuild OCP and solver
        self.ocp = self._build_ocp()
        self.solver = AcadosOcpSolver(self.ocp, json_file='acados_ocp_servo.json')

    def solve(self, path, x_current, beta_current=None):
        # x_current: 13 body states (same as before)
        # beta_current: measured servomotor angles (4). If None, the previously commanded angles are used.
        if beta_current is None:
            beta_current = self.previous_beta
        # Keep the initial angles inside the limits so the first stage is always feasible
        beta_current = np.clip(np.asarray(beta_current, dtype=float), self.beta_min, self.beta_max)

        x0 = np.concatenate((np.asarray(x_current, dtype=float), beta_current))

        poses = path.poses[:self.N + 1]
        if len(poses) < self.N + 1:
            poses += [poses[-1]] * (self.N + 1 - len(poses))

        x_refs, u_refs = [], []

        # q and -q are the same orientation: keep the reference quaternions
        # on the same side as the current state so the cost doesn't pull the
        # long way around
        anchor = np.array(x_current[3:7])
        quat_prev = None
        pos_prev = None
        
        for i in range(self.N + 1):
            pose = poses[i].pose
            pos = np.array([pose.position.x, pose.position.y, pose.position.z])
            quat = get_quaternion(pose.orientation)

            if np.dot(quat, anchor) < 0:
                quat = -quat
            anchor = quat

            if i > 0:
                d = pos - pos_prev

                # Body-frame linear velocity (mid-orientation between samples)
                quat_mid = quat + quat_prev
                quat_mid /= np.linalg.norm(quat_mid)
                R_mid = quat_to_rot(quat_mid)
                u, v, w = R_mid.T @ d / self.dt

                # Body-frame angular velocity
                p, q, r = quat_rel_rotvec(quat_prev, quat) / self.dt
            else:
                u = v = w = 0.0
                p = q = r = 0.0

            x_refs.append([*pos, *quat, u, v, w, p, q, r])

            quat_prev = quat
            pos_prev = pos

        self.solver.set(0, 'x', x0)
        self.solver.set(0, 'lbx', x0)
        self.solver.set(0, 'ubx', x0)

        x_refs = np.array(x_refs)  # shape (N+1, 13)
        u_refs = np.zeros((self.N, 2 * NB_THR))  # N x (4 thrusts + 4 angular speeds)

        for i in range(self.N):
            yref = np.concatenate((x_refs[i], self.beta_ref, u_refs[i]))
            self.solver.set(i, 'yref', yref)
        self.solver.set(self.N, 'yref', np.concatenate((x_refs[-1], self.beta_ref)))

        status = self.solver.solve()
        if status == 0: # No error
            U = np.array(self.solver.get(0, 'u'))[:NB_THR]               # thrusts
            beta_cmd = np.array(self.solver.get(1, 'x'))[NX_BODY:]       # servomotor angles at the next step
            self.previous_u = U.copy()
            self.previous_beta = beta_cmd.copy()
        else:
            self.error_msg = f"ACADOS solver failed with status {status} \nStatistics: {self.solver.print_statistics()}"
            U = self.previous_u
            beta_cmd = self.previous_beta

        return U, beta_cmd