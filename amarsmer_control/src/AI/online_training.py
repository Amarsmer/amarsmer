#!/usr/bin/env python3

import torch
import numpy as np
import custom_functions as cf


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


# Quaternions are [w, x, y, z], same as the MPC
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw - ax*bx - ay*by - az*bz,
                     aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw])


def quat_yaw(quat):
    qw, qx, qy, qz = quat
    return np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))


def quat_from_yaw(yaw):
    return np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])


def frameTransform(robot_coords, target_coords):
    """Robot pose expressed in the target frame (translated and rotated by the
    target yaw only, so gravity keeps pointing along z and the model stays valid).
    Returns the position, the quaternion of the robot, and the level part of the
    target orientation, all in that frame."""
    robot_coords = np.asarray(robot_coords).ravel()
    target_coords = np.asarray(target_coords).ravel()

    pos_r, quat_r = robot_coords[:3], robot_coords[3:7]
    pos_t, quat_t = target_coords[:3], target_coords[3:7]

    quat_r = quat_r / np.linalg.norm(quat_r)
    quat_t = quat_t / np.linalg.norm(quat_t)

    yaw_t = quat_yaw(quat_t)
    c, s = np.cos(yaw_t), np.sin(yaw_t)
    Rz = np.array([[c, -s, 0.],
                   [s,  c, 0.],
                   [0., 0., 1.]])

    pos = Rz.T @ (pos_r - pos_t)

    q_inv = quat_from_yaw(-yaw_t)
    quat = quat_mul(q_inv, quat_r)
    quat_t_level = quat_mul(q_inv, quat_t)

    return pos, quat, quat_t_level


def build_allocation(nb_thr, radius=0.15, hl=0.3):
    # Same matrices as the MPC
    if nb_thr == 2:
        B = np.array([[1.0,    1.0],
                      [0.0,    0.0],
                      [0.0,    0.0],
                      [0.0,    0.0],
                      [0.0,    0.0],
                      [radius, -radius]])

    elif nb_thr == 3:
        B = np.array([[1.0,    1.0,     0.0],
                      [0.0,    0.0,     1.0],
                      [0.0,    0.0,     0.0],
                      [0.0,    0.0,     0.0],
                      [0.0,    0.0,     0.0],
                      [radius, -radius, hl]])

    elif nb_thr == 6:
        B = np.array([[ 0.7071,  0.7071, -0.7071, -0.7071,  0.0,     0.0   ],
                      [ 0.7071, -0.7071,  0.7071, -0.7071,  0.0,     0.0   ],
                      [ 0.0,     0.0,     0.0,     0.0,     1.0,     1.0   ],
                      [ 0.0513, -0.0513,  0.0513, -0.0513, -0.1105,  0.1105],
                      [-0.0513, -0.0513,  0.0513,  0.0513, -0.0025, -0.0025],
                      [ 0.1665, -0.1665, -0.1750,  0.1750,  0.0,     0.0   ]])
        B = B @ np.diag([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])

    elif nb_thr == 8:
        B = np.array([[ 0.7071,  0.7071, -0.7071, -0.7071,  0.0,     0.0,     0.0,     0.0   ],
                      [ 0.7071, -0.7071,  0.7071, -0.7071,  0.0,     0.0,     0.0,     0.0   ],
                      [ 0.0,     0.0,     0.0,     0.0,     1.0,     1.0,     1.0,     1.0   ],
                      [ 0.0513, -0.0513,  0.0513, -0.0513, -0.215,   0.215,  -0.215,   0.215 ],
                      [-0.0513, -0.0513,  0.0513,  0.0513, -0.1205, -0.1205,  0.1155,  0.1155],
                      [ 0.1665, -0.1665, -0.1750,  0.1750,  0.0,     0.0,     0.0,     0.0   ]])
        B = B @ np.diag([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0])

    else:
        raise ValueError(f"Unsupported number of thrusters: {nb_thr}")


    T = np.diag([1.0, -1.0, -1.0, 1.0, -1.0, -1.0])
    B = T @ B
    
    return B


class PyTorchOnlineTrainer:
    STATE_DIM = 13  # x, y, z, qw, qx, qy, qz, u, v, w, p, q, r

    def __init__(self, nn_model, in_learning_rate=5e-4, order=1,
                 in_Q=None, in_R=None, nb_thr=2, dt=0.05):

        self.network = nn_model
        self.nb_thr = nb_thr
        self.order = order
        self.dt = dt  # physical time step used for the gradient

        self.Q = np.eye(self.STATE_DIM) if in_Q is None else in_Q
        self.R = np.eye(nb_thr) if in_R is None else in_R

        self.training = True
        self.learning_rate = in_learning_rate
        self.input_coefficient = 40.0  # output scaling

        self.optimizer = torch.optim.Adam(self.network.parameters(),
                                          lr=self.learning_rate)

        # Input history (for order > 1), filled on the first step
        self.input_list = [0.]*self.STATE_DIM*order
        self._history_empty = True

        # Outputs / monitoring
        self.u = np.zeros((nb_thr, 1))
        self.loss = None
        self.loss_display = np.zeros(2)
        self.gradient_display = np.zeros(nb_thr)
        self.error_display = None
        self.input_display = None
        self.state_display = None
        self.target_display = None
        self.target_frame = [0, 0, 0]
        self.trainer_set = False  # True once the first step has completed
        self.skew_display = None

        ## Modeling
        B = build_allocation(self.nb_thr)

        mass, inertia, added_masses, drag, quad_drag, cog, cob = cf.read_model()

        # Full 3D model, same as the MPC
        self.compute_gradient, _, _, _ = cf.build_grad(B, mass, added_masses, inertia, drag, quad_drag, cog, cob, self.Q, self.R)

    def reframe(self, state_in, target_in):

        def theta_s(x, y):  # Angle skew
            if x == 0: # prevents the singularity in x=0
                x = 1e-10
            return np.tanh(20.*x**2)*np.arctan(1.5*y/x)

        self.state_display = state_in.copy()
        self.target_display = target_in.copy()

        s = state_in.ravel()

        pos, quat, quat_t_level = frameTransform(state_in, target_in)
        self.target_frame = [*pos, wrap_angle(quat_yaw(quat))]

        angle_target = theta_s(pos[0], pos[1]) if self.nb_thr == 2 else 0.

        # Target orientation in the target frame (level part + skew)
        quat_target = quat_mul(quat_from_yaw(angle_target), quat_t_level)

        # q and -q are the same orientation, keep the state on the target side
        if np.dot(quat, quat_target) < 0:
            quat = -quat

        state = np.concatenate((pos, quat, s[7:13])).reshape(-1, 1)

        target = np.zeros((self.STATE_DIM, 1))
        target[3:7, 0] = quat_target

        return state, target, angle_target

    def compute_network_input(self, error):
        weight_matrix = np.diag([1/10, 1/10, 1/10,
                                 1, 1, 1, 1,
                                 1, 1, 1,
                                 1/(2*np.pi), 1/(2*np.pi), 1/(2*np.pi)])

        return (weight_matrix @ error).ravel()

    def step(self, state, target):
        """One control + (optional) training step. Returns u as a 1D array."""
        state = np.asarray(state).reshape(-1, 1)
        target = np.asarray(target).reshape(-1, 1)

        # q and -q are the same orientation, keep the state on the target side
        if np.dot(state[3:7, 0], target[3:7, 0]) < 0:
            state[3:7] = -state[3:7]

        # Error in the target frame
        # state_cost, target_cost, skew_angle = self.reframe(state, target)
        state_cost, target_cost, skew_angle = [state, target, 0]
        error = state_cost - target_cost

        self.skew_display = skew_angle

        network_input = self.compute_network_input(error)

        # Input history
        if self._history_empty:
            self.input_list = network_input.tolist()*self.order
            self._history_empty = False
        else:
            self.input_list = self.input_list[self.STATE_DIM:] + network_input.tolist()

        input_tensor = torch.tensor(self.input_list, dtype=torch.float32)

        # Forward pass
        if self.training:
            u_tensor = self.network(input_tensor)
        else:
            with torch.no_grad():
                u_tensor = self.network(input_tensor)

        # u_tensor = self.input_coefficient*u_tensor
        self.u = self.input_coefficient*u_tensor.detach().cpu().numpy().reshape(-1, 1)

        # Loss (monitoring, and automation in the node)
        crit_x = (error.T @ self.Q @ error).item()
        crit_u = (self.u.T @ self.R @ self.u).item()
        self.loss = crit_x + crit_u
        self.loss_display = np.array([crit_x, crit_u])

        grad = np.atleast_1d(self.compute_gradient(state_cost, target_cost, self.u, self.dt, 1/self.dt, 1/self.dt**2).squeeze())
        grad_tensor = torch.tensor(grad, dtype=torch.float32)
        self.gradient_display = grad.copy()

        # Training step
        if self.training:
            self.optimizer.zero_grad()
            u_tensor.backward(gradient=grad_tensor)
            self.optimizer.step()

        # Monitoring
        self.error_display = error.copy()
        self.input_display = network_input.copy()
        self.trainer_set = True

        return self.u.ravel()

    def reset(self, reset_optimizer=False):
        """Call after a discontinuity (e.g. robot teleported)."""
        self._history_empty = True
        if reset_optimizer:
            self.optimizer = torch.optim.Adam(self.network.parameters(),
                                              lr=self.learning_rate)