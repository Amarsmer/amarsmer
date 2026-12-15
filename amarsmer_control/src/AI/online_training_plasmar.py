#!/usr/bin/env python3

import torch
import numpy as np
import custom_functions as cf


class PyTorchOnlineTrainerServo:
    """Online trainer for a robot whose thrusters are mounted on servomotors (plasmar2).

    The network outputs the thrust and the angle of every servomotor, [u1..u4, beta1..beta4].
    The angles are rate limited like in the MPC. The gradient is computed with the angles that are
    actually applied and passed as is to the network (the rate limit is ignored).
    State and target are expressed in NED / FRD, quaternions are [w, x, y, z]."""

    STATE_DIM = 13  # x, y, z, qw, qx, qy, qz, u, v, w, p, q, r
    INPUT_DIM = 17  # Network input at each time step: STATE_DIM errors + 4 servomotor angles

    def __init__(self, nn_model, in_learning_rate=5e-4, order=1,
                 in_Q=None, in_R=None, nb_thr=4, dt=0.05,
                 Q_beta=None, R_beta_dot=None, beta_bounds=None, R_arm=0.15, l_arm=0.3):

        if nb_thr != 4:
            raise ValueError(f"The servo robot has 4 thrusters, got {nb_thr}")

        self.network = nn_model
        self.nb_thr = nb_thr
        self.order = order
        self.dt = dt  # physical time step used for the gradient

        self.Q = np.eye(self.STATE_DIM) if in_Q is None else in_Q
        self.R = np.eye(nb_thr) if in_R is None else in_R

        # Servomotor parameters
        self.Q_beta = np.zeros(nb_thr) if Q_beta is None else np.broadcast_to(np.asarray(Q_beta, dtype=float), nb_thr).copy()  # distance to beta = 0
        self.R_beta_dot = np.zeros(nb_thr) if R_beta_dot is None else np.broadcast_to(np.asarray(R_beta_dot, dtype=float), nb_thr).copy()  # angular speed

        if beta_bounds is None:
            beta_bounds = {"min": -np.pi/2, "max": np.pi/2, "max_rate": 0.3}
        beta_min = np.broadcast_to(np.asarray(beta_bounds["min"], dtype=float), nb_thr)
        beta_max = np.broadcast_to(np.asarray(beta_bounds["max"], dtype=float), nb_thr)
        self.beta_rate = np.broadcast_to(np.asarray(beta_bounds["max_rate"], dtype=float), nb_thr).copy()
        self.beta_mid = 0.5*(beta_max + beta_min)   # beta = mid + half*output, output in [-1, 1]
        self.beta_half = 0.5*(beta_max - beta_min)

        self.training = True
        self.learning_rate = in_learning_rate
        self.input_coefficient = 40.0  # thrust output scaling

        self.optimizer = torch.optim.Adam(self.network.parameters(),
                                          lr=self.learning_rate)

        # Input history (for order > 1), filled on the first step
        self.input_list = [0.]*self.INPUT_DIM*order
        self._history_empty = True

        # Controls and outputs / monitoring
        self.u = np.zeros((nb_thr, 1))
        self.beta = np.zeros(nb_thr)  # Last commanded angles
        self.loss = None
        self.loss_display = np.zeros(2)
        self.gradient_display = np.zeros(2*nb_thr)  # [thrusts, angles]
        self.error_display = None
        self.input_display = None
        self.trainer_set = False  # True once the first step has completed

        ## Modeling
        mass, inertia, added_masses, drag, quad_drag, cog, cob = cf.read_model()

        # Cost on [thrusts, angles]
        Rw = np.block([[self.R,                np.zeros((nb_thr, nb_thr))],
                       [np.zeros((nb_thr, nb_thr)), np.diag(self.Q_beta)]])

        # Full 3D model, same as the MPC
        self.compute_gradient = cf.build_grad(None, mass, added_masses, inertia, drag, quad_drag, cog, cob, self.Q, Rw,
                                              servo_arms=(R_arm, l_arm))[0]

    def compute_network_input(self, error):
        weight_matrix = np.diag([1/10, 1/10, 1/10,
                                 1, 1, 1, 1,
                                 1, 1, 1,
                                 1/(2*np.pi), 1/(2*np.pi), 1/(2*np.pi)])

        return (weight_matrix @ error).ravel()

    def step(self, state, target):
        """One control + (optional) training step. Returns the thrusts and the servomotor angles as 1D arrays."""
        state = np.asarray(state, dtype=float).reshape(-1, 1)
        target = np.asarray(target, dtype=float).reshape(-1, 1)

        # q and -q are the same orientation, keep the state on the target side
        if np.dot(state[3:7, 0], target[3:7, 0]) < 0:
            state[3:7] = -state[3:7]

        error = state - target

        # Weighted error and current servomotor angles
        network_input = np.concatenate((self.compute_network_input(error),
                                       (self.beta - self.beta_mid)/self.beta_half))

        # Input history
        if self._history_empty:
            self.input_list = network_input.tolist()*self.order
            self._history_empty = False
        else:
            self.input_list = self.input_list[self.INPUT_DIM:] + network_input.tolist()

        input_tensor = torch.tensor(self.input_list, dtype=torch.float32)

        # Forward pass
        if self.training:
            out_tensor = self.network(input_tensor)
        else:
            with torch.no_grad():
                out_tensor = self.network(input_tensor)

        out = out_tensor.detach().cpu().numpy().ravel()
        n = self.nb_thr

        self.u = self.input_coefficient*out[:n].reshape(-1, 1)
        beta_cmd = self.beta_mid + self.beta_half*out[n:]

        # Servomotor rate limit
        max_step = self.beta_rate*self.dt
        beta_new = self.beta + np.clip(beta_cmd - self.beta, -max_step, max_step)
        beta_rate = (beta_new - self.beta)/self.dt

        # Loss (monitoring, and automation in the node)
        crit_x = (error.T @ self.Q @ error).item()
        crit_u = (self.u.T @ self.R @ self.u).item() + np.sum(self.Q_beta*beta_new**2) + np.sum(self.R_beta_dot*beta_rate**2)
        self.loss = crit_x + crit_u
        self.loss_display = np.array([crit_x, crit_u])

        controls = np.concatenate((self.u.ravel(), beta_new)).reshape(-1, 1)
        grad = np.atleast_1d(self.compute_gradient(state, target, controls, self.dt, 1/self.dt, 1/self.dt**2).squeeze())

        # Servomotor angular speed cost (not in the symbolic gradient)
        grad[n:] += 2*self.R_beta_dot*(beta_new - self.beta)/self.dt**2
        self.gradient_display = grad.copy()

        # Chain rule through the output scaling: u = coefficient*output, beta = mid + half*output
        grad_out = np.concatenate((self.input_coefficient*grad[:n], self.beta_half*grad[n:]))
        grad_tensor = torch.tensor(grad_out, dtype=torch.float32)

        # Training step
        if self.training:
            self.optimizer.zero_grad()
            out_tensor.backward(gradient=grad_tensor)
            self.optimizer.step()

        self.beta = beta_new

        # Monitoring
        self.error_display = error.copy()
        self.input_display = network_input.copy()
        self.trainer_set = True

        return self.u.ravel(), self.beta.copy()

    def reset(self, reset_optimizer=False):
        """Call after a discontinuity (e.g. robot teleported)."""
        self._history_empty = True
        if reset_optimizer:
            self.optimizer = torch.optim.Adam(self.network.parameters(),
                                              lr=self.learning_rate)