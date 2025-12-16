# mpc/mpc.py

import numpy as np
from pydrake.systems.controllers import LinearQuadraticRegulator

class CartesianCatchMPC:
    """
    Fast 3D Cartesian MPC using Drake LQR for ball catching:

        x_k = [p_k, v_k] ∈ R^6
        u_k = a_k ∈ R^3

        p_{k+1} = p_k + dt * v_k + 0.5 * dt^2 * a_k
        v_{k+1} = v_k + dt * a_k

    Cost (tuned for fast response):
        - position error: high weight for quick convergence
        - velocity damping: moderate to stop at target
        - control effort: low to allow aggressive acceleration

    Constraints:
        - |a_k|_∞ ≤ a_max

    solve(...) returns:
        a_cmd : first-step acceleration (3,)
        traj  : None (not used)
    """

    def __init__(
        self,
        dt_sim: float,
        N_max: int = 40,
        a_max: float = 5.0,           # Increased from 3.0 for faster response
        w_terminal: float = 200.0,
        w_control: float = 0.1,        # Decreased from 1.0 to allow more aggressive control
        dt_nominal: float = 0.02,      # Decreased from 0.05 for faster updates
        min_T: float = 0.25,
        max_T: float = 1.0,
        w_pos_base: float = 50.0,      # Increased from 1.0 for faster position tracking
        w_vel_base: float = 5.0,       # Increased from 0.1 for better velocity damping at target
    ):
        self.dt_sim = dt_sim        # Control loop dt
        self.N_max = N_max
        self.a_max = float(a_max)

        self.w_terminal = float(w_terminal)
        self.w_control = float(w_control)

        self.dt_nominal = float(dt_nominal)
        self.min_T = float(min_T)
        self.max_T = float(max_T)

        self.w_pos_base = float(w_pos_base)
        self.w_vel_base = float(w_vel_base)

    # === Internal helper: linear system matrices ===
    @staticmethod
    def _AB(dt: float):
        I3 = np.eye(3)
        Z3 = np.zeros((3, 3))
        A = np.block([
            [I3, dt * I3],
            [Z3, I3],
        ])
        B = np.vstack([
            0.5 * (dt ** 2) * I3,
            dt * I3,
        ])
        return A, B

    # === Main MPC solve ===
    def solve(
        self,
        p_hit: np.ndarray,
        p_eef: np.ndarray,
        v_eef: np.ndarray,
        p_ref: np.ndarray | None = None,
    ):
        """
        State-feedback LQR computed via Drake's LinearQuadraticRegulator.
        
        We ignore t_hit and regulate only the desired position p_hit, removing
        explicit time dependence so the control reacts purely to distance/velocity.

        Args:
            p_hit : desired ball hit position (3,)
            p_eef : current EEF position (3,)
            v_eef : current EEF velocity (3,)
            p_ref : optional (unused)

        Returns:
            a_cmd : acceleration command (3,)
            traj  : None
        """
        p_hit = np.asarray(p_hit, dtype=float).reshape(3,)
        p_eef = np.asarray(p_eef, dtype=float).reshape(3,)
        v_eef = np.asarray(v_eef, dtype=float).reshape(3,)

        if not (np.all(np.isfinite(p_hit)) and
                np.all(np.isfinite(p_eef)) and
                np.all(np.isfinite(v_eef))):
            print("[MPC-LQR] Non-finite input; returning zero accel.")
            return np.zeros(3, dtype=float), None

        # --- 1) Distance-based adaptive weighting ---
        # Increase precision as the goal gets closer
        dist_to_target = np.linalg.norm(p_hit - p_eef)
        
        # Distance-based scale factor (clamped between 5 cm and 1 m)
        dist_scale = np.clip(1.0 / (dist_to_target + 0.01), 0.5, 10.0)

        # --- 2) Discrete system matrices A, B ---
        dt = self.dt_nominal
        A, B = self._AB(dt)

        # --- 3) State/reference definition ---
        # x = [p, v],  x_ref = [p_hit, 0]
        x = np.concatenate([p_eef, v_eef])
        x_ref = np.concatenate([p_hit, np.zeros(3)])
        x_err = x - x_ref

        # --- 4) Distance-adaptive Q, R ---
        # Increase position/velocity weights near the target
        w_pos = self.w_pos_base * (dist_scale ** 2)
        w_vel = self.w_vel_base * dist_scale

        Q = np.diag(
            np.concatenate([
                w_pos * np.ones(3),   # p
                w_vel * np.ones(3),   # v
            ])
        )

        R = self.w_control * np.eye(3)

        # --- 5) Drake LQR solve ---
        K, S = LinearQuadraticRegulator(A, B, Q, R)

        # --- 6) Apply control law: u = -K x_err ---
        a_cmd = -K @ x_err

        # --- 7) Saturation & sanity checks ---
        a_cmd = np.asarray(a_cmd, dtype=float).reshape(3,)
        if not np.all(np.isfinite(a_cmd)):
            print("[MPC-LQR] a_cmd non-finite; zeroing.")
            a_cmd[:] = 0.0

        a_norm_inf = np.max(np.abs(a_cmd))
        if a_norm_inf > self.a_max:
            a_cmd *= (self.a_max / (a_norm_inf + 1e-8))

        return a_cmd, None
