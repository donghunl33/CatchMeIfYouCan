# mpc/cartesian_mpc.py
"""
Time-to-go Cartesian MPC for ball catching.

Model (per Cartesian axis, decoupled double integrator, step dt):
    p_{k+1} = p_k + dt * v_k + 0.5 * dt^2 * a_k
    v_{k+1} = v_k + dt * a_k
    state x = [p, v], input u = a

Finite-horizon optimal control problem solved every control tick (receding horizon):

    min_a   sum_k  wp_k * ||p_k - p_goal||^2        (reach the goal, then hold it)
          + sum_k  wv_k * ||v_k||^2                  (arrive with low speed)
          + w_control * sum_k ||a_k||^2              (effort)
          + w_jerk    * sum_k ||a_k - a_{k-1}||^2    (smoothness, a_{-1} = last command)

    s.t.    |a_k| <= a_max,  |v_k| <= v_max,  p_min <= p_k <= p_max      (per axis)

The time-to-go T (ball arrival time minus now) shapes the weights:
    k_hit = round(T / dt)  (clamped to the horizon)
    wp_k = w_stage     for k <  k_hit   -> move toward the goal early
    wp_k = w_terminal  for k >= k_hit   -> be on the goal when the ball arrives
    wv_k = w_vel_terminal for k >= k_hit

The problem is a small QP (N variables per axis). It is condensed (states
eliminated) and solved with OSQP, warm-started from the previous tick.
If OSQP is not installed, the unconstrained solution is used and clipped.
"""

import numpy as np

try:
    import osqp
    import scipy.sparse as sp
    _HAS_OSQP = True
except Exception:  # pragma: no cover
    _HAS_OSQP = False


class CartesianCatchMPC:
    def __init__(
        self,
        dt: float = 0.02,
        N: int = 30,
        a_max: float = 8.0,
        v_max: float = 1.2,
        w_stage: float = 20.0,
        w_terminal: float = 2000.0,
        w_vel_terminal: float = 20.0,
        w_control: float = 0.02,
        w_jerk: float = 0.002,
        p_min=None,
        p_max=None,
        n_axes: int = 3,
    ):
        self.dt = float(dt)
        self.N = int(N)
        self.a_max = float(a_max)
        self.v_max = float(v_max)
        self.w_stage = float(w_stage)
        self.w_terminal = float(w_terminal)
        self.w_vel_terminal = float(w_vel_terminal)
        self.w_control = float(w_control)
        self.w_jerk = float(w_jerk)
        self.n_axes = int(n_axes)
        self.p_min = None if p_min is None else np.asarray(p_min, float).reshape(self.n_axes)
        self.p_max = None if p_max is None else np.asarray(p_max, float).reshape(self.n_axes)

        N, dt = self.N, self.dt
        # Condensed prediction matrices: p = cp + Sp a,  v = cv + Sv a  (k = 1..N)
        k = np.arange(1, N + 1)[:, None]
        j = np.arange(N)[None, :]
        self.Sp = np.where(j < k, dt * dt * (k - j - 0.5), 0.0)
        self.Sv = np.where(j < k, dt, 0.0)
        # First-difference matrix for the jerk term: (D a)_k = a_k - a_{k-1}
        self.D = np.eye(N) - np.eye(N, k=-1)

        # Constraint matrix (same for every axis and every tick): [I; Sv; Sp]
        self.A_con = np.vstack([np.eye(N), self.Sv, self.Sp])
        self._solvers = [None] * self.n_axes
        self._last_k_hit = None
        self._P_cache = None

    # ------------------------------------------------------------------
    def _weights(self, k_hit: int):
        N = self.N
        wp = np.full(N, self.w_stage)
        wv = np.zeros(N)
        idx = max(1, min(int(k_hit), N)) - 1  # 0-based index of step k_hit
        wp[idx:] = self.w_terminal
        wv[idx:] = self.w_vel_terminal
        return wp, wv

    def _hessian(self, wp, wv):
        H = (self.Sp.T * wp) @ self.Sp + (self.Sv.T * wv) @ self.Sv \
            + self.w_control * np.eye(self.N) + self.w_jerk * (self.D.T @ self.D)
        return 0.5 * (H + H.T)

    # ------------------------------------------------------------------
    def plan(self, p0, v0, p_goal, T_go=None, a_prev=None):
        """
        Solve the MPC problem.

        Args:
            p0, v0   : current position / velocity (n_axes,)
            p_goal   : goal position (n_axes,)
            T_go     : time until the ball arrives [s]; None -> end of horizon
            a_prev   : last applied acceleration (n_axes,), for the jerk term

        Returns dict:
            a     : (N, n_axes) planned accelerations
            p, v  : (N+1, n_axes) predicted positions / velocities (row 0 = now)
            k_hit : step index where the catch is expected
            ok    : solver status flag
        """
        n = self.n_axes
        p0 = np.asarray(p0, float).reshape(n)
        v0 = np.asarray(v0, float).reshape(n)
        g = np.asarray(p_goal, float).reshape(n)
        a_prev = np.zeros(n) if a_prev is None else np.asarray(a_prev, float).reshape(n)

        if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(v0)) and np.all(np.isfinite(g))):
            z = np.zeros((self.N, n))
            return dict(a=z, p=np.tile(p0, (self.N + 1, 1)), v=np.zeros((self.N + 1, n)),
                        k_hit=self.N, ok=False)

        if T_go is None or not np.isfinite(T_go):
            k_hit = self.N
        else:
            k_hit = int(np.clip(round(float(T_go) / self.dt), 1, self.N))

        wp, wv = self._weights(k_hit)
        if k_hit != self._last_k_hit or self._P_cache is None:
            self._P_cache = self._hessian(wp, wv)
        H = self._P_cache
        rebuilt_P = (k_hit != self._last_k_hit)
        self._last_k_hit = k_hit

        N, dt = self.N, self.dt
        kk = np.arange(1, N + 1)
        A_sol = np.zeros((N, n))
        ok = True
        for ax in range(n):
            cp = p0[ax] + kk * dt * v0[ax]
            cv = np.full(N, v0[ax])
            d0 = np.zeros(N); d0[0] = a_prev[ax]
            f = self.Sp.T @ (wp * (cp - g[ax])) + self.Sv.T @ (wv * cv) - self.w_jerk * (self.D.T @ d0)

            # bounds: accel, velocity, position
            l = np.concatenate([np.full(N, -self.a_max), -self.v_max - cv,
                                np.full(N, -np.inf) if self.p_min is None else self.p_min[ax] - cp])
            u = np.concatenate([np.full(N, self.a_max), self.v_max - cv,
                                np.full(N, np.inf) if self.p_max is None else self.p_max[ax] - cp])

            if _HAS_OSQP:
                a_ax, ok_ax = self._solve_osqp(ax, H, f, l, u, rebuilt_P)
            else:
                a_ax, ok_ax = np.clip(np.linalg.solve(H, -f), -self.a_max, self.a_max), True
            A_sol[:, ax] = a_ax
            ok = ok and ok_ax

        P = np.vstack([p0, p0 + kk[:, None] * dt * v0 + self.Sp @ A_sol])
        V = np.vstack([v0, v0 + self.Sv @ A_sol])
        return dict(a=A_sol, p=P, v=V, k_hit=k_hit, ok=ok)

    def _upper_csc(self, M):
        # Dense upper triangle in CSC form with a FIXED sparsity pattern, so that
        # OSQP's update(Px=...) is always valid even if some entries happen to be 0.
        N = self.N
        if not hasattr(self, "_triu_idx"):
            rows = np.concatenate([np.arange(j + 1) for j in range(N)])
            cols = np.concatenate([np.full(j + 1, j) for j in range(N)])
            indptr = np.concatenate([[0], np.cumsum(np.arange(1, N + 1))])
            self._triu_idx = (rows, cols, indptr)
        rows, cols, indptr = self._triu_idx
        return sp.csc_matrix((M[rows, cols], rows, indptr), shape=(N, N))

    def _solve_osqp(self, ax, H, f, l, u, rebuilt_P):
        Pu = self._upper_csc(2.0 * H)
        q = 2.0 * f
        s = self._solvers[ax]
        if s is None:
            s = osqp.OSQP()
            opts = dict(verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000)
            try:   # osqp >= 1.0
                s.setup(Pu, q, sp.csc_matrix(self.A_con), l, u,
                        warm_starting=True, polishing=False, **opts)
            except TypeError:   # osqp 0.6.x option names
                s = osqp.OSQP()
                s.setup(Pu, q, sp.csc_matrix(self.A_con), l, u,
                        warm_start=True, polish=False, **opts)
            self._solvers[ax] = s
        else:
            if rebuilt_P:
                s.update(Px=Pu.data)
            s.update(q=q, l=l, u=u)
        r = s.solve()
        ok = r.info.status_val in (1, 2)  # solved / solved inaccurate
        if not ok or r.x is None or not np.all(np.isfinite(r.x)):
            # Fallback: unconstrained optimum, clipped
            return np.clip(np.linalg.solve(H, -f), -self.a_max, self.a_max), False
        return np.asarray(r.x), True

    # ------------------------------------------------------------------
    def solve(self, p_hit, p_eef, v_eef, p_ref=None, T_go=None, a_prev=None):
        """Backward-compatible API: returns (first acceleration, planned trajectory)."""
        out = self.plan(p_eef, v_eef, p_hit, T_go=T_go, a_prev=a_prev)
        traj = np.hstack([out["p"], out["v"]])
        return out["a"][0].copy(), traj
