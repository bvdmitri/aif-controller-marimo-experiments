"""Active-Inference signal controller.

The controller is **one big AIF agent** that allocates green time between the two
signalised movements (link 2 for A--B, link 6 for C--D), the macro analogue of
the thousands of tiny traveller agents, under the same inference scheme. Its
latent is the **entire within-day queue trajectory** ``(L_2(t), L_6(t))_t``, which
it estimates from the per-interval queue observations with a **rolling-window
Gaussian smoother over the last few days** (full covariance, capturing temporal
correlations; see :mod:`control.controller_smoother`). It still **acts** at each
control interval: it predicts the queues one interval ahead under each candidate
split (seeded by its learned belief) and scores the splits with the
Expected-Free-Energy functional ``G = risk - epistemic``. The smoother posterior
is also what it broadcasts to travellers (:meth:`AIFController.forecast`).

Its preference is a preferred-observation distribution ``N(0, Sigma_pref)`` over
the queues ("prefer empty queues"), mirroring the traveller's preferred-
observation Gaussian. The low-and-balanced goal lives inside ``Sigma_pref``
(extra precision along the capacity-normalised imbalance direction), so there is
no hand-crafted cost: the controller minimises the same EFE as the travellers
and differs only in its preferred observation.

The epistemic (information-gain) term is **live**: the controller's detectors
sample a movement more accurately the more green it receives, so the predicted
observation precision, and hence the expected information gain about the queue
state, depends on the split. The epistemic term therefore pulls green toward
the movement the controller is currently least certain about, traded off against
the pragmatic (risk) term that pulls toward low, balanced queues. This makes the
"propagate a full belief over queues" property substantive: both the predicted
mean *and* the predicted (action-dependent) covariance enter split selection.
See paper Section 4.2 / Appendix.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..network import link_inflows
from ..parameters import AIFControllerSpec, SignalParams
from . import controller_smoother as cs
from .interface import BaseController, QueueForecast, project_to_constraint


def _mvn_kl(
    mu0: np.ndarray, S0: np.ndarray, mu1: np.ndarray, S1: np.ndarray,
) -> float:
    """``KL[ N(mu0, S0) || N(mu1, S1) ]`` for small dense covariances."""
    k = mu0.shape[0]
    S1_inv = np.linalg.inv(S1)
    diff = mu1 - mu0
    tr = float(np.trace(S1_inv @ S0))
    quad = float(diff @ S1_inv @ diff)
    _, logdet0 = np.linalg.slogdet(S0)
    _, logdet1 = np.linalg.slogdet(S1)
    return 0.5 * (tr + quad - k + float(logdet1 - logdet0))


def _mvn_kl_diag(
    mu0: np.ndarray, var0: np.ndarray, mu1: np.ndarray, S1: np.ndarray,
) -> np.ndarray:
    """:func:`_mvn_kl` with a diagonal ``S0 = diag(var0)``, for a batch:
    ``mu0`` and ``var0`` are ``(..., k)``; returns one KL per batch row."""
    k = mu0.shape[-1]
    S1_inv = np.linalg.inv(S1)
    diff = mu1 - mu0
    tr = var0 @ np.diag(S1_inv)
    quad = np.einsum("...i,ij,...j->...", diff, S1_inv, diff)
    logdet0 = np.log(var0).sum(axis=-1)
    _, logdet1 = np.linalg.slogdet(S1)
    return 0.5 * (tr + quad - k + (logdet1 - logdet0))


class AIFController(BaseController):
    name = "aif"

    def __init__(
        self,
        spec: AIFControllerSpec,
        signal: SignalParams,
        signalised_links: tuple[int, int],
    ):
        self.spec = spec
        self.signal = signal
        self.sig_ab, self.sig_cd = signalised_links
        self.phi2_prev = signal.phi_sat / 2.0
        self._phi_ref = signal.phi_sat / 2.0
        # Recursive queue belief q(L_2, L_6) = N(mu, diag(var)); reset per day.
        self._mu: np.ndarray | None = None
        self._var: np.ndarray | None = None
        # Per-day prediction context, filled by prepare_day.
        self._inflow2: np.ndarray | None = None
        self._inflow6: np.ndarray | None = None
        self._cbar2 = 0.0
        self._cbar6 = 0.0
        self._dt_h = 0.0
        self._K = 0
        self._N2 = 0
        self._N6 = 0
        self._Sigma_pref: np.ndarray | None = None
        self._last_risk = float("nan")
        self._last_info = float("nan")
        self._last_efe = float("nan")

        # Trajectory-state rolling-window smoother (the controller's belief).
        # Grid (M nodes) and node<-minute map are set in _setup_context.
        self._minute_res = (spec.controller_state_resolution != "epoch")
        # Control-epoch stride in *steps* (not minutes); the real value depends on
        # ``dt_min`` and is set in _setup_context. This placeholder assumes the
        # default dt_min == 1 and is overwritten before any grid is built.
        self._ci = max(1, int(spec.control_interval_min))
        self._H_steps = max(1, int(spec.horizon_min))
        self._M = 0
        # Stationary (continuous filtering): the window spans the WHOLE run so no
        # day is dropped and the posterior tightens toward convergence. The final
        # size needs the run length, so it is set in _setup_context (which has
        # ``sim``); until then fall back to the configured window.
        self._stationary = bool(getattr(spec, "stationary", False))
        self._W = max(1, int(spec.controller_window_size))
        # Window buffers per movement (0 = L_2/sig_ab, 1 = L_6/sig_cd), filled by
        # observe(); the smoother posterior carried across days.
        self._traj_buf: np.ndarray | None = None     # (W, 2, M) realised queue
        self._objvar_buf: np.ndarray | None = None    # (W, 2, M) obs variance R
        self._objweight_buf: np.ndarray | None = None  # (W, 2, M) split weight phi/ref
        self._mask_buf: np.ndarray | None = None       # (W,) slot active
        self._day_count = 0
        self._post_mu: np.ndarray | None = None        # (2, M) posterior mean
        self._post_var: np.ndarray | None = None       # (2, M) posterior marginal var
        self._last_phi2: np.ndarray | None = None       # last realised split schedule (K,)

        # Optional learned observation noise (variational Gamma on precision).
        # Per movement (0 = L_2, 1 = L_6): the learned E[sigma_obs^2] that
        # _obs_var uses, plus the posterior Gamma(a, b) over the precision for
        # diagnostics. Seeded at the fixed default; updated each day in observe().
        self._learn_obs_noise = bool(spec.learn_obs_noise)
        self._sigma_obs2 = np.full(2, float(spec.sigma_obs) ** 2)
        self._obs_a = np.full(2, float("nan"))
        self._obs_b = np.full(2, float("nan"))

    # preference -------------------------------------------------------
    def _build_sigma_pref(self) -> None:
        """``Sigma_pref^{-1} = sigma_pref^{-2} I + omega n n^T`` with ``n`` the
        **unit** capacity-normalised imbalance direction ``prop. (1/Cbar2, -1/Cbar6)``.

        Convention note: ``n`` is unit-normalised so that ``omega`` lives in the
        same ``veh^-2`` units as the isotropic precision ``sigma_pref^-2`` and is
        directly comparable to it. With the defaults this makes the balance
        (imbalance-direction) precision the dominant term, i.e. *balance is
        designed to matter*. This matches the paper (Appendix, preference
        precision; ``omega = 0.02`` in the hyperparameter table).
        """
        s = self.spec
        n = np.array([1.0 / self._cbar2, -1.0 / self._cbar6])
        n = n / np.linalg.norm(n)
        prec = (1.0 / s.sigma_pref ** 2) * np.eye(2) + s.omega * np.outer(n, n)
        self._Sigma_pref = np.linalg.inv(prec)

    # per-day setup ----------------------------------------------------
    def _setup_context(self, context: Mapping) -> None:
        """Fill the per-day prediction context (inflows, capacities, delays,
        preference) from ``context``. Shared by :meth:`prepare_day` (today's
        realised inflows) and :meth:`forecast` (expected inflows for a future
        day). Pure context only: does NOT touch the running belief
        ``_mu``/``_var``/``phi2_prev`` or the ``_last_*`` snapshot fields."""
        net = context["net"]
        sim = context["sim"]
        Q_link = link_inflows(context["inflow_by_route"], net)
        self._inflow2 = np.asarray(Q_link[self.sig_ab], dtype=float)
        self._inflow6 = np.asarray(Q_link[self.sig_cd], dtype=float)
        self._cbar2 = net.cbar(self.sig_ab)
        self._cbar6 = net.cbar(self.sig_cd)
        self._dt_h = sim.dt_h
        self._K = sim.K
        # The control cadence and prediction horizon are specified in *minutes*
        # but index the within-day step grid, so convert them to step counts via
        # ``dt_min`` (here, where ``sim`` is available; ``__init__`` has no
        # ``dt_min``). At ``dt_min == 1`` this is the identity.
        self._ci = sim.n_steps(self.spec.control_interval_min)
        self._H_steps = sim.n_steps(self.spec.horizon_min)
        # Stationary: size the window to the whole run so it accumulates every
        # observed day (continuous filtering) rather than a rolling W-day window.
        if self._stationary:
            self._W = max(1, int(sim.burn_in + sim.days))
        nd = net.n_delay(sim.dt_min)
        self._N2 = nd[self.sig_ab]
        self._N6 = nd[self.sig_cd]
        self._build_sigma_pref()
        self._setup_grid()

    def _setup_grid(self) -> None:
        """Set the trajectory grid (``M`` nodes) and allocate the W-day window
        buffers once ``K`` is known. ``M = K`` at minute resolution, or one node
        per control interval at epoch resolution."""
        K = self._K
        M = K if self._minute_res else (K + self._ci - 1) // self._ci
        if M == self._M and self._traj_buf is not None:
            return
        self._M = M
        self._traj_buf = np.zeros((self._W, 2, M), dtype=float)
        self._objvar_buf = np.ones((self._W, 2, M), dtype=float)
        self._objweight_buf = np.ones((self._W, 2, M), dtype=float)
        self._mask_buf = np.zeros(self._W, dtype=float)
        self._day_count = 0
        self._post_mu = None
        self._post_var = None

    def _node_of_minute(self, k: int) -> int:
        """Map within-day minute ``k`` to its trajectory node."""
        if self._minute_res:
            return min(k, self._M - 1)
        return min(k // self._ci, self._M - 1)

    def _node_minutes(self) -> np.ndarray:
        """The within-day minute index at each node (for downsampling per-minute
        arrays to the node grid)."""
        if self._minute_res:
            return np.arange(self._M)
        return np.minimum(np.arange(self._M) * self._ci, self._K - 1)

    def _q_proc(self) -> float:
        """Per-node random-walk process variance: per-minute process variance
        scaled by the minutes per node, plus the optional across-day inflation.

        In stationary mode the across-day drift (``sigma_proc_day``, the
        forgetting term) is forced to zero, so only the within-day random walk
        couples adjacent nodes and the posterior accumulates across all days."""
        minutes_per_node = 1 if self._minute_res else self._ci
        q = self.spec.sigma_proc ** 2 * minutes_per_node
        if not self._stationary:
            q += self.spec.sigma_proc_day ** 2
        return q

    def prepare_day(self, context: Mapping) -> None:
        self._setup_context(context)
        # Fresh belief each day (the day starts from empty queues).
        self._mu = None
        self._var = None
        self.phi2_prev = self.signal.phi_sat / 2.0

    # generative-model pieces -----------------------------------------
    def _obs_var(self, phi2: float, phi6: float) -> np.ndarray:
        """Action-dependent observation variance per movement.

        A movement receiving more green is discharged and counted more
        accurately, so its queue observation is more precise:
        ``R_m(phi_m) = sigma_obs^2 * phi_ref / phi_m`` (decreasing in ``phi_m``).
        This is what makes the EFE epistemic term discriminate between splits.

        When ``learn_obs_noise`` is on, the per-movement scale ``sigma_obs^2`` is
        the value *learned* by the smoother (``self._sigma_obs2``) rather than the
        fixed ``spec.sigma_obs``; the split-dependent structure is unchanged.
        """
        ref = self._phi_ref
        sob2 = self._sigma_obs2 if self._learn_obs_noise else (
            np.full(2, self.spec.sigma_obs ** 2)
        )
        # Works for one split (returns (2,)) and for a grid of splits
        # (phi2, phi6 arrays of shape (G,); returns (G, 2)).
        return sob2 * np.stack([ref / np.asarray(phi2), ref / np.asarray(phi6)], axis=-1)

    def _rollout_mean(
        self, L0: np.ndarray, phi2, phi6, k: int, n_steps: int,
    ) -> np.ndarray:
        """Roll the store-and-forward queue mean forward ``n_steps`` under a
        constant split, returning the predicted-queue mean: ``(2,)`` for one
        split, ``(G, 2)`` for a grid of splits (``phi2``, ``phi6`` of shape
        ``(G,)``)."""
        cap = np.stack([np.asarray(phi2, dtype=float) * self._cbar2,
                        np.asarray(phi6, dtype=float) * self._cbar6], axis=-1)
        L = np.broadcast_to(np.asarray(L0, dtype=float), cap.shape).copy()
        for j in range(n_steps):
            t = k + j
            if t >= self._K - 1:
                break
            a2 = self._inflow2[t - self._N2] if t - self._N2 >= 0 else 0.0
            a6 = self._inflow6[t - self._N6] if t - self._N6 >= 0 else 0.0
            L = np.maximum(0.0, L + self._dt_h * (np.array([a2, a6]) - cap))
        return L

    def _score_best_split(
        self, mu_b: np.ndarray, var_state: np.ndarray, k: int, phi2_prev: float,
    ) -> tuple[float, tuple[float, float, float]]:
        """Grid-search the green split minimising the EFE-plus-smoothness score.

        For each candidate split: roll the queue mean forward (``_rollout_mean``),
        score the pragmatic risk (Gaussian KL to the preference) against the
        action-dependent observation precision, subtract the expected information
        gain, and add the smoothness policy prior ``kappa*(phi2-phi2_prev)^2``.
        Returns ``(best_phi2, (risk, info, efe))``. Used by both :meth:`decide`
        (with the carried ``phi2_prev``) and :meth:`forecast` (with the planned
        previous split)."""
        s = self.spec
        sat = self.signal.phi_sat
        H = self._H_steps
        lo = self.signal.phi_min
        hi = sat - self.signal.phi_min
        grid = np.linspace(lo, hi, int(s.phi_grid_size))
        mu_pref = np.zeros(2)

        # All candidate splits at once (one row per candidate).
        phi6 = sat - grid
        mu_o = self._rollout_mean(mu_b, grid, phi6, k, H)        # (G, 2)
        if s.point_estimate:
            # Ablation: same preference and policy prior, but no predicted
            # covariance, no log-determinant and no information gain.
            P_pref = np.linalg.inv(self._Sigma_pref)
            risk = 0.5 * np.einsum("gi,ij,gj->g", mu_o, P_pref, mu_o)
            info = np.zeros_like(risk)
        else:
            R_fut = self._obs_var(grid, phi6)                    # (G, 2)
            risk = _mvn_kl_diag(mu_o, var_state + R_fut, mu_pref, self._Sigma_pref)
            # Expected information gain about the queue state from the next
            # (split-dependent) observation: 0.5 sum_m log(1 + var_state/R_m).
            info = 0.5 * np.sum(np.log1p(var_state / R_fut), axis=-1)
        efe = risk - s.info_gain_weight * info
        smooth = s.kappa * (grid - phi2_prev) ** 2
        score = -smooth - s.gamma * efe  # log q(phi) up to a constant

        # The first candidate with the highest score wins; NaN never does.
        ok = score > -np.inf
        if not ok.any():
            return phi2_prev, (float("nan"), float("nan"), float("nan"))
        i = int(np.argmax(np.where(ok, score, -np.inf)))
        return float(grid[i]), (float(risk[i]), float(info[i]), float(efe[i]))

    # action selection (minimise the EFE: risk - epistemic) ------------
    def decide(self, queue_obs: Mapping[int, float], k: int) -> tuple[float, float]:
        if self._Sigma_pref is None:  # prepare_day not called (bare unit test)
            return project_to_constraint(
                self.phi2_prev, self.signal.phi_sat, self.signal.phi_min,
            )
        s = self.spec
        sat = self.signal.phi_sat
        obs = np.array([
            float(queue_obs.get(self.sig_ab, 0.0)),
            float(queue_obs.get(self.sig_cd, 0.0)),
        ])

        # Perception: Bayesian correction of the prior by the new observation.
        #    The observation precision reflects the split actually applied over
        #    the elapsed interval (more green -> sharper). The PRIOR is the
        #    controller's one belief: when the rolling-window smoother has a
        #    posterior, the prior over (L_2, L_6) at this interval is its learned
        #    typical-trajectory marginal at the corresponding node (posterior-as-
        #    prior); otherwise fall back to the within-day carried belief.
        R_app = self._obs_var(self.phi2_prev, sat - self.phi2_prev)
        if self._post_mu is not None:
            node = self._node_of_minute(k)
            m_prior = self._post_mu[:, node]
            v_prior = self._post_var[:, node]
            var_b = 1.0 / (1.0 / v_prior + 1.0 / R_app)
            mu_b = var_b * (m_prior / v_prior + obs / R_app)
        elif self._mu is None:  # cold start, first epoch: posterior = observation
            mu_b = obs.copy()
            var_b = R_app.copy()
        else:
            var_b = 1.0 / (1.0 / self._var + 1.0 / R_app)
            mu_b = var_b * (self._mu / self._var + obs / R_app)

        # Prior over the future queue state (state covariance grows with the
        # rollout; this part is split-independent, as in any linear-Gaussian
        # model; the action enters through the *observation* precision below).
        H = self._H_steps
        var_state = var_b + H * (s.sigma_proc ** 2)

        best_phi2, best = self._score_best_split(mu_b, var_state, k, self.phi2_prev)

        # Carry the belief forward one control interval under the chosen split.
        n_int = self._ci
        self._mu = self._rollout_mean(mu_b, best_phi2, sat - best_phi2, k, n_int)
        self._var = var_b + n_int * (s.sigma_proc ** 2)
        self.phi2_prev = best_phi2
        self._last_risk, self._last_info, self._last_efe = best
        return project_to_constraint(best_phi2, sat, self.signal.phi_min)

    # learning: fold the realised day into the rolling-window smoother -----
    def observe(self, day_state: Mapping) -> None:
        """End-of-day learning: append the realised within-day queue trajectory
        to the W-day window and refit the trajectory belief (the controller
        analogue of the travellers' end-of-day smoother). ``day_state`` carries
        the per-link ``queues`` (each length ``K``) and the realised splits
        ``phi2``/``phi6``. The split-dependent observation precision uses the
        realised split. After this the carried posterior ``_post_mu``/``_post_var``
        is the controller's belief over the typical within-day queue trajectory."""
        if self._traj_buf is None:
            return  # prepare_day not called (bare unit test)
        queues = day_state["queues"]
        phi2 = np.asarray(day_state["phi2"], dtype=float)
        phi6 = np.asarray(day_state["phi6"], dtype=float)
        self._last_phi2 = phi2.copy()

        nodes = self._node_minutes()
        ref = self._phi_ref
        sob2 = self.spec.sigma_obs ** 2
        L2 = np.asarray(queues[self.sig_ab], dtype=float)[nodes]
        L6 = np.asarray(queues[self.sig_cd], dtype=float)[nodes]
        # Split weight per node from the realised split (more green -> sharper):
        # the KNOWN structure ``w = phi/phi_ref``. The fixed-noise observation
        # variance is ``sigma_obs^2 / w`` (== sigma_obs^2 * ref/phi, as before);
        # the VB path keeps ``w`` and learns only the scale. Clip phi to bound it.
        phi2_lo = np.clip(phi2[nodes], self.signal.phi_min, self.signal.phi_sat)
        phi6_lo = np.clip(phi6[nodes], self.signal.phi_min, self.signal.phi_sat)
        w2 = phi2_lo / ref
        w6 = phi6_lo / ref

        # Shift the W-day window left and write today into slot W-1.
        for buf in (self._traj_buf, self._objvar_buf, self._objweight_buf):
            buf[:-1] = buf[1:]
        self._mask_buf[:-1] = self._mask_buf[1:]
        self._traj_buf[-1, 0, :] = L2
        self._traj_buf[-1, 1, :] = L6
        self._objvar_buf[-1, 0, :] = sob2 / w2
        self._objvar_buf[-1, 1, :] = sob2 / w6
        self._objweight_buf[-1, 0, :] = w2
        self._objweight_buf[-1, 1, :] = w6
        self._mask_buf[-1] = 1.0
        self._day_count += 1

        # Refit each movement's trajectory belief over the window. A zero-anchored
        # random-walk prior (mean 0) supplies the temporal smoothing + full
        # covariance; the windowed observations supply the profile.
        q = self._q_proc()
        sigma0 = self.spec.sigma0
        prior_mean = np.zeros(self._M)
        post_mu = np.empty((2, self._M))
        post_var = np.empty((2, self._M))
        for mv in (0, 1):
            if self._learn_obs_noise:
                # Joint VB: learn the per-movement observation-noise scale
                # (Gamma posterior over the precision) together with the
                # trajectory. The split weight is the fixed known structure.
                a0 = float(self.spec.obs_noise_prior_shape)
                b0 = a0 * sob2  # prior mean precision = 1/sigma_obs^2
                mu_p, var_p, a_p, b_p = cs.window_smoother_vb(
                    prior_mean, q, sigma0,
                    self._traj_buf[:, mv, :], self._objweight_buf[:, mv, :],
                    self._mask_buf, a0=a0, b0=b0,
                    n_iters=int(self.spec.obs_noise_vb_iters),
                )
                self._obs_a[mv] = a_p
                self._obs_b[mv] = b_p
                # E[sigma_obs^2] = b/(a-1) (posterior mean variance); fall back to
                # 1/E[tau] = b/a if a <= 1 (improper-prior guard).
                self._sigma_obs2[mv] = b_p / (a_p - 1.0) if a_p > 1.0 else b_p / a_p
            else:
                mu_p, var_p = cs.window_smoother(
                    prior_mean, q, sigma0,
                    self._traj_buf[:, mv, :], self._objvar_buf[:, mv, :],
                    self._mask_buf,
                )
            post_mu[mv] = mu_p
            post_var[mv] = var_p
        self._post_mu = post_mu
        self._post_var = post_var

    # forecast (belief broadcast for decision-time fusion) -------------
    def forecast(self, context: Mapping) -> QueueForecast:
        """Broadcast the controller's belief over the upcoming day for
        decision-time fusion (the parked belief-sharing channel, optional in
        the Experiment 3 dropdown).

        This is the **rolling-window smoother posterior** over the within-day
        queue trajectory (built in :meth:`observe` by injecting the realised
        per-interval observations and running inference), a genuine inference
        object, not a prior-predictive rollout. Returns a :class:`QueueForecast`
        with the per-minute posterior mean/variance of the A--B queue ``L_2``
        (expanded from the node grid), the controller's planned split (the most
        recent realised schedule, persistence), and ``var_phi``. Before any day
        has been observed it falls back to a flat (empty-queue) prior."""
        self._setup_context(context)
        s = self.spec
        sat = self.signal.phi_sat
        K = self._K
        if self._post_mu is None:  # cold start: no observed day yet
            mu_L = np.zeros(K)
            var_L = np.full(K, s.sigma0 ** 2)
            phi_plan = np.full(K, sat / 2.0)
        else:
            mu_L = cs.expand_to_minutes(self._post_mu[0], self._ci, K)
            var_L = cs.expand_to_minutes(self._post_var[0], self._ci, K)
            phi_plan = (
                self._last_phi2 if self._last_phi2 is not None
                else np.full(K, sat / 2.0)
            )
        return QueueForecast(
            mu_L=mu_L, var_L=var_L, phi2=np.asarray(phi_plan, dtype=float),
            var_phi=float(s.sigma_phi_plan ** 2),
        )

    def belief_trajectory(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The smoother posterior over the within-day queue trajectory, expanded
        to the per-minute grid for plotting against the realised queues.

        Returns ``(mu, sd)`` each shape ``(2, K)`` (row 0 = the A--B queue
        ``L_2``, row 1 = the C--D queue ``L_6``) where ``mu`` is the posterior
        mean trajectory and ``sd`` its per-minute marginal standard deviation
        (it shrinks as the rolling window fills). This is the same posterior the
        controller broadcasts (:meth:`forecast`) and uses as its prior in
        :meth:`decide`. Returns ``None`` before any day has been observed (cold
        start) or if ``prepare_day`` was never called."""
        if self._post_mu is None or self._K <= 0:
            return None
        mu = np.stack([
            cs.expand_to_minutes(self._post_mu[mv], self._ci, self._K)
            for mv in (0, 1)
        ])
        sd = np.stack([
            np.sqrt(cs.expand_to_minutes(self._post_var[mv], self._ci, self._K))
            for mv in (0, 1)
        ])
        return mu, sd

    def planned_split(self) -> np.ndarray | None:
        """The green-split schedule the controller would apply from its **belief
        about the typical day alone**, i.e. scoring the EFE at each node using
        the smoother posterior, *without* the within-day Bayesian correction from
        today's realised queues that :meth:`decide` folds in.

        This is the controller's *planned / believed* ``phi_2(t)``, the macro
        analogue of a traveller's predicted travel time; the realised ``phi_2``
        (from :meth:`decide`, reacting to the actual within-day queues) is what to
        compare it against. Returns a per-minute profile of length ``K``, or
        ``None`` before any day has been observed / if ``prepare_day`` was never
        called."""
        if self._post_mu is None or self._Sigma_pref is None or self._K <= 0:
            return None
        s = self.spec
        sat = self.signal.phi_sat
        H = self._H_steps
        node_minutes = self._node_minutes()
        plan = np.empty(self._M)
        prev = sat / 2.0
        for j in range(self._M):
            k = int(node_minutes[j])
            mu_b = self._post_mu[:, j]
            var_state = self._post_var[:, j] + H * (s.sigma_proc ** 2)
            best_phi2, _ = self._score_best_split(mu_b, var_state, k, prev)
            plan[j] = best_phi2
            prev = best_phi2
        return cs.expand_to_minutes(plan, self._ci, self._K)

    def cost_belief(self) -> tuple[float, float] | None:
        """The controller's belief over the daily **queue-delay** (veh-min), its
        belief-side proxy for the system cost.

        Derived by mapping the queue-trajectory posterior through the delay
        integral: ``sum_t (L_2(t) + L_6(t)) * dt_min``. Returns
        ``(mean, sd)``; the SD treats per-minute marginals as independent (an
        upper-bound-free approximation, since only marginal variances are
        exposed). ``None`` before any day has been observed. NB this is a
        queue-delay proxy, not the full multi-route travel-time system cost."""
        if self._post_mu is None or self._K <= 0:
            return None
        dt_min = self._dt_h * 60.0
        mu_min = np.stack([
            cs.expand_to_minutes(self._post_mu[mv], self._ci, self._K)
            for mv in (0, 1)
        ])
        var_min = np.stack([
            cs.expand_to_minutes(self._post_var[mv], self._ci, self._K)
            for mv in (0, 1)
        ])
        mu_cost = float(dt_min * mu_min.sum())
        sd_cost = float(dt_min * np.sqrt(var_min.sum()))
        return mu_cost, sd_cost

    def snapshot(self) -> dict:
        total_var = (
            float(np.mean(self._post_var)) if self._post_var is not None
            else float("nan")
        )
        cost_bel = self.cost_belief()
        sc_mu, sc_sd = cost_bel if cost_bel is not None else (float("nan"), float("nan"))
        # Learned observation-noise SD per movement (NaN until learning has run);
        # sigma_obs_last is the fixed default when learning is off.
        sigma_obs2 = self._sigma_obs2 if self._learn_obs_noise else np.full(
            2, self.spec.sigma_obs ** 2)
        return {"name": self.name, "phi2_last": self.phi2_prev,
                "risk_last": self._last_risk, "info_last": self._last_info,
                "efe_last": self._last_efe,
                "belief_var_mean": total_var, "days_observed": self._day_count,
                "sigma_obs_l2": float(np.sqrt(sigma_obs2[0])),
                "sigma_obs_l6": float(np.sqrt(sigma_obs2[1])),
                # Controller belief over daily queue-delay (proxy for system
                # cost): mean and SD. NaN for controllers with no queue belief.
                "SC_belief_mu": sc_mu, "SC_belief_sd": sc_sd}
