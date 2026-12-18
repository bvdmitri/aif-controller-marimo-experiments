"""Closed-form rolling-window Gaussian smoother (linearised Kalman / Laplace).

The smoother carries a multivariate Gaussian posterior over the latent
vector::

    z = (F, C, L, phi)  in R^4

per (agent, route). All four latents are treated as fixed within the
W-day window: the same L value explains all W queue observations.

Extension beyond the verbatim IWAI model: ``phi`` is the traveller's belief
over the **green-split fraction** allocated to the route's signalised movement.
On a signalised route the effective capacity decomposes as ``C_eff = phi * C``
(so ``C`` is the saturation flow), giving ``TT = F + 60*L/(phi*C)``; on a
non-signalised route ``phi`` is inert and ``TT = F + 60*L/C`` as before. The
green split is observed *directly* only when the route is chosen (it is what
disentangles ``phi`` from the saturation flow ``C``), and decays/inflates
between observations exactly like the other latents. A per-route ``signalised``
mask selects where ``phi`` couples. Each day:

1. The observation buffer is shifted left by one slot and today's
   ``(route, y_TT, y_L)`` is written into slot ``W-1``. Cold-start slots
   (before day W) stay masked off.
2. A fresh prior is built using the carry-forward **means** (previous
   window's posterior means for $F$, $C$, and $L$) and the
   **cohort-default covariance** (Σ-reset), inflated by ``n_stale_days``
   per route to widen the prior on routes the agent has been neglecting.
3. The W likelihoods are folded in via **closed-form linearised Gaussian
   updates** (iterated extended Kalman / Laplace). The TT forward map
   ``h(F, C, L) = F + 60·L/C`` is the only non-linearity; we linearise
   it around the current posterior mean and apply rank-1 Kalman updates
   sequentially over the W days. A small number of relinearisation
   iterations (default 3) converges the Laplace approximation.

There is no SVI, no stochastic gradient, no PRNG plumbing: the
posterior is deterministic given the inputs. For an unobserved route
the Kalman updates apply no information and the posterior equals the
(inflated) prior exactly; no "clamp" needed.

This smoother is **first-hand only** (IWAI-verbatim): it folds in observations
of the route a traveller actually took, and nothing else. The controller's
broadcast does not enter here. It is fused transiently into the route-choice
belief at decision time (:mod:`inference.population`) and never persists into
the smoother. The reusable rank-1 update :func:`_kalman_one_obs` is shared with
that decision-time fusion.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

# Index conventions for the 4-dim latent vector (F, C, L, phi) per (agent, route).
F_IDX = 0
C_IDX = 1
L_IDX = 2
PHI_IDX = 3

# Default green-split guard bounds (overridable per call via phi_lo/phi_hi).
PHI_LO_DEFAULT = 0.1
PHI_HI_DEFAULT = 0.9


def _green(
    phi: jnp.ndarray, signalised: jnp.ndarray, phi_lo: float, phi_hi: float,
) -> jnp.ndarray:
    """Effective green multiplier per (agent, route): clamp ``phi`` to
    ``[phi_lo, phi_hi]`` on signalised routes, ``1`` elsewhere."""
    phi_safe = jnp.clip(phi, phi_lo, phi_hi)
    return jnp.where(signalised > 0.5, phi_safe, 1.0)


def predicted_tt(
    F: jnp.ndarray, C: jnp.ndarray, L: jnp.ndarray, phi: jnp.ndarray,
    signalised: jnp.ndarray,
    phi_lo: float = PHI_LO_DEFAULT, phi_hi: float = PHI_HI_DEFAULT,
) -> jnp.ndarray:
    """Deterministic forward map :math:`TT = F + 60\\,L/(\\phi\\,C)`.

    On a signalised route the effective capacity is ``phi * C`` (``C`` is the
    saturation flow); on a non-signalised route ``phi`` is ignored (``green=1``)
    and the map reduces to the IWAI form ``TT = F + 60 L / C``.

    Numerical guards:

    * Capacity floored at 100 veh/h (keeps ``1/C`` bounded for negative samples).
    * Queue length floored at 0 (physically can't be negative).
    * Green split clamped to ``[phi_lo, phi_hi]`` (keeps ``1/phi`` bounded).
    """
    C_safe = jnp.maximum(C, 100.0)
    L_safe = jnp.maximum(L, 0.0)
    green = _green(phi, signalised, phi_lo, phi_hi)
    return F + 60.0 * L_safe / (C_safe * green)


class CohortPriors(NamedTuple):
    """Per-agent cohort-default priors used to rebuild Σ every window.

    All fields are JAX arrays of shape ``(N, 2)`` (per agent, per route).
    These priors are NOT updated across days: they are the fresh
    "reset" applied at every window boundary (then inflated by
    ``n_stale_days``).
    """

    F_mu: jnp.ndarray
    F_sigma: jnp.ndarray
    C_mu: jnp.ndarray
    C_sigma: jnp.ndarray
    L_mu: jnp.ndarray
    L_sigma: jnp.ndarray
    phi_mu: jnp.ndarray
    phi_sigma: jnp.ndarray


class VariationalState(NamedTuple):
    """Per-agent, per-route multivariate-Gaussian posterior.

    Attributes:
        mu: ``(N, 2, 4)`` per-agent, per-route mean of $(F, C, L, \\phi)$.
        scale_tril: ``(N, 2, 4, 4)`` lower-triangular Cholesky factor.
    """

    mu: jnp.ndarray
    scale_tril: jnp.ndarray


def _inflate_sigma(
    sigma_cohort: jnp.ndarray,
    n_stale: jnp.ndarray,
    sigma_drift: jnp.ndarray,
) -> jnp.ndarray:
    """Inflate the cohort-default σ by ``n_stale`` days of drift.

    ``σ_eff² = σ_cohort² + n_stale · σ_drift²``. This is the variance the
    latent would have under a Gaussian random walk with per-day SD
    ``σ_drift`` propagating undisturbed for ``n_stale`` days since the
    last observation. All inputs broadcast to ``(N, 2)``.
    """
    n_stale_f = n_stale.astype(sigma_cohort.dtype)
    return jnp.sqrt(sigma_cohort ** 2 + n_stale_f * sigma_drift ** 2)


def _build_prior(
    F_mu: jnp.ndarray, F_sigma: jnp.ndarray,
    C_mu: jnp.ndarray, C_sigma: jnp.ndarray,
    L_mu: jnp.ndarray, L_sigma: jnp.ndarray,
    phi_mu: jnp.ndarray, phi_sigma: jnp.ndarray,
) -> VariationalState:
    """Assemble the joint Gaussian prior per (agent, route).

    $F$, $C$, $L$, and $\\phi$ are independent at the prior level; the Cholesky
    factor is diagonal. Returns a :class:`VariationalState` (mu + scale_tril).
    """
    # Mean: (F, C, L, phi) stacked along last axis → (N, 2, 4).
    mu = jnp.stack([F_mu, C_mu, L_mu, phi_mu], axis=-1)

    # Diagonal Cholesky: (N, 2, 4, 4).
    scale_tril = jnp.zeros((*F_mu.shape, 4, 4))
    scale_tril = scale_tril.at[..., F_IDX, F_IDX].set(F_sigma)
    scale_tril = scale_tril.at[..., C_IDX, C_IDX].set(C_sigma)
    scale_tril = scale_tril.at[..., L_IDX, L_IDX].set(L_sigma)
    scale_tril = scale_tril.at[..., PHI_IDX, PHI_IDX].set(phi_sigma)
    return VariationalState(mu=mu, scale_tril=scale_tril)


def init_variational_state(
    cohort_priors: CohortPriors,
) -> VariationalState:
    """Day-0 state = the cohort-default joint prior.

    No observations yet; the closed-form smoother starts from this and
    rebuilds a fresh prior with mean carry-forward + Σ-reset (and stale-
    route inflation) on every window-step.
    """
    return _build_prior(
        F_mu=cohort_priors.F_mu, F_sigma=cohort_priors.F_sigma,
        C_mu=cohort_priors.C_mu, C_sigma=cohort_priors.C_sigma,
        L_mu=cohort_priors.L_mu, L_sigma=cohort_priors.L_sigma,
        phi_mu=cohort_priors.phi_mu, phi_sigma=cohort_priors.phi_sigma,
    )


# --------------------------------------------------------------------------
# Closed-form linearised Kalman update
# --------------------------------------------------------------------------


def _kalman_one_obs(
    mu: jnp.ndarray,
    Sigma: jnp.ndarray,
    H: jnp.ndarray,
    innovation: jnp.ndarray,
    R_var: jnp.ndarray,
    active: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """One rank-1 Kalman update, gated by ``active``.

    Standard innovation-form update:

    * ``S = H Σ H^T + R``,
    * ``K = Σ H^T / S``,
    * ``μ ← μ + K · innovation``,
    * ``Σ ← Σ - K · (H Σ)``.

    Where ``active = 0`` the update is a no-op (innovation gated to zero
    and Σ left untouched via ``jnp.where``).

    Args:
        mu:         ``(N, 2, D)``
        Sigma:      ``(N, 2, D, D)``
        H:          ``(N, 2, D)`` row of the observation Jacobian
        innovation: ``(N, 2)`` residual ``y - H·μ - b``
        R_var:      ``(N, 2)`` observation noise variance
        active:     ``(N, 2)`` 0/1 gate per (agent, route)
    """
    H_Sigma = jnp.einsum("...d,...de->...e", H, Sigma)  # (N, 2, D)
    S = jnp.einsum("...d,...d->...", H_Sigma, H) + R_var  # (N, 2)
    K = H_Sigma / S[..., None]                            # (N, 2, D)

    gated_innov = active * innovation                     # (N, 2)
    mu_new = mu + K * gated_innov[..., None]

    Sigma_update = jnp.einsum("...i,...j->...ij", K, H_Sigma)
    Sigma_new = jnp.where(
        active[..., None, None] > 0.5,
        Sigma - Sigma_update,
        Sigma,
    )
    return mu_new, Sigma_new


def _kalman_one_obs_at(
    mu: jnp.ndarray,
    Sigma: jnp.ndarray,
    idx: int,
    innovation: jnp.ndarray,
    R_var: jnp.ndarray,
    active: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """:func:`_kalman_one_obs` for a direct observation of one latent
    (``H`` one-hot at ``idx``). Same result: ``H Σ`` is row ``idx`` of ``Σ``
    and ``H Σ H^T`` is ``Σ[idx, idx]``, without the multiplications by zero."""
    H_Sigma = Sigma[..., idx, :]                          # (N, 2, D)
    S = H_Sigma[..., idx] + R_var                         # (N, 2)
    K = H_Sigma / S[..., None]                            # (N, 2, D)

    gated_innov = active * innovation                     # (N, 2)
    mu_new = mu + K * gated_innov[..., None]

    Sigma_update = jnp.einsum("...i,...j->...ij", K, H_Sigma)
    Sigma_new = jnp.where(
        active[..., None, None] > 0.5,
        Sigma - Sigma_update,
        Sigma,
    )
    return mu_new, Sigma_new


def _laplace_iter_step(
    mu_lin: jnp.ndarray,
    prior_mu: jnp.ndarray,
    prior_Sigma: jnp.ndarray,
    route_chosen_window: jnp.ndarray,
    y_tt_window: jnp.ndarray,
    sigma_tt_window: jnp.ndarray,
    y_L_window: jnp.ndarray,
    sigma_L_window: jnp.ndarray,
    y_phi_window: jnp.ndarray,
    sigma_phi_window: jnp.ndarray,
    obs_mask: jnp.ndarray,
    signalised: jnp.ndarray,
    y_extra_L_window: jnp.ndarray,
    sigma_extra_L_window: jnp.ndarray,
    mask_extra_L_window: jnp.ndarray,
    y_extra_phi_window: jnp.ndarray,
    sigma_extra_phi_window: jnp.ndarray,
    mask_extra_phi_window: jnp.ndarray,
    phi_lo: float,
    phi_hi: float,
    W: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """One iterated-Laplace step.

    Linearises the TT forward map around ``mu_lin`` and folds in all W
    chosen-route observations (TT, L, and, on signalised routes, the green
    split ``phi``) starting from the prior. First-hand only for these: an
    unchosen route receives no information from them.

    In addition, it folds in any **extra-observation** relays (CG:
    ``y_extra_L``; SN: ``y_extra_phi``) gated by a **choice-independent** mask
    (``mask_extra_L``/``mask_extra_phi``). These carry the true realised route
    queue / green split into routes the traveller did *not* take; the masks are
    constructed (in :mod:`inference.population`) to be zero on the chosen route
    (the first-hand observation wins, no double counting) and zero everywhere
    when nothing is relayed, in which case these folds are exact no-ops and the
    smoother is bit-identical to the chosen-route-only model. The
    ``mask_extra_*`` arrays are ``(N, R, W)``, one value per route, so, unlike
    the chosen-route ``y_L``/``y_phi`` (``(N, W)`` broadcast via the ``chosen``
    one-hot), they do not use the ``chosen`` selector. The ``phi`` relay is
    additionally gated to signalised routes.
    """
    N, R, _ = prior_mu.shape
    F_lin = mu_lin[..., F_IDX]
    C_lin = mu_lin[..., C_IDX]
    L_lin = mu_lin[..., L_IDX]
    phi_lin = mu_lin[..., PHI_IDX]
    C_safe = jnp.maximum(C_lin, 100.0)
    phi_clip = jnp.clip(phi_lin, phi_lo, phi_hi)
    sig = signalised[None, :]                             # (1, R)
    green = jnp.where(sig > 0.5, phi_clip, 1.0)           # (N, R)
    denom = C_safe * green

    chosen = (
        route_chosen_window[:, None, :] == jnp.arange(R)[None, :, None]
    ).astype(prior_mu.dtype)  # (N, R, W)
    active_all = chosen * obs_mask[:, None, :]  # (N, R, W)

    # --- y_TT linearised at mu_lin (fixed within this step, so built once) ---
    # h = F + 60 L / (phi*C) on signalised routes (green=phi), else
    # F + 60 L / C (green=1). Jacobian rows:
    #   ∂h/∂F = 1,  ∂h/∂C = -60 L /(C²·green),  ∂h/∂L = 60/(C·green),
    #   ∂h/∂phi = -60 L /(C·phi²)  on signalised routes, else 0.
    H_tt = jnp.zeros((N, R, 4), dtype=prior_mu.dtype)
    H_tt = H_tt.at[..., F_IDX].set(1.0)
    H_tt = H_tt.at[..., C_IDX].set(-60.0 * L_lin / (C_safe ** 2 * green))
    H_tt = H_tt.at[..., L_IDX].set(60.0 / denom)
    H_tt = H_tt.at[..., PHI_IDX].set(
        jnp.where(sig > 0.5, -60.0 * L_lin / (C_safe * phi_clip ** 2), 0.0)
    )
    # Predicted TT at the linearisation point; the innovation below is the
    # standard-form ``y - H·μ - b`` with ``b = h(mu_lin) - H·mu_lin``. After the
    # first observation in this iter ``mu`` may have moved off ``mu_lin``; the
    # next Laplace iter re-linearises around the updated mean so the local
    # Taylor stays valid.
    h_pred = F_lin + 60.0 * L_lin / denom
    H_dot_mu_lin = jnp.einsum("...d,...d->...", H_tt, mu_lin)

    # Days on which something is relayed (CG / SN); on the other days the relay
    # folds are exact no-ops and are skipped.
    relay_L_days = (mask_extra_L_window > 0).any(axis=(0, 1))       # (W,)
    relay_phi_days = (mask_extra_phi_window > 0).any(axis=(0, 1))   # (W,)

    def _fold_day(d, carry):
        mu, Sigma = carry
        active_d = active_all[..., d]                     # (N, R)

        # --- y_TT,d ------------------------------------------------------
        H_dot_mu = jnp.einsum("...d,...d->...", H_tt, mu)
        innovation = y_tt_window[:, d][:, None] - h_pred - (H_dot_mu - H_dot_mu_lin)
        R_var = (sigma_tt_window[:, d][:, None]) ** 2     # (N, R)

        mu, Sigma = _kalman_one_obs(mu, Sigma, H_tt, innovation, R_var, active_d)

        # --- y_L,d: linear; H_L is one-hot at L_IDX ---------------------
        innov_L = y_L_window[:, d][:, None] - mu[..., L_IDX]
        R_var_L = (sigma_L_window[:, d][:, None]) ** 2

        mu, Sigma = _kalman_one_obs_at(mu, Sigma, L_IDX, innov_L, R_var_L, active_d)

        # --- y_phi,d: direct green-split obs, signalised routes only ----
        # H_phi one-hot at PHI_IDX; gated to chosen AND signalised routes.
        # This is what identifies phi separately from the saturation flow C.
        innov_phi = y_phi_window[:, d][:, None] - mu[..., PHI_IDX]
        R_var_phi = (sigma_phi_window[:, d][:, None]) ** 2
        active_phi = active_d * sig                       # (N, R)

        mu, Sigma = _kalman_one_obs_at(mu, Sigma, PHI_IDX, innov_phi, R_var_phi, active_phi)

        # --- extra-observation relays (choice-INDEPENDENT) ------------------
        # CG: y_extra_L,d is a per-route realised queue, folded like y_L (one-hot
        # at L_IDX). Gated by mask_extra_L (already excludes the chosen route, so
        # no double counting with the first-hand y_L above).
        def _relay_L(c):
            m, S_ = c
            innov_xL = y_extra_L_window[..., d] - m[..., L_IDX]      # (N, R)
            R_var_xL = (sigma_extra_L_window[..., d]) ** 2           # (N, R)
            active_xL = mask_extra_L_window[..., d]                  # (N, R)
            return _kalman_one_obs_at(m, S_, L_IDX, innov_xL, R_var_xL, active_xL)

        # SN: y_extra_phi,d is a per-route realised green split, folded like
        # y_phi. Gated by mask_extra_phi AND the signalised mask (phi inert on
        # bypass).
        def _relay_phi(c):
            m, S_ = c
            innov_xphi = y_extra_phi_window[..., d] - m[..., PHI_IDX]  # (N, R)
            R_var_xphi = (sigma_extra_phi_window[..., d]) ** 2         # (N, R)
            active_xphi = mask_extra_phi_window[..., d] * sig          # (N, R)
            return _kalman_one_obs_at(m, S_, PHI_IDX, innov_xphi, R_var_xphi, active_xphi)

        mu, Sigma = jax.lax.cond(relay_L_days[d], _relay_L, lambda c: c, (mu, Sigma))
        mu, Sigma = jax.lax.cond(relay_phi_days[d], _relay_phi, lambda c: c, (mu, Sigma))
        return mu, Sigma

    # One compiled loop over the window days (a Python loop would unroll all W
    # days into the kernel, so tracing and compiling grew with W). A day slot in
    # which no agent has an active observation is an exact no-op (every update
    # above is gated to zero), and the buffers fill from the end, so the loop
    # starts at the first slot that holds an observation: early in a run most of
    # the window is still empty.
    used = (obs_mask > 0).any(axis=0) | relay_L_days | relay_phi_days  # (W,)
    first = jnp.where(used.any(), jnp.argmax(used), W).astype(jnp.int32)
    mu, Sigma = jax.lax.fori_loop(
        first, jnp.int32(W), _fold_day, (prior_mu, prior_Sigma))

    # Symmetrise Σ for numerical safety (rank-1 updates preserve symmetry
    # in exact arithmetic; float rounding can drift).
    Sigma = 0.5 * (Sigma + jnp.swapaxes(Sigma, -1, -2))
    return mu, Sigma


class ObsNoisePosterior(NamedTuple):
    """Per-agent Gamma posteriors over the observation precision of each channel.

    Each field is ``(N,)``. The precision posterior for channel ``c`` is
    ``Gamma(a_c, b_c)``; the learned noise SD is ``sqrt(E[sigma_c^2]) =
    sqrt(b_c / (a_c - 1))`` and the state update uses ``E[tau_c] = a_c / b_c``.
    """

    a_tt: jnp.ndarray
    b_tt: jnp.ndarray
    a_L: jnp.ndarray
    b_L: jnp.ndarray
    a_phi: jnp.ndarray
    b_phi: jnp.ndarray


def _vb_noise_posterior(
    mu: jnp.ndarray,
    Sigma: jnp.ndarray,
    route_chosen_window: jnp.ndarray,
    y_tt_window: jnp.ndarray,
    y_L_window: jnp.ndarray,
    y_phi_window: jnp.ndarray,
    obs_mask: jnp.ndarray,
    signalised: jnp.ndarray,
    a0: float,
    b0_tt: jnp.ndarray,
    b0_L: jnp.ndarray,
    b0_phi: jnp.ndarray,
    phi_lo: float,
    phi_hi: float,
) -> ObsNoisePosterior:
    """Conjugate Gamma update of each channel's per-agent observation precision,
    given the current state posterior ``q(z) = N(mu, Sigma)``.

    For each observation channel the update pools the agent's active window slots
    (first-hand: only the chosen route on each observed day; ``phi`` additionally
    only on signalised routes):
    ``a_post = a0 + 1/2 * N_active`` and
    ``b_post = b0 + 1/2 * sum_active E[(y - h(z))^2]`` with the residual
    expectation including the state predictive variance:
    ``E[(y - h)^2] = (y - h(mu))^2 + H Sigma H^T``. The TT channel uses the
    linearised forward map ``h = F + 60 L/(phi C)`` and its Jacobian; the L and
    phi channels are identity so their predictive variance is ``Sigma_LL`` /
    ``Sigma_phiphi``.
    """
    N, R, _ = mu.shape
    chosen = (
        route_chosen_window[:, None, :] == jnp.arange(R)[None, :, None]
    ).astype(mu.dtype)                                   # (N, R, W)
    active = chosen * obs_mask[:, None, :]               # (N, R, W)

    F = mu[..., F_IDX]; C = mu[..., C_IDX]
    L = mu[..., L_IDX]; phi = mu[..., PHI_IDX]
    C_safe = jnp.maximum(C, 100.0)
    phi_clip = jnp.clip(phi, phi_lo, phi_hi)
    sig = signalised[None, :]                            # (1, R)
    green = jnp.where(sig > 0.5, phi_clip, 1.0)
    denom = C_safe * green
    h_pred = F + 60.0 * L / denom                        # (N, R)

    # TT Jacobian + predictive variance H Sigma H^T per (agent, route).
    H_tt = jnp.zeros((N, R, 4), dtype=mu.dtype)
    H_tt = H_tt.at[..., F_IDX].set(1.0)
    H_tt = H_tt.at[..., C_IDX].set(-60.0 * L / (C_safe ** 2 * green))
    H_tt = H_tt.at[..., L_IDX].set(60.0 / denom)
    H_tt = H_tt.at[..., PHI_IDX].set(
        jnp.where(sig > 0.5, -60.0 * L / (C_safe * phi_clip ** 2), 0.0))
    predvar_tt = jnp.einsum("...d,...de,...e->...", H_tt, Sigma, H_tt)  # (N, R)
    predvar_L = Sigma[..., L_IDX, L_IDX]
    predvar_phi = Sigma[..., PHI_IDX, PHI_IDX]

    def _update(active_c, y_window, h, predvar, a0, b0):
        # residual^2 per (agent, route, day) + state predictive variance
        resid2 = (y_window[:, None, :] - h[..., None]) ** 2 + predvar[..., None]
        n_act = active_c.sum(axis=(1, 2))                # (N,)
        ss = (active_c * resid2).sum(axis=(1, 2))        # (N,)
        return a0 + 0.5 * n_act, b0 + 0.5 * ss

    a_tt, b_tt = _update(active, y_tt_window, h_pred, predvar_tt, a0, b0_tt)
    a_L, b_L = _update(active, y_L_window, L, predvar_L, a0, b0_L)
    active_phi = active * sig[..., None]                 # signalised + chosen
    a_phi, b_phi = _update(active_phi, y_phi_window, phi, predvar_phi, a0, b0_phi)
    return ObsNoisePosterior(a_tt, b_tt, a_L, b_L, a_phi, b_phi)


def window_step(
    state: VariationalState,
    cohort_priors: CohortPriors,
    route_chosen_window: jnp.ndarray,
    y_tt_window: jnp.ndarray,
    sigma_tt_window: jnp.ndarray,
    y_L_window: jnp.ndarray,
    sigma_L_window: jnp.ndarray,
    y_phi_window: jnp.ndarray,
    sigma_phi_window: jnp.ndarray,
    obs_mask: jnp.ndarray,
    signalised: jnp.ndarray,
    W: int,
    y_extra_L_window: jnp.ndarray | None = None,
    sigma_extra_L_window: jnp.ndarray | None = None,
    mask_extra_L_window: jnp.ndarray | None = None,
    y_extra_phi_window: jnp.ndarray | None = None,
    sigma_extra_phi_window: jnp.ndarray | None = None,
    mask_extra_phi_window: jnp.ndarray | None = None,
    n_stale_days: jnp.ndarray | None = None,
    sigma_F_drift: jnp.ndarray | float = 0.0,
    sigma_C_drift: jnp.ndarray | float = 0.0,
    sigma_L_drift: jnp.ndarray | float = 0.0,
    sigma_phi_drift: jnp.ndarray | float = 0.0,
    n_laplace_iters: int = 3,
    mean_revert_days: jnp.ndarray | float = 0.0,
    phi_lo: float = PHI_LO_DEFAULT,
    phi_hi: float = PHI_HI_DEFAULT,
    learn_obs_noise: bool = False,
    obs_noise_a0: float = 1.0,
    obs_noise_vb_iters: int = 8,
    return_obs_noise: bool = False,
) -> VariationalState | tuple[VariationalState, ObsNoisePosterior | None]:
    """One smoother step: rebuild prior (with carry-forward + Σ inflation),
    then iterated linearised Kalman over the W-day window.

    When ``learn_obs_noise`` is set, the per-agent observation-noise SD of each
    channel (TT, L, phi) is **learned** by mean-field VB instead of fixed at the
    passed ``sigma_*_window``: a conjugate ``Gamma`` precision posterior per agent
    per channel, interleaved with the Laplace iterations (the state step uses the
    expected precision ``E[tau]``; the noise step is :func:`_vb_noise_posterior`).
    The passed ``sigma_*_window`` then only set the (weakly-informative) prior
    centre. Per-agent windows are short, so the shared prior provides shrinkage.
    With ``learn_obs_noise=False`` the smoother is bit-identical to before.
    If ``return_obs_noise`` is set, returns ``(state, ObsNoisePosterior|None)``;
    otherwise just ``state`` (the default, so existing callers are unaffected).

    For an unobserved route (no `obs_mask=1` & `route_chosen==r` slot in
    the buffer), the Kalman updates have ``active = 0`` everywhere and
    the posterior equals the (inflated) prior exactly. No SVI noise, no
    "clamp" needed.

    Inputs:
        ``y_tt_window``:    realised TT obs per (agent, day), shape ``(N, W)``.
        ``sigma_tt_window``: TT noise SD,                       ``(N, W)``.
        ``y_L_window``:     noisy queue-length obs,             ``(N, W)``.
        ``sigma_L_window``: L noise SD,                         ``(N, W)``.
        ``n_stale_days``:   ``(N, 2)`` days since each (agent, route) was
                            last observed; ``None`` ⇒ all-zeros (no inflation).
        ``sigma_F_drift``, ``sigma_C_drift``, ``sigma_L_drift``: per-day
            drift SDs. Each scalar or ``(N, 2)``. Defaults of ``0`` ⇒
            Σ-reset to cohort default with no inflation.
        ``n_laplace_iters``: relinearisation count. ``3`` is plenty for
            convergence at default knobs; ``1`` ≡ basic EKF.
        ``mean_revert_days``: number of stale days after which the carry-forward
            mean for an unobserved route is fully reverted to the cohort prior
            mean. Quadratic (back-loaded) schedule: ``t = min(n_stale/days, 1)``,
            ``f = t²``. The mean stays near its carry-forward value for most of
            the window, then accelerates toward the prior, reaching it exactly at
            ``N`` days. ``0`` = disabled. Per-agent ``(N,)``, ``(N, 2)``, scalar.
    """
    F_carry = state.mu[..., F_IDX]                       # (N, 2)
    C_carry = state.mu[..., C_IDX]                       # (N, 2)
    L_carry = state.mu[..., L_IDX]                       # (N, 2)
    phi_carry = state.mu[..., PHI_IDX]                   # (N, 2)

    if n_stale_days is None:
        n_stale_days = jnp.zeros_like(F_carry, dtype=jnp.int32)
    n_stale_b = jnp.broadcast_to(jnp.asarray(n_stale_days), F_carry.shape)

    md = jnp.asarray(mean_revert_days, dtype=F_carry.dtype)
    if md.ndim == 1:
        md = md[:, None]   # (N,) → (N, 1) to broadcast over routes
    md_b = jnp.broadcast_to(md, F_carry.shape)
    # Quadratic (back-loaded): f = min(n_stale / days, 1)^2. md_b == 0
    # means disabled for that (agent, route); the where-mask below selects
    # f = 0 in that case. The 1.0 floor inside the divide is purely to keep
    # the value finite for md_b == 0 entries (the where then discards it).
    md_safe = jnp.where(md_b > 0, md_b, 1.0)
    t = jnp.minimum(n_stale_b.astype(F_carry.dtype) / md_safe, 1.0)
    f = jnp.where(md_b > 0, t ** 2, 0.0)
    F_carry = (1.0 - f) * F_carry + f * cohort_priors.F_mu
    C_carry = (1.0 - f) * C_carry + f * cohort_priors.C_mu
    L_carry = (1.0 - f) * L_carry + f * cohort_priors.L_mu
    phi_carry = (1.0 - f) * phi_carry + f * cohort_priors.phi_mu
    sigma_F_drift_b = jnp.broadcast_to(
        jnp.asarray(sigma_F_drift, dtype=F_carry.dtype), F_carry.shape,
    )
    sigma_C_drift_b = jnp.broadcast_to(
        jnp.asarray(sigma_C_drift, dtype=F_carry.dtype), F_carry.shape,
    )
    sigma_L_drift_b = jnp.broadcast_to(
        jnp.asarray(sigma_L_drift, dtype=F_carry.dtype), F_carry.shape,
    )
    sigma_phi_drift_b = jnp.broadcast_to(
        jnp.asarray(sigma_phi_drift, dtype=F_carry.dtype), F_carry.shape,
    )

    F_sigma_eff = _inflate_sigma(cohort_priors.F_sigma, n_stale_b, sigma_F_drift_b)
    C_sigma_eff = _inflate_sigma(cohort_priors.C_sigma, n_stale_b, sigma_C_drift_b)
    L_sigma_eff = _inflate_sigma(cohort_priors.L_sigma, n_stale_b, sigma_L_drift_b)
    phi_sigma_eff = _inflate_sigma(cohort_priors.phi_sigma, n_stale_b, sigma_phi_drift_b)

    prior = _build_prior(
        F_mu=F_carry, F_sigma=F_sigma_eff,
        C_mu=C_carry, C_sigma=C_sigma_eff,
        L_mu=L_carry, L_sigma=L_sigma_eff,
        phi_mu=phi_carry, phi_sigma=phi_sigma_eff,
    )

    prior_Sigma = prior.scale_tril @ jnp.swapaxes(prior.scale_tril, -1, -2)

    # Extra-observation relay windows default to all-zero masks (a no-op):
    # callers that relay no CG/SN information (or pre-extra-obs callers) leave
    # these None and recover the exact chosen-route-only smoother.
    extra_shape = (*prior.mu.shape[:2], W)  # (N, R, W)
    if mask_extra_L_window is None:
        mask_extra_L_window = jnp.zeros(extra_shape)
    if y_extra_L_window is None:
        y_extra_L_window = jnp.zeros(extra_shape)
    if sigma_extra_L_window is None:
        sigma_extra_L_window = jnp.ones(extra_shape)
    if mask_extra_phi_window is None:
        mask_extra_phi_window = jnp.zeros(extra_shape)
    if y_extra_phi_window is None:
        y_extra_phi_window = jnp.zeros(extra_shape)
    if sigma_extra_phi_window is None:
        sigma_extra_phi_window = jnp.ones(extra_shape)

    mu = prior.mu
    Sigma = prior_Sigma

    # Observation-noise learning (optional): per-agent Gamma precision priors
    # centred at the passed (fixed) sigmas; the effective per-channel SD used in
    # the state step is refreshed from the running posterior each iteration.
    obs_noise = None
    if learn_obs_noise:
        a0 = float(obs_noise_a0)
        b0_tt = a0 * sigma_tt_window[:, -1] ** 2          # (N,) prior centre
        b0_L = a0 * sigma_L_window[:, -1] ** 2
        b0_phi = a0 * sigma_phi_window[:, -1] ** 2
        # E[tau] = a/b; start at the prior precision.
        sig_tt = sigma_tt_window[:, -1]
        sig_L = sigma_L_window[:, -1]
        sig_phi = sigma_phi_window[:, -1]
        n_iters = max(int(n_laplace_iters), int(obs_noise_vb_iters))
    else:
        n_iters = int(n_laplace_iters)

    for _ in range(n_iters):
        if learn_obs_noise:
            # Broadcast the current per-agent learned SD across the window.
            ones_w = jnp.ones((1, W), dtype=mu.dtype)
            sig_tt_eff = sig_tt[:, None] * ones_w
            sig_L_eff = sig_L[:, None] * ones_w
            sig_phi_eff = sig_phi[:, None] * ones_w
        else:
            sig_tt_eff, sig_L_eff, sig_phi_eff = (
                sigma_tt_window, sigma_L_window, sigma_phi_window)

        mu, Sigma = _laplace_iter_step(
            mu_lin=mu,
            prior_mu=prior.mu,
            prior_Sigma=prior_Sigma,
            route_chosen_window=route_chosen_window,
            y_tt_window=y_tt_window,
            sigma_tt_window=sig_tt_eff,
            y_L_window=y_L_window,
            sigma_L_window=sig_L_eff,
            y_phi_window=y_phi_window,
            sigma_phi_window=sig_phi_eff,
            obs_mask=obs_mask,
            signalised=signalised,
            y_extra_L_window=y_extra_L_window,
            sigma_extra_L_window=sigma_extra_L_window,
            mask_extra_L_window=mask_extra_L_window,
            y_extra_phi_window=y_extra_phi_window,
            sigma_extra_phi_window=sigma_extra_phi_window,
            mask_extra_phi_window=mask_extra_phi_window,
            phi_lo=phi_lo,
            phi_hi=phi_hi,
            W=W,
        )

        if learn_obs_noise:
            obs_noise = _vb_noise_posterior(
                mu, Sigma, route_chosen_window, y_tt_window, y_L_window,
                y_phi_window, obs_mask, signalised, a0, b0_tt, b0_L, b0_phi,
                phi_lo, phi_hi,
            )
            # State step uses the expected precision E[tau] = a/b -> SD sqrt(b/a).
            sig_tt = jnp.sqrt(obs_noise.b_tt / obs_noise.a_tt)
            sig_L = jnp.sqrt(obs_noise.b_L / obs_noise.a_L)
            sig_phi = jnp.sqrt(obs_noise.b_phi / obs_noise.a_phi)

    scale_tril = jnp.linalg.cholesky(Sigma)
    new_state = VariationalState(mu=mu, scale_tril=scale_tril)
    if return_obs_noise:
        return new_state, obs_noise
    return new_state


# JIT-compiled smoother (the per-day hot path). ``window_step`` is
# ``jax.numpy`` with a Python loop over the Laplace/VB iterations and a
# ``lax.fori_loop`` over the W-day window, so the kernel's size and its compile
# time do not grow with W. ``jax.jit`` fuses the per-day work into one compiled
# kernel. The static args are the ones that set loop counts / branch structure /
# output shape; they are constant within a run, so this compiles once (on the
# first day) and is reused for every later day and every sweep experiment (same
# N/W/R). The remaining float/array args stay traced (no recompile when their
# values change).
window_step_jit = jax.jit(
    window_step,
    static_argnames=(
        "W",
        "n_laplace_iters",
        "learn_obs_noise",
        "obs_noise_a0",
        "obs_noise_vb_iters",
        "return_obs_noise",
    ),
)
