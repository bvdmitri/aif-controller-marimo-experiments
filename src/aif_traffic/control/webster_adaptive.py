"""Webster-style adaptive split (equisaturation), re-evaluated each interval.

Webster's rule allocates green in proportion to the flow ratios
``y_m = q_m / s_m`` so that both movements reach the same degree of
saturation. Here the flows are *measured*: ``q_m`` is the arrival rate at the
stop line over the past ``window_min`` minutes (only steps before the decision
step are used, no look-ahead), optionally augmented by ``L_m / T``, the rate
needed to clear the standing queue within one control interval ``T``. This is
the classical demand-proportional (SCATS-like degree-of-saturation balancing)
counterpart of the queue-feedback controller.

Arrivals are read from the day's inflow arrays passed in ``prepare_day``,
restricted to past steps; under the default (oracle) forecast those equal the
realised arrivals.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..network import link_inflows
from ..parameters import NetworkParams, SignalParams, SimParams, WebsterAdaptiveControllerSpec
from .interface import BaseController, project_to_constraint


class WebsterAdaptiveController(BaseController):
    name = "webster_adaptive"

    def __init__(self, spec: WebsterAdaptiveControllerSpec, signal: SignalParams,
                 net: NetworkParams, sim: SimParams):
        self.spec = spec
        self.signal = signal
        self.net = net
        self.sim = sim
        self.sig_ab, self.sig_cd = net.signalised_links
        self._Q: dict[int, np.ndarray] | None = None
        self._n_delay = net.n_delay(sim.dt_min)
        self._last = (signal.phi_sat / 2.0, signal.phi_sat / 2.0)
        if getattr(spec, "fallback", "hold") not in ("hold", "equal"):
            raise ValueError(f"unknown Webster fallback {spec.fallback!r}")

    def prepare_day(self, context) -> None:
        self._Q = link_inflows(context["inflow_by_route"], self.net)

    def _arrival_rate(self, lid: int, k: int) -> float:
        """Mean stop-line arrival rate (veh/h) over the past window (steps < k)."""
        if self._Q is None or k <= 0:
            return 0.0
        w = self.sim.n_steps(self.spec.window_min)
        N_l = self._n_delay[lid]
        idx = np.arange(max(0, k - w), k) - N_l
        idx = idx[idx >= 0]
        if idx.size == 0:
            return 0.0
        return float(np.mean(np.asarray(self._Q[lid])[idx]))

    def decide(self, queue_obs: Mapping[int, float], k: int) -> tuple[float, float]:
        T_h = self.spec.control_interval_min / 60.0
        y = []
        for lid in (self.sig_ab, self.sig_cd):
            q = self._arrival_rate(lid, k)
            if self.spec.include_queue:
                q += float(queue_obs.get(lid, 0.0)) / T_h
            y.append(q / self.net.cbar(lid))
        sat = self.signal.phi_sat
        if y[0] + y[1] <= 0.0:
            if getattr(self.spec, "fallback", "hold") == "equal":
                self._last = (sat / 2.0, sat / 2.0)
            return self._last
        self._last = project_to_constraint(sat * y[0] / (y[0] + y[1]), sat,
                                           self.signal.phi_min)
        return self._last

    def snapshot(self) -> dict:
        return {"name": self.name, "phi2_last": self._last[0]}
