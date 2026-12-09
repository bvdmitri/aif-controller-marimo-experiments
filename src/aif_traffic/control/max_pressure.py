"""Max-pressure controller (Varaiya 2013) for the two-movement junction.

The pressure of a movement is its saturation flow times the difference between
its queue and the queue of the link it discharges into (link 3 for the A--B
movement on link 2, link 7 for the C--D movement on link 6). Two variants:

* ``proportional`` (default): fixed-cycle form, the usable green is split in
  proportion to the (non-negative) pressures;
* ``bangbang``: the original slot-based rule, the higher-pressure movement gets
  the maximum feasible green for the whole control interval.

Only detector readings are used (no model, no forecast). With
``feedback="instant"`` (default) the pressures use the reading at the decision
step; with ``feedback="interval_mean"`` they use the mean of the per-step
readings over the past control interval, received through ``observe_step``.
``mode="bangbang"`` with ``feedback="interval_mean"`` is the cycle-based max
pressure (Cb-MP) of Anderson et al. (2018): their eq. (16) is a linear
programme in the phase proportions, so the highest-pressure movement receives
all green above the minimum, and the feedback is the average queue over the
previous cycle.
"""

from __future__ import annotations

from typing import Mapping

from ..parameters import MaxPressureControllerSpec, NetworkParams, SignalParams
from .interface import BaseController, project_to_constraint

_DOWNSTREAM = {2: 3, 6: 7}


class MaxPressureController(BaseController):
    name = "max_pressure"

    def __init__(self, spec: MaxPressureControllerSpec, signal: SignalParams,
                 net: NetworkParams):
        if spec.mode not in ("proportional", "bangbang"):
            raise ValueError(f"unknown max-pressure mode {spec.mode!r}")
        if getattr(spec, "feedback", "instant") not in ("instant", "interval_mean"):
            raise ValueError(f"unknown max-pressure feedback {spec.feedback!r}")
        self.spec = spec
        self.signal = signal
        self.net = net
        self.sig_ab, self.sig_cd = net.signalised_links
        self._last = (signal.phi_sat / 2.0, signal.phi_sat / 2.0)
        self._sum: dict[int, float] = {}
        self._n = 0
        if getattr(spec, "feedback", "instant") == "interval_mean":
            # Only defined in this mode, so the simulator installs the per-step
            # hook only when it is needed.
            self.observe_step = self._observe_step

    def prepare_day(self, context) -> None:
        self._sum, self._n = {}, 0

    def _observe_step(self, queue_obs: Mapping[int, float], k: int) -> None:
        """Accumulate the per-step reading (called every step, before decide)."""
        for lid, v in queue_obs.items():
            self._sum[lid] = self._sum.get(lid, 0.0) + float(v)
        self._n += 1

    def _pressure(self, queue_obs: Mapping[int, float], lid: int) -> float:
        down = _DOWNSTREAM.get(lid)
        L_up = float(queue_obs.get(lid, 0.0))
        L_down = float(queue_obs.get(down, 0.0)) if down is not None else 0.0
        return self.net.cbar(lid) * max(L_up - L_down, 0.0)

    def decide(self, queue_obs: Mapping[int, float], k: int) -> tuple[float, float]:
        if getattr(self.spec, "feedback", "instant") == "interval_mean" and self._n > 0:
            queue_obs = {lid: v / self._n for lid, v in self._sum.items()}
            self._sum, self._n = {}, 0
        p2 = self._pressure(queue_obs, self.sig_ab)
        p6 = self._pressure(queue_obs, self.sig_cd)
        sat, lo = self.signal.phi_sat, self.signal.phi_min
        if p2 + p6 <= 0.0:
            return self._last  # no pressure anywhere: hold the current plan
        if self.spec.mode == "bangbang":
            phi2 = sat - lo if p2 >= p6 else lo
        else:
            phi2 = lo + (sat - 2.0 * lo) * p2 / (p2 + p6)
        self._last = project_to_constraint(phi2, sat, lo)
        return self._last

    def snapshot(self) -> dict:
        return {"name": self.name, "mode": self.spec.mode,
                "feedback": getattr(self.spec, "feedback", "instant"),
                "phi2_last": self._last[0]}
