"""Max-pressure controller (Varaiya 2013) for the two-movement junction.

The pressure of a movement is its saturation flow times the difference between
its queue and the queue of the link it discharges into (link 3 for the A--B
movement on link 2, link 7 for the C--D movement on link 6). Two variants:

* ``proportional`` (default): fixed-cycle form, the usable green is split in
  proportion to the (non-negative) pressures;
* ``bangbang``: the original slot-based rule, the higher-pressure movement gets
  the maximum feasible green for the whole control interval.

Only the current detector readings are used (no model, no forecast). Revision
benchmark for Reviewer 1 (Q4c).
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
        self.spec = spec
        self.signal = signal
        self.net = net
        self.sig_ab, self.sig_cd = net.signalised_links
        self._last = (signal.phi_sat / 2.0, signal.phi_sat / 2.0)

    def _pressure(self, queue_obs: Mapping[int, float], lid: int) -> float:
        down = _DOWNSTREAM.get(lid)
        L_up = float(queue_obs.get(lid, 0.0))
        L_down = float(queue_obs.get(down, 0.0)) if down is not None else 0.0
        return self.net.cbar(lid) * max(L_up - L_down, 0.0)

    def decide(self, queue_obs: Mapping[int, float], k: int) -> tuple[float, float]:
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
        return {"name": self.name, "mode": self.spec.mode, "phi2_last": self._last[0]}
