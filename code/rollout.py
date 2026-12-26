# -*- coding: utf-8 -*-
"""One-step rollout over the robot's store/retrieve arbitration.

The decision that the six official rules hold fixed is the *gate*: when the
robot is free and both a storage and a retrieval are feasible, do we push a
piece into the store or pull one out for the AGV?  This module replaces the
static threshold by a one-step lookahead:

    for each feasible action a in {store(p_s), retrieve(p_r)}:
        clone the simulator state, apply a, replay the rest of the horizon
        with the *base* policy, read Cmax
    commit the action with the smaller Cmax.

The base policy is the strongest fixed rule of the study (MWKR sequencing,
0.5*B threshold gate, deficit-first retrieval).  Because the base action is
one of the two candidates, a rollout decision can only lose through the
tie-break, never through the candidate set.
"""
import heapq
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# keep the script folder first, then the two places the modules live in the
# working tree (the bundle ships them next to this file)
for _c in (os.path.join(HERE, "..", "1128\u9636\u6bb5\u6027\u7ed3\u679c", "04_\u5b9e\u9a8c\u4ee3\u7801"),
           os.path.join(HERE, "..", "_rebuild")):
    if os.path.isdir(_c) and os.path.abspath(_c) not in sys.path:
        sys.path.append(os.path.abspath(_c))

from des import Decoder                     # noqa: E402


class RDDecoder(Decoder):
    """Decoder whose gate is a one-step rollout; depth 0 falls back to base."""

    def __init__(self, inst, pol, depth=1, trace=False, **kw):
        super().__init__(inst, pol=pol, **kw)
        self.depth = depth
        self.n_roll = 0
        self.n_decision = 0
        self.wall_roll = 0.0
        self.trace_dec = [] if trace else None

    # ---------------------------------------------------------------- cloning
    _DICTS = ("m_of", "line_side", "kit_time", "agv_of", "SF", "CF", "ws_free")
    _LISTS = ("cur", "line_status", "line_block_time", "buffer", "store", "slots",
              "store_events", "agv_busy", "agvs", "pending")

    def _clone(self):
        c = object.__new__(RDDecoder)
        c.__dict__.update(self.__dict__)
        c.T = {p: dict(v) for p, v in self.T.items()}
        for a in self._DICTS:
            setattr(c, a, dict(getattr(self, a)))
        for a in self._LISTS:
            setattr(c, a, list(getattr(self, a)))
        c.queues = [list(q) for q in self.queues]
        c.closed = set(self.closed)
        c.eq = list(self.eq)
        c.depth = 0
        c.trace_dec = None
        c.n_roll = self.n_roll
        return c

    # ---------------------------------------------------------------- resume
    def resume(self, max_events=4000000):
        while self.eq and len(self.closed) < len(self.inst.jobs()):
            t, _, kind, data = heapq.heappop(self.eq)
            self.t = t
            self.events += 1
            if len(self.store) > self.store_peak:
                self.store_peak = len(self.store)
            self.store_area += len(self.store) * (t - self._last_t)
            self.slot_area += len(self.slots) * (t - self._last_t)
            if len(self.slots) > self.slot_peak:
                self.slot_peak = len(self.slots)
            self._last_t = t
            if self.events > max_events:
                raise RuntimeError("event limit exceeded")
            if kind == "line":
                self._on_line_end(data)
            elif kind == "robot":
                self._on_robot_end(data)
            elif kind == "agv":
                self._on_agv_end(data)
            elif kind == "assy":
                self._on_assy_end(data)
            self._try_assembly()
            self._schedule_agv()
            self._schedule_robot()
            self._check_deadlock()
        return self._schedule()

    # ---------------------------------------------------------------- rollout
    def _policy_step(self, t, st, rt, tau):
        pol = self.pol
        if self.depth <= 0 or not st or not rt:
            return super()._policy_step(t, st, rt, tau)

        import time
        acts = [("S", pol.pick_store(self, st)), ("U", pol.pick_ret(self, rt))]
        self.n_decision += 1
        best = None
        for kind, p in acts:
            c = self._clone()
            t0 = time.perf_counter()
            if kind == "S":
                c._do_store(p, t)
            else:
                c._do_retrieve(p, t)
            cm = c.resume()["Cmax"]
            self.wall_roll += time.perf_counter() - t0
            self.n_roll += 1
            if best is None or cm < best[0] - 1e-12:
                best = (cm, kind, p)
        _, kind, p = best
        if self.trace_dec is not None:
            self.trace_dec.append((t, kind, p))
        if kind == "S":
            return self._do_store(p, t)
        return self._do_retrieve(p, t)
