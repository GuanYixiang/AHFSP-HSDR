# -*- coding: utf-8 -*-
"""Discrete-event decoder for AHFSP-HSDR.

The decoder implements rules R1-R8 of the technical draft and produces a
*feasible* schedule of the MILP (1)-(30) for any sequencing rule.  It is a
decoder, not an exact solver: different rules produce different schedules.

Rules implemented
-----------------
R1  a line is occupied by a piece from its start to the moment the piece is
    admitted to the shared buffer (so blocking lengthens the line interval);
R2  a buffer slot is released when robot *storage starts* (SL), not when it ends;
R3  the automated store is unbounded (assumption H5);
R4  retrieval requires: piece in store, station slot free, kit not complete;
    for U=0 the AGV must also be present at the station (rigid handover);
R5  one AGV, round-trip time t^A; it is back at the station at C^A;
R6  the kit is complete when the d_j-th piece arrives; assembly starts at the
    later of kit completion, predecessor completion and workstation release,
    and consumes the whole kit;
R7  one workstation per (family, FA line); precedence is a chain;
R8  lookahead is not part of the decoder (read-only).
"""
import heapq

_UB_CACHE = {}


class Decoder:
    def __init__(self, inst, alpha=0.5, rule="slack", beta=1.0, prio=None, seed=0,
                 pick="slack", pol=None, key=None):
        self.inst = inst
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rule = rule
        self.pol = pol
        self.key = key or {}
        self.prio = prio
        self.pick = pick
        self.trace = None
        self.rng = __import__("random").Random(seed)
        self.H = inst.horizon()
        self.win = None
        if rule in ("deadline", "priority") or pol is not None:
            import windows
            hit = getattr(inst, "_win_cache", None)
            if hit is None:
                ub = Decoder(inst, alpha=self.alpha, rule="pull").run()["Cmax"]
                hit = windows.build(inst, ub)
                inst._win_cache = hit
            self.win = hit
        self._init_state()

    # ------------------------------------------------------------------ setup
    def _init_state(self):
        ins = self.inst
        self.P = ins.pieces()
        self.N = len(self.P)
        self.a_of = {p: k for k, p in enumerate(self.P)}

        # order -> final-assembly line
        self.fa_line = {i: i % ins.nf for i in range(ins.n)}

        # line assignment: least-load, order by order
        tau = self._tau()
        load = [0.0] * ins.m
        queues = [[] for _ in range(ins.m)]
        if self.rule == "priority" and self.prio is not None:
            for i in range(ins.n):
                pieces = [(i, 0, j, g) for j in range(ins.k())
                          for g in range(ins.d[i][j])]
                pieces.sort(key=lambda p: (self.prio(p), p))
                for p in pieces:
                    mm = min(range(ins.m), key=lambda x: load[x])
                    queues[mm].append(p)
                    load[mm] += ins.tS[i][p[2]][mm]
        elif self.pol is not None and self.pol.seq is not None:
            for i in range(ins.n):
                pieces = [(i, 0, j, g) for j in range(ins.k())
                          for g in range(ins.d[i][j])]
                pieces.sort(key=lambda p: (self.pol.seq(self, p), p))
                for p in pieces:
                    mm = min(range(ins.m), key=lambda x: load[x])
                    queues[mm].append(p)
                    load[mm] += ins.tS[i][p[2]][mm]
        else:
            order_fams = sorted(range(ins.k()), key=lambda j: -tau[j])
            for i in range(ins.n):
                for j in order_fams:
                    for g in range(ins.d[i][j]):
                        mm = min(range(ins.m), key=lambda x: load[x])
                        queues[mm].append((i, 0, j, g))
                        load[mm] += ins.tS[i][j][mm]
        self.queues = queues
        self.cur = [None] * ins.m
        self.line_status = ["idle"] * ins.m
        self.line_block_time = [0.0] * ins.m
        self.block_total = 0.0          # line-minutes lost to buffer blocking

        self.buffer = []            # list of (CS, piece)
        self.store = []             # list of pieces
        self.slots = []             # pieces on the station slots (kappa>=1)
        self.store_peak = 0
        self.store_area = 0.0
        self.store_events = []          # (t, +-1) occupancy changes, AS/RS
        self.slot_area = 0.0
        self.slot_peak = 0
        self.starve_total = 0.0         # FA workstation-minutes waiting for kit
        self.agv_busy = [0.0] * ins.K
        self._last_t = 0.0
        self.robot_free = 0.0
        self.robot_busy = False
        self.agvs = [0.0] * ins.K
        self.agv_of = {}
        self.reserved = None

        self.T = {p: {} for p in self.P}
        self.m_of = {}
        self.line_side = {(i, h, j): 0 for (i, h, j) in ins.jobs()}
        self.kit_time = {}
        self.SF = {}
        self.CF = {}
        self.ws_free = {(j, f): 0.0 for j in range(ins.k()) for f in range(ins.nf)}
        self.pending = []           # jobs whose kit is complete
        self.closed = set()

        self.eq = []
        self.t = 0.0
        self.events = 0

    def _tau(self):
        ins = self.inst
        tau = [0.0] * ins.k()
        for j in range(ins.k() - 1, -1, -1):
            tau[j] = max(ins.tF[0][j]) * ins.d[0][j] + (tau[j + 1] if j + 1 < ins.k() else 0.0)
        return tau

    # ------------------------------------------------------------------ events
    def _push(self, t, kind, data):
        heapq.heappush(self.eq, (t, len(self.eq), kind, data))

    def run(self, max_events=2000000):
        ins = self.inst
        # start every line
        for mm in range(ins.m):
            self._start_next(mm, 0.0)
        while self.eq and len(self.closed) < len(ins.jobs()):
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

    # ------------------------------------------------------------------ lines
    def _start_next(self, mm, t):
        ins = self.inst
        if not self.queues[mm]:
            self.line_status[mm] = "done"
            self.cur[mm] = None
            return
        p = self.queues[mm].pop(0)
        i, h, j, g = p
        self.cur[mm] = p
        self.line_status[mm] = "busy"
        self.m_of[p] = mm
        self.T[p]["SS"] = t
        self.T[p]["pre_end"] = t + ins.tS[i][j][mm]
        self._push(self.T[p]["pre_end"], "line", (mm, p))

    def _on_line_end(self, data):
        mm, p = data
        t = self.t
        if len(self.buffer) < self.inst.B:
            self._admit(p, mm, t)
        else:
            self.line_status[mm] = "blocked"
            self.line_block_time[mm] = t
            self.cur[mm] = p

    def _admit(self, p, mm, t):
        i, h, j, g = p
        if self.line_status[mm] == "blocked":
            self.block_total += t - self.line_block_time[mm]
        self.T[p]["CS"] = t
        self.buffer.append((t, p))
        self.cur[mm] = None
        self.line_status[mm] = "idle"
        self._start_next(mm, t)

    def _wake_blocked(self, t):
        blocked = [mm for mm in range(self.inst.m) if self.line_status[mm] == "blocked"]
        if not blocked:
            return
        # priority: static family priority (head of chain first), then line index
        tau = self._tau()
        blocked.sort(key=lambda mm: (tau[self.cur[mm][2]], mm))
        for mm in blocked:
            if len(self.buffer) >= self.inst.B:
                break
            p = self.cur[mm]
            self._admit(p, mm, t)

    # ------------------------------------------------------------------ robot
    def _retrieval_candidates(self):
        ins = self.inst
        cands = []
        for p in self.store:
            i, h, j, g = p
            if self.line_side[(i, h, j)] >= ins.d[i][j]:
                continue                      # kit already complete
            if ins.U >= 1 and len(self.slots) >= ins.U:
                continue                      # station occupied
            if ins.U == 0 and min(self.agvs) > self.t + 1e-9:
                continue                      # rigid handover: AGV must be present
            cands.append(p)
        return cands

    def _storage_candidates(self):
        return [p for (_, p) in self.buffer]

    def _deficit(self, p):
        i, h, j, g = p
        return self.inst.d[i][j] - self.line_side[(i, h, j)]

    def _time_to_fill(self):
        """Minutes until the shared buffer is full at the current arrival rate."""
        ins = self.inst
        busy = sum(1 for mm in range(ins.m) if self.line_status[mm] == "busy")
        if busy == 0:
            return float("inf")
        e_ts = 0.0
        n = 0
        for i in range(ins.n):
            for j in range(ins.k()):
                e_ts += ins.d[i][j] * sum(ins.tS[i][j]) / ins.m
                n += ins.d[i][j]
        lam = busy / (e_ts / n)
        free = ins.B - len(self.buffer)
        return free / lam if lam > 0 else float("inf")

    def _schedule_robot(self):
        if self.robot_busy:
            return
        t = self.t
        if t + 1e-9 < self.robot_free:
            return
        ins = self.inst
        tau = self._tau()
        st = self._storage_candidates()
        rt = self._retrieval_candidates()
        if not st and not rt:
            return
        if self.pol is not None:
            return self._policy_step(t, st, rt, tau)
        do_storage = False
        # the retrieval the rule wants, independent of whether storage candidates exist
        slack = None
        if self.rule in ("deadline", "priority") and self.win is not None and rt:
            if self.pick == "tau":
                best = min(rt, key=lambda p: (-tau[p[2]], self.T[p]["CS"], p))
            else:
                best = min(rt, key=lambda p: (self.win["lst_su"][p],
                                              self.T[p]["CS"], p))
            slack = self.win["lst_su"][best] - t
            rt = [best]
        if st and not rt:
            do_storage = True
        elif st and rt:
            if slack is not None:
                ttf = self._time_to_fill()
                if len(self.buffer) >= ins.B:
                    do_storage = True
                else:
                    do_storage = ttf < self.beta * slack
            elif self.rule == "pull":
                # critical kit: one more piece completes the kit
                crit = [p for p in rt if self._deficit(p) == 1]
                if crit and len(self.buffer) < ins.B:
                    do_storage = False
                    rt = crit
                elif len(self.buffer) >= ins.B:
                    do_storage = True
                else:
                    do_storage = len(self.buffer) >= self.alpha * ins.B
            else:
                do_storage = len(self.buffer) >= self.alpha * ins.B
        if do_storage:
            # canonical order: primary key of the rule, then arrival time CS, then index
            if self.rule == "priority" and self.prio is not None:
                st.sort(key=lambda p: (self.prio(p), self.T[p]["CS"], p))
            elif self.rule == "deadline":
                st.sort(key=lambda p: (-tau[p[2]], self.T[p]["CS"], p))
            else:
                st.sort(key=lambda p: (self.T[p]["CS"], p))
            self._do_store(st[0], t)
        else:
            if self.rule == "priority" and self.prio is not None:
                rt.sort(key=lambda p: (self.prio(p), self.T[p]["CS"], p))
            else:
                rt.sort(key=lambda p: (self._deficit(p), tau[p[2]],
                                       self.T[p]["CS"], p))
            self._do_retrieve(rt[0], t)

    # -- primitive robot actions -------------------------------------------
    def _do_store(self, p, t):
        ins = self.inst
        i, h, j, g = p
        self.buffer.remove((self.T[p]["CS"], p))
        self.T[p]["SL"] = t
        self.T[p]["CL"] = t + ins.tL[i][j]
        self.robot_busy = True
        self.robot_free = self.T[p]["CL"]
        if self.trace is not None:
            self.trace.append((t, "L", p))
        self._wake_blocked(t)
        self._push(self.T[p]["CL"], "robot", ("L", p))

    def _do_retrieve(self, p, t):
        ins = self.inst
        i, h, j, g = p
        self.store.remove(p)
        self.store_events.append((t, -1))
        self.T[p]["SU"] = t
        self.T[p]["CU"] = t + ins.tU[i][j]
        self.robot_busy = True
        self.robot_free = self.T[p]["CU"]
        if self.trace is not None:
            self.trace.append((t, "U", p))
        self._push(self.T[p]["CU"], "robot", ("U", p))

    def _policy_step(self, t, st, rt, tau):
        pol = self.pol
        if st and not rt:
            return self._do_store(pol.pick_store(self, st), t)
        if rt and not st:
            return self._do_retrieve(pol.pick_ret(self, rt), t)
        if pol.gate(self, st, rt):
            return self._do_store(pol.pick_store(self, st), t)
        return self._do_retrieve(pol.pick_ret(self, rt), t)

    def _on_robot_end(self, data):
        op, p = data
        i, h, j, g = p
        self.robot_busy = False
        if op == "L":
            self.store.append(p)
            self.store_events.append((self.t, 1))
        else:
            if self.inst.U >= 1:
                self.slots.append(p)
            else:
                self._dispatch_agv(p)

    # ------------------------------------------------------------------ AGV
    def _dispatch_agv(self, p):
        t = self.t
        i, h, j, g = p
        veh = min(range(self.inst.K), key=lambda v: self.agvs[v])
        assert self.agvs[veh] <= t + 1e-9, "no AGV at station"
        self.T[p]["SA"] = t
        self.T[p]["CA"] = t + self.inst.tA[i][j]
        self.agvs[veh] = self.T[p]["CA"]
        sigma = self.T[p]["SU"] if self.inst.U == 0 else t
        self.agv_busy[veh] += self.T[p]["CA"] - sigma
        self.agv_of[p] = veh
        self._push(self.T[p]["CA"], "agv", p)

    def _schedule_agv(self):
        if self.inst.U < 1:
            return
        if not self.slots or min(self.agvs) > self.t + 1e-9:
            return
        p = self.slots.pop(0)
        self._dispatch_agv(p)

    def _on_agv_end(self, p):
        i, h, j, g = p
        self.line_side[(i, h, j)] += 1
        self.kit_time[(i, h, j)] = max(self.kit_time.get((i, h, j), 0.0),
                                       self.T[p]["CA"])
        if self.line_side[(i, h, j)] == self.inst.d[i][j]:
            if (i, h, j) not in self.pending:
                self.pending.append((i, h, j))

    # ------------------------------------------------------------------ FA
    def _try_assembly(self):
        ins = self.inst
        for jb in list(self.pending):
            i, h, j = jb
            if jb in self.closed:
                continue
            if any(self.CF.get((i, h, jp)) is None for jp in ins.Pre[j]):
                continue
            f = self.fa_line[i]
            t0 = max(self.t, self.kit_time[jb], self.ws_free[(j, f)],
                     max([self.CF[(i, h, jp)] for jp in ins.Pre[j]] or [0.0]))
            # material starvation: workstation free but kit not yet complete
            ready_worker = max(self.t, self.ws_free[(j, f)],
                               max([self.CF[(i, h, jp)] for jp in ins.Pre[j]] or [0.0]))
            self.starve_total += max(0.0, self.kit_time[jb] - ready_worker)
            self.SF[jb] = t0
            self.CF[jb] = t0 + ins.d[i][j] * ins.tF[i][j][f]
            self.ws_free[(j, f)] = self.CF[jb]
            self.closed.add(jb)
            self.pending.remove(jb)
            self.line_side[jb] = 0
            self._push(self.CF[jb], "assy", jb)

    def _on_assy_end(self, jb):
        pass

    def _check_deadlock(self):
        if not self.eq:
            missing = [jb for jb in self.inst.jobs() if jb not in self.closed]
            if missing:
                raise RuntimeError("deadlock: %d jobs unfinished" % len(missing))

    # ------------------------------------------------------------------ output
    def _schedule(self):
        out = {"Cmax": 0.0, "m": dict(self.m_of), "f": dict(self.fa_line),
               "SF": dict(self.SF), "CF": dict(self.CF)}
        for p in self.P:
            d = self.T[p]
            out[p] = {k: float(d.get(k, 0.0)) for k in
                      ("SS", "CS", "SL", "CL", "SU", "CU", "SA", "CA")}
        out["Cmax"] = max(self.CF.values()) if self.CF else 0.0
        out["store_peak"] = self.store_peak
        out["agv"] = dict(self.agv_of)
        out["store_mean"] = self.store_area / max(1e-9, out["Cmax"])
        out.update(self._metrics(out))
        return out

    def _metrics(self, out):
        ins = self.inst
        P = self.P
        cm = max(1e-9, out["Cmax"])
        # ---- AS/RS occupancy trajectory (time weighted) ----
        ev = sorted(self.store_events)
        lvl, last, area = 0, 0.0, 0.0
        seg = []
        for (t, dl) in ev:
            if t > last:
                seg.append((lvl, t - last))
                area += lvl * (t - last)
            lvl += dl
            last = t
        if cm > last:
            seg.append((lvl, cm - last))
        tot = sum(d for _, d in seg) or 1.0

        def tq(q):
            acc = 0.0
            for lv, d in sorted(seg):
                acc += d
                if acc >= q * tot:
                    return lv
            return max([lv for lv, _ in seg] or [0])

        busy_s = sum(ins.tS[p[0]][p[2]][0] for p in P)
        busy_r = sum(ins.tL[p[0]][p[2]] + ins.tU[p[0]][p[2]] for p in P)
        busy_f = sum(ins.d[i][j] * ins.tF[i][j][out["f"][i]]
                     for (i, h, j) in ins.jobs())
        # station occupancy [CU, SA]
        busy_k = sum(out[p]["SA"] - out[p]["CU"] for p in P)
        turn = [out[p]["SU"] - out[p]["CL"] for p in P]
        return dict(
            block=self.block_total,
            starve=self.starve_total,
            util_line=busy_s / (ins.m * cm),
            util_robot=busy_r / cm,
            # k families x nf lines = k*nf assembly workstations (see ws_free)
            util_fa=busy_f / (ins.k() * ins.nf * cm),
            util_station=busy_k / cm,
            util_agv=sum(self.agv_busy) / (ins.K * cm),
            util_agv_max=max(self.agv_busy) / cm if ins.K else 0.0,
            agv_trips=len(P),
            store_p95=float(tq(0.95)),
            store_p99=float(tq(0.99)),
            store_area=area,
            slot_peak=self.slot_peak,
            slot_mean=self.slot_area / cm,
            turnover=sum(turn) / max(1, len(turn)),
            turnover_max=max(turn) if turn else 0.0,
            flow_time=cm,
            throughput=len(P) / cm,
        )
