import numpy as np, json, time, sys, math

DT = 0.1                 # s per tick
N_NODES = 10
N_ACT, N_STB = 5, 2
THETA = 3                # quorum (equal weights)
T_GEN, T_END = 180, 240  # seconds
P_BG = 0.25              # bad->good per tick (mean burst 0.4 s)

# byte model (documented assumptions)
B_TX_BASE = 160          # per-record tx: Hprev32+TS8+D56+SIG64
B_PROP_HDR, B_PROP_PER_REC_BASE = 64, 160
B_SIG = 96
B_UP_HDR, B_UP_REC, B_UP_SIG, B_ACK = 40, 56, 64, 24
B_PROP_IMP_HDR, B_PROP_IMP_REC = 96, 32
B_HB = 16


class Sim:
    def __init__(self, seed, loss, mode='baseline', blackout=None, crash=None, replace=True,
                 retx=True, batch=True, alpha=0.1, dR=0.35, rho=0.5, z=3, H=8, c=20.0):
        self.rng = np.random.default_rng(seed)
        self.L = loss; self.mode = mode
        self.blackout = blackout; self.crash = crash; self.replace = replace
        self.retx = retx if mode == 'improved' else False
        self.batch = batch if mode == 'improved' else False
        self.alpha, self.dR = alpha, dR
        self.rho, self.z, self.H, self.c = rho, z, H, c
        self.cnt = 0
        self.last_swap = -float('inf')
        self.p_gb = P_BG * loss / (1 - loss) if loss > 0 else 0.0
        self.node_bad = self.rng.random(N_NODES) < loss
        self.val_bad = self.rng.random(N_ACT + N_STB) < loss
        self.active = list(range(N_ACT)); self.standby = list(range(N_ACT, N_ACT + N_STB))
        self.R = np.ones(N_ACT + N_STB)
        self.commit_t = {}
        self.gen = {}                 # id -> (node, t, alert)
        self.bytes = 0; self.rounds = 0; self.swaps = []
        self.rounds_started = 0
        self.rid = 0
        self.cache = [[] for _ in range(N_NODES)]     # baseline cache
        self.nbuf = [[] for _ in range(N_NODES)]      # improved node buffer
        self.outbox = [[] for _ in range(N_NODES)]    # improved outbox: dict(seq, recs, next, rto, fails)
        self.probing = [False] * N_NODES; self.next_probe = [0] * N_NODES
        self.seq = [0] * N_NODES; self.seen = [set() for _ in range(N_NODES)]
        self.acks = []                                # (t_arrive, node, seq)
        self.pending = []                             # leader-received, not yet blocked
        self.blocks = []                              # in-flight rounds
        self.phase = self.rng.integers(0, 10, N_NODES)
        self.cum = []

    def step_channels(self):
        r = self.rng.random(N_NODES + N_ACT + N_STB)
        allbad = np.concatenate([self.node_bad, self.val_bad])
        nb = np.where(allbad, r >= P_BG, r < self.p_gb)
        self.node_bad = nb[:N_NODES]; self.val_bad = nb[N_NODES:]

    def in_blackout(self, t):
        return self.blackout is not None and self.blackout[0] <= t * DT < self.blackout[1]

    def node_ok(self, n, t):
        return (not self.in_blackout(t)) and (not self.node_bad[n])

    def val_alive(self, v, t):
        return not (self.crash is not None and v in self.crash[1] and t * DT >= self.crash[0])

    def leader_receive(self, recs, t):
        if self.mode == 'baseline' or not self.batch:
            for r in recs:
                self.blocks.append(dict(recs=[r], start=t + 1, stage=0, tries=0))
        else:
            self.pending.extend(recs)

    def start_round(self, b, t):
        b['down'] = {}; b['act'] = list(self.active)
        for v in b['act']:
            ok = self.val_alive(v, t) and (not self.val_bad[v])
            b['down'][v] = ok
        k = len(b['recs'])
        if self.mode == 'baseline':
            self.bytes += (B_PROP_HDR + B_PROP_PER_REC_BASE * k) * len(self.active)
        else:
            self.bytes += (B_PROP_IMP_HDR + B_PROP_IMP_REC * k) * len(self.active)
        b['stage'] = 1; b['t1'] = t + 1; self.rounds_started += 1

    def finish_round(self, b, t):
        sigs = 0
        for v in b['act']:
            up = b['down'][v] and (not self.val_bad[v])
            if b['down'][v]:
                self.bytes += B_SIG
            if up: sigs += 1
            self.R[v] = (1 - self.alpha) * self.R[v] + self.alpha * (1.0 if up else 0.0)
        if sigs >= THETA:
            for r in b['recs']:
                self.commit_t[r] = t
            b['done'] = True
        else:
            b['stage'] = 0; b['start'] = t + 5; b['tries'] += 1
        if self.replace:
            i = min(self.active, key=lambda v: self.R[v]); j = max(self.standby, key=lambda v: self.R[v])
            if self.mode == 'baseline':
                # fixed-threshold baseline rule (unchanged)
                if self.R[j] - self.R[i] > self.dR:
                    self.active[self.active.index(i)] = j; self.standby[self.standby.index(j)] = i
                    self.swaps.append((t * DT, i, j))
            else:
                # Algorithm 4 / Eq. (4) hysteretic replacement rule
                pj = min(1.0, max(0.0, self.R[j]))
                sigma = math.sqrt(self.alpha * pj * (1.0 - pj) / (2.0 - self.alpha))
                cond = (self.R[i] < self.rho * self.R[j]) and ((self.R[j] - self.R[i]) > self.z * sigma)
                if cond:
                    self.cnt += 1
                else:
                    self.cnt = 0
                if self.cnt >= self.H and (t * DT - self.last_swap) >= self.c:
                    self.active[self.active.index(i)] = j; self.standby[self.standby.index(j)] = i
                    self.swaps.append((t * DT, i, j))
                    self.cnt = 0
                    self.last_swap = t * DT

    def run(self):
        nT = int(T_END / DT)
        for t in range(nT):
            self.step_channels()
            # generation
            if t < int(T_GEN / DT):
                for n in range(N_NODES):
                    if (t - self.phase[n]) % 10 == 0 and t >= self.phase[n]:
                        alert = (n >= 7) and (40 <= t * DT < 100)
                        rid = self.rid; self.rid += 1
                        self.gen[rid] = (n, t, alert)
                        self.on_gen(n, rid, alert, t)
            self.node_tick(t)
            # leader block formation
            if self.mode == 'improved' and self.batch and t % 10 == 0 and self.pending:
                recs = self.pending; self.pending = []
                self.blocks.append(dict(recs=recs, start=t, stage=0, tries=0))
            # standby probes
            if t % 10 == 0 and self.standby:
                for v in self.standby:
                    up = self.val_alive(v, t) and (not self.val_bad[v])
                    self.bytes += 2 * B_HB
                    self.R[v] = (1 - self.alpha) * self.R[v] + self.alpha * (1.0 if up else 0.0)
            # rounds
            for b in self.blocks:
                if b.get('done'): continue
                if b['stage'] == 1 and t >= b['t1']:
                    self.finish_round(b, t)
                elif b['stage'] == 0 and t >= b['start']:
                    self.start_round(b, t)
            self.blocks = [b for b in self.blocks if not b.get('done')]
            if t % 10 == 0:
                self.cum.append(len(self.commit_t))
        return self.metrics()

    def on_gen(self, n, rid, alert, t):
        if self.mode == 'baseline':
            if self.in_blackout(t):
                self.cache[n].append(rid)
            else:
                self.bytes += B_TX_BASE
                if not self.node_bad[n]:
                    self.leader_receive([rid], t)
        else:
            self.nbuf[n].append(rid)
            if alert or len(self.nbuf[n]) >= 2:
                self.flush_node(n, t)

    def flush_node(self, n, t):
        if not self.nbuf[n]: return
        recs = self.nbuf[n]; self.nbuf[n] = []
        self.seq[n] += 1
        self.outbox[n].append(dict(seq=self.seq[n], recs=recs, next=t, rto=6, fails=0))

    def node_tick(self, t):
        if self.mode == 'baseline':
            if (not self.in_blackout(t)):
                for n in range(N_NODES):
                    if self.cache[n]:
                        rid = self.cache[n].pop(0)
                        self.bytes += B_TX_BASE
                        if not self.node_bad[n]:
                            self.leader_receive([rid], t)
            return
        # improved: ACK arrivals
        keep = []
        for (ta, n, seq) in self.acks:
            if ta <= t:
                if self.node_ok(n, t):
                    self.outbox[n] = [b for b in self.outbox[n] if b['seq'] != seq]
                    self.probing[n] = False
                    for b in self.outbox[n]:
                        pass
            else:
                keep.append((ta, n, seq))
        self.acks = keep
        for n in range(N_NODES):
            if self.nbuf[n] and t % 20 == (n * 2) % 20:
                self.flush_node(n, t)
            if not self.retx:
                # single attempt per batch, no ack handling
                for b in list(self.outbox[n]):
                    self.send_batch(n, b, t)
                    self.outbox[n].remove(b)
                continue
            if self.probing[n]:
                if t >= self.next_probe[n]:
                    self.bytes += B_HB
                    self.next_probe[n] = t + 20
                    if self.node_ok(n, t):
                        self.bytes += B_HB   # heartbeat reply
                        # reply reaches node next tick; assume same-state link
                        self.probing[n] = False
                        for b in self.outbox[n]:
                            b['next'] = t + 1; b['rto'] = 6; b['fails'] = 0
                continue
            for b in self.outbox[n]:
                if b['next'] <= t:
                    self.send_batch(n, b, t)
                    b['fails'] += 1
                    b['rto'] = min(b['rto'] * 2, 80)
                    b['next'] = t + b['rto'] + int(self.rng.integers(0, 3))
                    if b['fails'] >= 3:
                        self.probing[n] = True; self.next_probe[n] = t + 20
                        break

    def send_batch(self, n, b, t):
        self.bytes += B_UP_HDR + B_UP_REC * len(b['recs']) + B_UP_SIG
        if self.node_ok(n, t):
            key = b['seq']
            if key not in self.seen[n]:
                self.seen[n].add(key); self.leader_receive(b['recs'], t)
            if self.retx:
                self.bytes += B_ACK
                self.acks.append((t + 1, n, b['seq']))

    def metrics(self):
        ids = list(self.gen.keys()); tot = len(ids)
        com = [r for r in ids if r in self.commit_t]
        lat = np.array([(self.commit_t[r] - self.gen[r][1]) * DT for r in com])
        al = [r for r in ids if self.gen[r][2]]
        alc = [r for r in al if r in self.commit_t]
        allat = np.array([(self.commit_t[r] - self.gen[r][1]) * DT for r in alc]) if alc else np.array([np.nan])
        out = dict(retention=len(com) / tot, alert_commit=len(alc) / max(len(al), 1),
                   alert_p50=float(np.nanpercentile(allat, 50)), alert_p95=float(np.nanpercentile(allat, 95)),
                   lat_p50=float(np.percentile(lat, 50)) if len(lat) else float('nan'),
                   lat_p95=float(np.percentile(lat, 95)) if len(lat) else float('nan'),
                   bytes_per_rec=self.bytes / max(len(com), 1), rounds_per_100=100 * self.rounds_started / max(len(com), 1),
                   swaps=len(self.swaps), n_gen=tot, cum=self.cum)
        # backlog recovery (blackout) : time after blackout end until >=99% of records generated in window committed
        if self.blackout is not None:
            w = [r for r in ids if self.blackout[0] <= self.gen[r][1] * DT < self.blackout[1]]
            ts = sorted([self.commit_t[r] * DT for r in w if r in self.commit_t])
            need = int(np.ceil(0.99 * len(w)))
            out['recovery_s'] = (ts[need - 1] - self.blackout[1]) if len(ts) >= need else float('inf')
            out['window_retention'] = len([r for r in w if r in self.commit_t]) / max(len(w), 1)
        if self.crash is not None:
            tcr = self.crash[0]
            after = [r for r in ids if self.gen[r][1] * DT >= tcr]
            out['post_crash_retention'] = len([r for r in after if r in self.commit_t]) / max(len(after), 1)
            post = [x for x in self.swaps if x[0] >= tcr]
            out['post_crash_swaps'] = len(post)
            if post:
                out['first_swap_s'] = post[0][0] - tcr
        return out


CONFIGS = {
    'baseline': dict(mode='baseline'),
    'retx_only': dict(mode='improved', retx=True, batch=False),
    'batch_only': dict(mode='improved', retx=False, batch=True),
    'improved': dict(mode='improved', retx=True, batch=True),
}


def mean_ci(vals):
    v = np.array(vals, float); v = v[np.isfinite(v)]
    if len(v) == 0: return [float('nan'), 0.0, 0]
    return [float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, int(len(v))]


def agg(runs):
    keys = [k for k in runs[0] if k != 'cum']
    d = {k: mean_ci([r.get(k, np.nan) if r.get(k, np.nan) != float('inf') else np.nan for r in runs]) for k in keys}
    if 'recovery_s' in runs[0]:
        d['recovery_unrecovered'] = sum(1 for r in runs if r['recovery_s'] == float('inf'))
    d['cum_mean'] = list(np.mean([r['cum'] for r in runs], axis=0))
    return d


if __name__ == '__main__':
    NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    out = {}
    t0 = time.time()
    # sweep
    out['sweep'] = {}
    for L in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        out['sweep'][str(L)] = {}
        for name, cfg in CONFIGS.items():
            runs = [Sim(s, L, **cfg).run() for s in range(NS)]
            out['sweep'][str(L)][name] = agg(runs)
        print('loss', L, round(time.time() - t0, 1), {k: round(v['retention'][0], 3) for k, v in out['sweep'][str(L)].items()}, flush=True)
    # blackout
    out['blackout'] = {}
    for name, cfg in CONFIGS.items():
        runs = [Sim(s, 0.2, blackout=(60, 120), **cfg).run() for s in range(NS)]
        out['blackout'][name] = agg(runs)
    print('blackout', round(time.time() - t0, 1), flush=True)
    # crash
    out['crash'] = {}
    for name, cfg, rep in [('static_poa', CONFIGS['improved'], False), ('poa2', CONFIGS['improved'], True),
                           ('baseline_static', CONFIGS['baseline'], False), ('baseline_poa2', CONFIGS['baseline'], True)]:
        runs = [Sim(s, 0.2, crash=(60, [0, 1, 2]), replace=rep, **cfg).run() for s in range(NS)]
        out['crash'][name] = agg(runs)
    # spurious swaps with no crash, per loss
    out['spurious'] = {}
    for L in [0.1, 0.3, 0.5]:
        runs = [Sim(s, L, replace=True, **CONFIGS['improved']).run() for s in range(NS)]
        out['spurious'][str(L)] = mean_ci([r['swaps'] for r in runs])
    print('crash', round(time.time() - t0, 1), flush=True)
    json.dump(out, open('results_ledger.json', 'w'))
    print('done', round(time.time() - t0, 1))

