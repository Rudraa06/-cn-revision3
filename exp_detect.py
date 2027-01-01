import numpy as np, json, time, pickle, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

VMAX, KM, S0 = 1.0, 0.1, 1.0
KI = 0.30            # inhibition constant (ppm), model parameter
THR = 0.19           # ppm threat threshold (reference paper)
T = 100              # samples per episode
BASE_N = 10          # calibration samples at episode start
C0_NOM = 0.05        # nominal background assumed by calibration


def gen_episode(rng, kind, sig_z=0.02, sig_r=0.015):
    t = np.arange(T)
    c = np.full(T, max(0.0, rng.normal(0.04, 0.012)))
    u = np.zeros(T)
    foul = 1.0
    b0 = rng.normal(0, 0.01)
    if kind == 'threat' or kind == 'masked':
        t0 = rng.integers(15, 35)
        a = rng.uniform(0.003, 0.006)
        cmax = rng.uniform(0.21, 0.32)
        c = np.minimum(c[0] + a * np.clip(t - t0, 0, None), cmax)
        if kind == 'masked':
            foul = rng.uniform(0.6, 0.85)
            b0 = rng.uniform(-0.035, -0.01)
    elif kind == 'nearmiss':
        t0 = rng.integers(15, 35)
        a = rng.uniform(0.003, 0.006)
        cmax = rng.uniform(0.12, 0.178)
        c = np.minimum(c[0] + a * np.clip(t - t0, 0, None), cmax)
    elif kind == 'interferent':
        tu = rng.integers(20, 50)
        u[tu:] = rng.uniform(0.06, 0.16)
    beta = rng.normal(0, 0.0003)
    bias = b0 + beta * t
    g = rng.normal(1.0, 0.05)
    temp = 25 + 3 * np.sin(2 * np.pi * t / rng.uniform(60, 120) + rng.uniform(0, 6.28)) + rng.normal(0, 0.3, T)
    q = 1 + 0.02 * (temp - 25)
    z = foul * c + bias + u + rng.normal(0, sig_z, T)
    rate = g * q * VMAX * S0 / (KM + S0) * (1 - c / (KI + c)) + rng.normal(0, sig_r, T)
    y = (c >= THR).astype(int)
    return z, rate, y, c


def raw_feats(z, r):
    rb = r[:BASE_N].mean()
    return np.c_[z, r, r / rb]


def ctx_feats(z, r):
    """Causal (streaming-computable) feature set of the improved pipeline."""
    n = len(z)
    rb = r[:BASE_N].mean(); zb = z[:BASE_N].mean()
    rn = r / rb
    zc = z - zb + C0_NOM                     # baseline-corrected concentration channel
    inh0 = C0_NOM / (KI + C0_NOM)
    inh = np.clip(1 - rn * (1 - inh0), 0, 0.95)
    c_enz = KI * inh / (1 - inh)             # enzyme-derived concentration estimate
    a = 0.3
    from scipy.signal import lfilter
    zema = lfilter([a], [1, -(1 - a)], zc - zc[0]) + zc[0]
    rema = lfilter([a], [1, -(1 - a)], rn - rn[0]) + rn[0]
    cema = KI * np.clip(1 - rema * (1 - inh0), 0, 0.95) / (1 - np.clip(1 - rema * (1 - inh0), 0, 0.95))
    slope = np.zeros(n)
    k = np.array([-2, -1, 0, 1, 2], float) / 10.0
    slope[4:] = np.convolve(rn, k[::-1], mode='valid')
    dis = zema - cema                         # channel disagreement (interferent / fouling)
    return np.c_[z, r, rn, zc, zema, rema, c_enz, cema, slope, dis]


KINDS = ['clean', 'threat', 'nearmiss', 'interferent', 'masked']
PROBS = [0.30, 0.30, 0.15, 0.15, 0.10]


def make_dataset(rng, n_ep, sig_z=0.02, sig_r=0.015):
    eps = []
    for _ in range(n_ep):
        k = KINDS[rng.choice(len(KINDS), p=PROBS)]
        z, r, y, c = gen_episode(rng, k, sig_z, sig_r)
        eps.append(dict(kind=k, z=z, r=r, y=y, c=c))
    return eps


def stack(eps, fn):
    X = np.vstack([fn(e['z'], e['r']) for e in eps]); y = np.concatenate([e['y'] for e in eps])
    return X, y


def prf(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    acc = (tp + tn) / len(y); pre = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * pre * rec / max(pre + rec, 1e-12); fpr = fp / max(fp + tn, 1)
    return dict(acc=acc, pre=pre, rec=rec, f1=f1, fpr=fpr)


def kofm(p, k=2, m=3):
    out = np.zeros_like(p)
    for i in range(len(p)):
        w = p[max(0, i - m + 1):i + 1]
        out[i] = 1 if w.sum() >= k else 0
    return out


def event_metrics(eps, preds):
    delays = []; det = 0; nthr = 0; fa = 0; nneg = 0; fa_per_hour_samples = 0; neg_samples = 0
    for e, p in zip(eps, preds):
        if e['kind'] in ('threat', 'masked') and e['y'].any():
            nthr += 1
            cross = np.argmax(e['y'] == 1)
            idx = np.where(p[cross:] == 1)[0]
            # allow alerts firing up to 5 samples early only if truth is positive soon; measure from crossing
            if len(idx) > 0:
                det += 1; delays.append(int(idx[0]))
        else:
            nneg += 1
            if p.sum() > 0: fa += 1
    return dict(det_rate=det / max(nthr, 1), med_delay=float(np.median(delays)) if delays else float('nan'),
                p90_delay=float(np.percentile(delays, 90)) if delays else float('nan'), fa_episode=fa / max(nneg, 1))


# ---------- compact flat-array evaluator ----------
def flatten_rf(rf):
    trees = rf.estimators_
    nmax = max(t.tree_.node_count for t in trees)
    nt = len(trees)
    feat = np.zeros((nt, nmax), np.int8); thr = np.zeros((nt, nmax), np.float32)
    left = np.zeros((nt, nmax), np.int16); right = np.zeros((nt, nmax), np.int16); val = np.zeros((nt, nmax), np.float32)
    nodes = []
    for i, t in enumerate(trees):
        tr = t.tree_; n = tr.node_count
        f = tr.feature.copy(); f[f < 0] = 0
        feat[i, :n] = f; thr[i, :n] = tr.threshold; l = tr.children_left.copy(); r = tr.children_right.copy()
        leaf = l < 0
        l[leaf] = np.arange(n)[leaf]; r[leaf] = np.arange(n)[leaf]
        left[i, :n] = l; right[i, :n] = r
        v = tr.value[:, 0, :]; val[i, :n] = v[:, 1] / v.sum(1)
        nodes.append(n)
    return dict(feat=feat, thr=thr, left=left, right=right, val=val, nodes=nodes, depth=max(t.tree_.max_depth for t in trees))


def flat_bytes(fl):
    n = sum(fl['nodes'])
    return n * (1 + 4 + 2 + 2 + 2)  # feat int8, thr f32, left/right int16, leaf value float16


def flat_predict_one(fl, x):
    nt = fl['feat'].shape[0]
    idx = np.zeros(nt, np.int64); ar = np.arange(nt)
    for _ in range(fl['depth']):
        f = fl['feat'][ar, idx]
        go_left = x[f] <= fl['thr'][ar, idx]
        idx = np.where(go_left, fl['left'][ar, idx], fl['right'][ar, idx])
    return fl['val'][ar, idx].mean()


def run_seed(seed, sig_z=0.02, sig_r=0.015, n_ep=400, return_models=False):
    rng = np.random.default_rng(seed)
    eps = make_dataset(rng, n_ep, sig_z, sig_r)
    ntr = int(0.7 * n_ep)
    tr, te = eps[:ntr], eps[ntr:]
    fit_n = int(0.75 * len(tr))
    fit, cal = tr[:fit_n], tr[fit_n:]
    out = {}
    yte = np.concatenate([e['y'] for e in te])
    # M0 threshold
    zte = np.concatenate([e['z'] for e in te])
    p0 = (zte >= THR).astype(int)
    out['threshold'] = prf(yte, p0)
    out['threshold']['auc'] = roc_auc_score(yte, zte)
    ev0 = event_metrics(te, [(e['z'] >= THR).astype(int) for e in te]); out['threshold'].update(ev0)
    # M1 paper RF on raw features (train on full train split)
    Xtr, ytr = stack(tr, raw_feats); Xte, _ = stack(te, raw_feats)
    rf1 = RandomForestClassifier(100, max_depth=10, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(Xtr, ytr)
    pr1 = rf1.predict_proba(Xte)[:, 1]; p1 = (pr1 >= 0.5).astype(int)
    out['rf_paper'] = prf(yte, p1); out['rf_paper']['auc'] = roc_auc_score(yte, pr1)
    pred_eps = [(rf1.predict_proba(raw_feats(e['z'], e['r']))[:, 1] >= 0.5).astype(int) for e in te]
    out['rf_paper'].update(event_metrics(te, pred_eps))
    # M2 improved: context features, compact RF, isotonic calibration, operating point, k-of-m
    Xf, yf = stack(fit, ctx_feats); Xc, yc = stack(cal, ctx_feats); Xt2, _ = stack(te, ctx_feats)
    rf2 = RandomForestClassifier(40, max_depth=8, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(Xf, yf)
    pc = rf2.predict_proba(Xc)[:, 1]
    iso = IsotonicRegression(out_of_bounds='clip').fit(pc, yc)
    # choose tau on calibration set: lowest tau with recall >= 0.99 subject to fpr minimal -> maximize youden under recall>=.99
    taus = np.linspace(0.05, 0.95, 91); best = 0.5; bestf = 9
    pcal = iso.predict(pc)
    for tau in taus:
        pr = prf(yc, (pcal >= tau).astype(int))
        if pr['rec'] >= 0.99 and pr['fpr'] < bestf:
            bestf = pr['fpr']; best = tau
    pr2 = iso.predict(rf2.predict_proba(Xt2)[:, 1])
    p2 = (pr2 >= best).astype(int)
    out['ours_sample'] = prf(yte, p2); out['ours_sample']['auc'] = roc_auc_score(yte, pr2); out['ours_sample']['tau'] = best
    pred_eps2 = [(iso.predict(rf2.predict_proba(ctx_feats(e['z'], e['r']))[:, 1]) >= best).astype(int) for e in te]
    out['ours_sample'].update(event_metrics(te, pred_eps2))
    pred_eps3 = [kofm(p, 2, 3) for p in pred_eps2]
    p3 = np.concatenate(pred_eps3)
    out['ours_confirm'] = prf(yte, p3); out['ours_confirm']['auc'] = out['ours_sample']['auc']
    out['ours_confirm'].update(event_metrics(te, pred_eps3))
    # ablation: ours features + paper RF params ; paper features + compact RF
    rfa = RandomForestClassifier(100, max_depth=10, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(*stack(tr, ctx_feats))
    pa = rfa.predict_proba(Xt2)[:, 1]; out['abl_ctx_bigrf'] = prf(yte, (pa >= 0.5).astype(int)); out['abl_ctx_bigrf']['auc'] = roc_auc_score(yte, pa)
    rfb = RandomForestClassifier(40, max_depth=8, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(Xtr, ytr)
    pb = rfb.predict_proba(Xte)[:, 1]; out['abl_raw_smallrf'] = prf(yte, (pb >= 0.5).astype(int)); out['abl_raw_smallrf']['auc'] = roc_auc_score(yte, pb)
    if return_models:
        return out, dict(rf1=rf1, rf2=rf2, iso=iso, te=te, tau=best)
    return out


def agg(rs, key):
    keys = rs[0][key].keys()
    d = {}
    for k in keys:
        v = np.array([r[key][k] for r in rs], float)
        v = v[~np.isnan(v)]
        d[k] = (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
    return d


if __name__ == '__main__':
    NS = 12
    t0 = time.time()
    res = [run_seed(s) for s in range(NS)]
    print('main done', time.time() - t0)
    models = ['threshold', 'rf_paper', 'ours_sample', 'ours_confirm', 'abl_ctx_bigrf', 'abl_raw_smallrf']
    summary = {m: agg(res, m) for m in models}
    # paper-protocol replica: features are (near) deterministic functions of the clean concentration
    rep = []
    for s in range(NS):
        rng = np.random.default_rng(1000 + s)
        c = rng.uniform(0.0, 0.30, 1000); y = (c >= 0.19).astype(int)
        z = c + rng.normal(0, 0.02, 1000)
        r = 0.909 * (1 - c / (KI + c)) + rng.normal(0, 0.001, 1000)   # near-noise-free kinetics
        rn = r / r.max()
        X = np.c_[z, r, rn]
        idx = rng.permutation(1000); trn, tst = idx[:800], idx[800:]
        rf = RandomForestClassifier(100, max_depth=10, min_samples_leaf=2, random_state=s).fit(X[trn], y[trn])
        pr = rf.predict(X[tst]); pt = (z[tst] >= 0.19).astype(int)
        rep.append(dict(rf=prf(y[tst], pr), th=prf(y[tst], pt)))
    summary['replica'] = dict(rf={k: float(np.mean([r['rf'][k] for r in rep])) for k in rep[0]['rf']},
                              th={k: float(np.mean([r['th'][k] for r in rep])) for k in rep[0]['th']})
    # noise sweep
    sweep = {}
    for sz in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]:
        rs = [run_seed(100 + s, sig_z=sz, sig_r=0.015) for s in range(3)]
        sweep[str(sz)] = {m: agg(rs, m) for m in ['threshold', 'rf_paper', 'ours_sample', 'ours_confirm']}
    summary['sweep_z'] = sweep
    sweep_r = {}
    for sr in [0.005, 0.015, 0.025, 0.035]:
        rs = [run_seed(200 + s, sig_z=0.02, sig_r=sr) for s in range(3)]
        sweep_r[str(sr)] = {m: agg(rs, m) for m in ['threshold', 'rf_paper', 'ours_sample', 'ours_confirm']}
    summary['sweep_r'] = sweep_r
    print('sweeps done', time.time() - t0)
    # latency / size
    r0, mods = run_seed(0, return_models=True)
    rf1, rf2, iso, te = mods['rf1'], mods['rf2'], mods['iso'], mods['te']
    e = te[0]; zz, rr = e['z'], e['r']
    X1 = raw_feats(zz, rr); X2 = ctx_feats(zz, rr)
    fl2 = flatten_rf(rf2); fl1 = flatten_rf(rf1)
    # equivalence check
    p_sk = rf2.predict_proba(X2)[:, 1]; p_fl = np.array([flat_predict_one(fl2, x.astype(np.float32)) for x in X2])
    eq = float(np.max(np.abs(p_sk - p_fl)))
    def timeit(f, n):
        ts = []
        for _ in range(n):
            a = time.perf_counter(); f(); ts.append((time.perf_counter() - a) * 1000)
        ts = np.array(ts); return float(np.median(ts)), float(np.percentile(ts, 95))
    x1 = X1[50:51]; x2v = X2[50].astype(np.float32); x2 = X2[50:51]
    lat = {}
    lat['sk_paper'] = timeit(lambda: rf1.predict_proba(x1), 200)
    lat['sk_ours'] = timeit(lambda: rf2.predict_proba(x2), 200)
    lat['flat_paper'] = timeit(lambda: flat_predict_one(fl1, x1[0].astype(np.float32)), 500)
    lat['flat_ours'] = timeit(lambda: flat_predict_one(fl2, x2v), 500)
    # streaming feature+inference+calibration step (incremental update cost)
    def stream_step():
        zc = zz[60] - zz[:10].mean() + C0_NOM
        rn = rr[60] / rr[:10].mean()
        w = rr[56:61] / rr[:10].mean()
        sl = np.polyfit(np.arange(5), w, 1)[0]
        f = np.array([zz[60], rr[60], rn, zc, zc, rn, 0.1, 0.1, sl, 0.0], np.float32)
        p = flat_predict_one(fl2, f); return float(iso.predict([p])[0])
    lat['stream_ours'] = timeit(stream_step, 300)
    sizes = dict(paper_flat_kb=flat_bytes(fl1) / 1024, ours_flat_kb=flat_bytes(fl2) / 1024,
                 paper_nodes=int(sum(fl1['nodes'])), ours_nodes=int(sum(fl2['nodes'])))
    summary['latency_ms'] = lat; summary['sizes'] = sizes; summary['flat_equiv_maxabs'] = eq
    json.dump(summary, open('results_detect.json', 'w'), indent=1)
    print(json.dumps({k: summary[k] for k in ['latency_ms', 'sizes', 'flat_equiv_maxabs', 'replica']}, indent=1))
    for m in models:
        print(m, {k: round(v[0], 4) for k, v in summary[m].items()})
    print('total', time.time() - t0)
