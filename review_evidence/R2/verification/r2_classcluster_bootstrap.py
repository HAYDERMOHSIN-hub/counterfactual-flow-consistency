"""R2-revision verification (executed 2026-12-03; not a historical log).
Recomputes the attack-class cluster bootstrap of M2 (A-typed, seed 10) from saved arrays.
Estimand: pooled M2 = sum(violating converted)/sum(converted) over the 1,000 drawn cases.
Resampling unit: attack class (clusters = classes), classes drawn with replacement from the
classes present; ALL cases of a drawn class enter the resample (so cluster weights are the
realised class sizes of the equal-allocation draw, and class composition VARIES across resamples).
Percentile 95% interval; 2,000 resamples, seed 20261102. Also reports class sizes."""
import sys, os, json, numpy as np
sys.path.insert(0, sys.argv[1]); import expcommon as E
RAW = sys.argv[2]; NB = 2000; SEED = 20261102; out = {}
for ds, dets in (('cic', ('RF','XGB','HGB')), ('unsw', ('RF','XGB','HGB'))):
    for det in dets:
        z = np.load(f"{RAW}/{ds}_{det}_A_typed_seed10.npz", allow_pickle=True)
        el, cls2, ec, c2 = E.cols_for(z, ds)
        conv = (z['p_benign'] > 0.5) & z['returned']
        v = z['viol'][:, c2].any(1) if len(c2) else np.zeros(len(conv), bool)
        num = conv & v; cls = np.array([str(c) for c in z['cls']])
        u = sorted(set(cls)); idx = {c: np.where(cls == c)[0] for c in u}
        rng = np.random.default_rng(SEED); b = []
        for _ in range(NB):
            sel = np.concatenate([idx[c] for c in rng.choice(u, size=len(u), replace=True)])
            if conv[sel].sum(): b.append(num[sel].sum() / conv[sel].sum())
        lo, hi = np.percentile(b, [2.5, 97.5])
        out[f"{ds}_{det}"] = {'M2': round(float(num.sum()/conv.sum()),3), 'n_classes': len(u),
            'class_sizes': {c: int(len(idx[c])) for c in u}, 'class_cluster_ci': [round(float(lo),3), round(float(hi),3)],
            'n_boot': NB, 'seed': SEED}
out['_label'] = 'R2-revision verification, executed 2026-12-03'
json.dump(out, open('r2_classcluster_bootstrap.json','w'), indent=1)
for k,v in out.items():
    if k[0]!='_': print(k, v['M2'], v['n_classes'], v['class_cluster_ci'], v['class_sizes'])
