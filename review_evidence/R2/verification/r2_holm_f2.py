#!/usr/bin/env python3
"""Re-analysis of saved arrays (R2 revision): unadjusted Wilcoxon p for M4 A-typed vs B in the six cells,
and Holm adjustment over the family F2 (size 6). Usage: python r2_holm_f2.py --arrays <repo>/evidence/arrays [--out f.json]"""
import argparse, json, os, numpy as np
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument('--arrays', required=True); ap.add_argument('--out'); a = ap.parse_args()
cells = ['cic_RF', 'cic_XGB', 'cic_HGB', 'unsw_RF', 'unsw_XGB', 'unsw_HGB']; P = {}
for c in cells:
    A = np.load(os.path.join(a.arrays, 'confirmatory', f'{c}_A_typed_seed10.npz'), allow_pickle=True)
    B = np.load(os.path.join(a.arrays, 'B_corrected', f'{c}_B_seed10.npz'), allow_pickle=True)
    pos = {int(k): i for i, k in enumerate(B['test_idx'])}; o = np.array([pos[int(k)] for k in A['test_idx']])
    m = ((A['p_benign'] > 0.5) & A['returned']) & ((B['p_benign'][o] > 0.5) & B['returned'][o])
    dA = A['d_pct'][m]; dB = B['d_pct'][o][m]; nz = dB != dA
    P[c] = {'n_pairs': int(m.sum()), 'p_unadjusted': float(stats.wilcoxon(dB[nz], dA[nz], zero_method='wilcox').pvalue)}
order = sorted(cells, key=lambda c: P[c]['p_unadjusted']); run = 0.0
for i, c in enumerate(order):
    run = max(run, min(1.0, (6 - i) * P[c]['p_unadjusted'])); P[c]['p_holm_F2'] = run
print(json.dumps(P, indent=1))
if a.out: json.dump(P, open(a.out, 'w'), indent=1)
