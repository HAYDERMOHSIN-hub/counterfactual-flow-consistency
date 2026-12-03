#!/usr/bin/env python3
"""R2-revision verification (re-analysis of SAVED arrays; not a historical run log).
Paired effect size for the M4 percentile distance, A-typed (confirmatory array) vs arm B
(corrected array), for one dataset-detector cell.

Usage (from any working directory):
  python r2_effect_size.py --arrays <repo>/evidence/arrays --cell unsw_HGB [--out out.json] [--n-boot 10000] [--seed 20261203]
  <repo> = root of a clone of commit 2fa27600fd7c7df52180532dff4a2aedc240c5ff.  --cell is one of
  cic_RF cic_XGB cic_HGB unsw_RF unsw_XGB unsw_HGB.

Sign convention: Delta_i = d_pct(B)_i - d_pct(A-typed)_i ; negative => B closer.
Effect size: matched-pairs rank-biserial r = (R+ - R-)/(R+ + R-) over NON-ZERO pairs
(zeros dropped, as in scipy wilcoxon zero_method='wilcox'); r > 0 => B farther.
Uncertainty: paired percentile bootstrap over case-pairs (pairing preserved).
Pair identity: before any subtraction the script checks that both arrays carry unique test_idx keys,
aligns B to A by test_idx (not by position), and asserts identical class labels and original feature
vectors x0 per key. Pair set = (p_benign > 0.5) & returned in BOTH arms; exclusions are reported."""
import argparse, json, os, datetime, numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--arrays', required=True, help='<repo>/evidence/arrays')
ap.add_argument('--cell', default='unsw_HGB')
ap.add_argument('--out', default=None)
ap.add_argument('--n-boot', type=int, default=10000)
ap.add_argument('--seed', type=int, default=20261203)
a = ap.parse_args()
ds, det = a.cell.split('_')
A = np.load(os.path.join(a.arrays, 'confirmatory', f'{a.cell}_A_typed_seed10.npz'), allow_pickle=True)
B = np.load(os.path.join(a.arrays, 'B_corrected', f'{a.cell}_B_seed10.npz'), allow_pickle=True)

# ---- identity / ordering checks --------------------------------------------------------------
kA, kB = A['test_idx'], B['test_idx']
assert len(set(kA.tolist())) == len(kA) and len(set(kB.tolist())) == len(kB), 'test_idx not unique'
assert set(kA.tolist()) == set(kB.tolist()), 'arms cover different cases'
same_order = bool(np.array_equal(kA, kB))
posB = {int(k): i for i, k in enumerate(kB)}
ordB = np.array([posB[int(k)] for k in kA])            # index into B for each A row
assert np.array_equal(A['cls'], B['cls'][ordB]), 'class labels differ for the same key'
assert np.array_equal(A['x0'], B['x0'][ordB]), 'original flows differ for the same key'
for k in ('d_pct', 'p_benign'):
    assert np.isfinite(A[k]).all() and np.isfinite(B[k]).all(), f'non-finite {k}'

convA = (A['p_benign'] > 0.5) & A['returned']
convB = (B['p_benign'][ordB] > 0.5) & B['returned'][ordB]
m = convA & convB
dA = A['d_pct'][m].astype(float); dB = B['d_pct'][ordB][m].astype(float)
diff = dB - dA

def rank_biserial(d):
    nz = d != 0
    if not nz.any(): return 0.0
    r = stats.rankdata(np.abs(d[nz])); Rp = r[d[nz] > 0].sum(); Rn = r[d[nz] < 0].sum()
    return float((Rp - Rn) / (Rp + Rn))

nz = diff != 0
w = stats.wilcoxon(dB[nz], dA[nz], zero_method='wilcox', alternative='two-sided')
rng = np.random.default_rng(a.seed); n = len(diff)
rbs = np.empty(a.n_boot); meds = np.empty(a.n_boot)
for b in range(a.n_boot):
    d = diff[rng.integers(0, n, n)]; rbs[b] = rank_biserial(d); meds[b] = np.median(d)
out = {
 'cell': a.cell, 'arms': 'A_typed (confirmatory) vs B (corrected)', 'metric': 'M4 percentile distance d_pct',
 'sign_convention': 'Delta = d_pct(B) - d_pct(A_typed); negative => B closer',
 'pairing': {'key': 'test_idx', 'rows_in_same_order': same_order, 'n_cases': int(len(kA)), 'unique_keys': True,
             'cls_and_x0_identical_per_key': True,
             'excluded_A_not_converted_or_not_returned': int((~convA).sum()),
             'excluded_B_not_converted_or_not_returned': int((~convB).sum()),
             'n_pairs_analysed': int(n)},
 'n_B_closer': int((diff < 0).sum()), 'n_B_farther': int((diff > 0).sum()), 'n_equal': int((diff == 0).sum()),
 'n_nonzero_pairs': int(nz.sum()),
 'marginal_median_A_typed': round(float(np.median(dA)), 5), 'marginal_median_B': round(float(np.median(dB)), 5),
 'difference_of_marginal_medians_B_minus_A': round(float(np.median(dB) - np.median(dA)), 5),
 'median_of_paired_differences': round(float(np.median(diff)), 5),
 'median_of_paired_differences_CI95': [round(float(np.percentile(meds, 2.5)), 5), round(float(np.percentile(meds, 97.5)), 5)],
 'rank_biserial_B_minus_A': round(rank_biserial(diff), 3),
 'rank_biserial_CI95_paired_bootstrap': [round(float(np.percentile(rbs, 2.5)), 3), round(float(np.percentile(rbs, 97.5)), 3)],
 'wilcoxon_p_two_sided_UNADJUSTED': float(w.pvalue),
 'bootstrap': {'n_boot': a.n_boot, 'seed': a.seed, 'method': 'paired percentile bootstrap over case-pairs'},
 'reverified_on': str(datetime.date.today()),
 'note': 'Re-analysis of saved arrays during the R2 revision; the date is the re-verification date, not the date of the original runs. Holm-adjusted p is computed across the six cells (family F2), see r2_holm_f2.py / manuscript Table 4.'}
if a.out:
    json.dump(out, open(a.out, 'w'), indent=1)
print(json.dumps(out, indent=1))
