# review_evidence/R2 — R2-revision verification scripts and outputs (IJIES 20267767)

What this is: scripts and outputs created during the second revision round and added to this repository as an add-only update after commit 2fa27600fd7c7df52180532dff4a2aedc240c5ff (no existing file, release or Zenodo record was changed). The publication date of this update is the date of the Git commit that added this folder (see the repository history); it is not the date of any computation.
Execution dates: the re-verification date recorded in the JSON files (2026-12-03) is when each script was run on the saved arrays; the original confirmatory and R1 runs are not re-dated by it. SHA-256 digests (SHA256SUMS.txt) prove file integrity only, not chronology.
Scope and limits: re-analyses of the SAVED arrays (no detector retrained, no counterfactual regenerated) plus one synthetic loop test. They do not provide full regeneration, and the loop test does not instrument or prove what happened in the original runs. Not in any Zenodo record.

## Requirements
Python 3, numpy, scipy. A clone of this repository at or after commit 2fa27600… (call its root REPO); the arrays and code used are those of that commit. No absolute paths are used.

## Commands (run from ANY working directory; outputs go where --out / the current directory says)
python verification/r2_effect_size.py --arrays REPO/evidence/arrays --cell unsw_HGB --out r2_effect_size_unsw_hgb.json
python verification/r2_holm_f2.py     --arrays REPO/evidence/arrays --out r2_holm_f2.json
python verification/r2_classcluster_bootstrap.py REPO/code REPO/evidence/arrays/confirmatory     # writes r2_classcluster_bootstrap.json in the current directory
python verification/r2_budget_counter_test.py REPO/code                                          # writes r2_budget_counter_test.json in the current directory

## What each checks
- r2_effect_size.py: paired effect size (rank-biserial, paired bootstrap) for M4, A-typed vs corrected arm B. Verifies unique test_idx keys, aligns B to A by key, asserts identical class labels and original flows, reports exclusions (pair set = converted and returned in both arms). Expected for unsw_HGB: 1,000 pairs; B closer 207 / farther 244 / equal 549; r = 0.177 [0.071, 0.278]; unadjusted Wilcoxon p = 0.00113.
- r2_holm_f2.py: unadjusted Wilcoxon p and Holm-adjusted p over the six cells (family F2). Expected: unsw_HGB 0.0011 / 0.0056; cic_RF 3.0e-7 / 1.8e-6.
- r2_classcluster_bootstrap.py: attack-class cluster bootstrap of M2 (2,000 resamples, seed 20261102); reproduces the intervals in manuscript Section 3.7 (ii).
- r2_budget_counter_test.py: counts evaluated candidates and predict_proba calls of the released genetic_search for arms A_typed and B on a synthetic stand-in (50 instances, 8 features); expected 1,260 per instance and 41 calls for both. It tests loop accounting only; it does not instrument the original runs.
