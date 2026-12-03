"""R2-revision verification (executed 2026-12-03; NOT a historical run log).
Instruments the released generator.genetic_search with a counting model and a duck-typed
stand-in for the Space object, then counts (i) predict_proba CALLS, (ii) ROWS scored
(= evaluated candidates x instances) for arm A_typed and arm B. It tests the loop
accounting only; it uses synthetic data, no trained detector and no real constraints."""
import sys, json, numpy as np
import os
sys.path.insert(0, os.path.abspath(sys.argv[1]))   # path to repo code/ (argument 1)
import generator as G
N, p = 50, 8
class Counting:
    def __init__(s): s.calls = 0; s.rows = 0
    def predict_proba(s, X):
        s.calls += 1; s.rows += len(X)
        b = 1 / (1 + np.exp(-X.sum(1)/p)); return np.c_[b, 1-b]
class SP:
    immutable = np.zeros(p, bool); cat = np.zeros(p, bool); lo = np.full(p,-5.); hi = np.full(p,5.)
    sigma = np.full(p,.1); elig_mask = np.ones(1,bool)
    rng = np.random.default_rng(0); donors = rng.normal(size=(500,p))
    def pct(s,X): return (X+5)/10
    def dist_pct(s,a,b): return np.abs(a-b).mean(-1)
    def l0(s,a,b): return (np.abs(a-b)>1e-9).sum(-1)
    def type_repair(s,X): return X
    def repair(s,X,X0): np.clip(X,s.lo,s.hi,out=X); return X
    def audit(s,X): return np.zeros(X.shape[:2]+(1,),bool), None
    def out_of_range(s,X): return np.zeros(X.shape[:2],bool)
    def __getattr__(s,k): raise AttributeError(k)
out = {'executed': '2026-12-03', 'label': 'R2-revision verification (synthetic loop-accounting test)',
       'expected_candidates_per_instance': G.POP + G.GENS*(G.POP-G.ELITE), 'N_instances': N, 'arms': {}}
X0 = np.random.default_rng(1).normal(size=(N,p))
for arm in ['A_typed','B']:
    m = Counting(); r = G.genetic_search(SP(), m, X0.copy(), arm, 10)
    out['arms'][arm] = {'queries_field': int(r['queries']), 'predict_proba_calls': m.calls,
                        'rows_scored': m.rows, 'rows_per_instance': m.rows/N}
out['equal_budget'] = (out['arms']['A_typed']['rows_per_instance'] == out['arms']['B']['rows_per_instance']
                       == out['expected_candidates_per_instance'])
print(json.dumps(out, indent=1)); json.dump(out, open('r2_budget_counter_test.json','w'), indent=1)
