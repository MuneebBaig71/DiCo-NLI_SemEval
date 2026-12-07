"""Multiple-comparison check for the A3 paper's significance claims.

The bootstrap scripts (07, 09, 12) store a ONE-sided p: the share of the 2,000
pair_id cluster resamples in which the difference has the opposite sign to the
observed one. Here we convert to two-sided, p2 = min(1, 2 * p1), floored at
1/2000 (the bootstrap's resolution), and apply Holm's step-down correction over
the whole family of comparisons in the paper's bootstrap table (both metrics,
so 2 tests per comparison).

Writes results_exp/analysis/multiplicity.csv
Usage: python 14_multiplicity.py
"""
import numpy as np, pandas as pd
B = 2000
a2 = pd.read_csv('results_a2/analysis/bootstrap_comparisons.csv').set_index('comparison')
a3 = pd.read_csv('results_exp/analysis/bootstrap_comparisons.csv').set_index('comparison')
fr = pd.read_csv('results_exp/analysis/frozen_probe_bootstrap.csv').set_index('comparison')
FAMILY = [  # (label in paper, source table, row)
    ('A: M1 vs M0, argmax', a2, 'M1 vs M0 (argmax)'),
    ('G: frozen NLI vs generic base, argmax', fr, 'F_nli_base vs F_generic_base (argmax)'),
    ('G: frozen NLI vs generic large, argmax', fr, 'F_nli_large vs F_generic_large (argmax)'),
    ('H: E1 vs M3, argmax', a3, 'E1 vs M3 (argmax)'),
    ('H: E1 vs M3, struct_full', a3, 'E1 vs M3 (struct_full)'),
    ('H: E3 vs E2, argmax', a3, 'E3 vs E2 (argmax)'),
    ('H: E3 vs E2, struct_full', a3, 'E3 vs E2 (struct_full)'),
    ('L: E3 vs E1, argmax', a3, 'E3 vs E1 (argmax)'),
    ('L: E3 vs E1, struct_full', a3, 'E3 vs E1 (struct_full)'),
    ('L: E2 vs M3, argmax', a3, 'E2 vs M3 (argmax)'),
    ('B: M2 vs M1, argmax', a2, 'M2 vs M1 (argmax)'),
    ('E: M1 symmetric vs argmax', a2, 'M1 symmetric vs argmax'),
    ('E: M1 struct_full vs argmax', a2, 'M1 struct_full vs argmax'),
    ('K: joint vs struct_full, M3', a3, 'Joint vs struct_full (M3 seeds)'),
    ('F: M3 ensemble vs seeds, struct_full', a2, 'M3 ens vs M3 seeds (struct_full)'),
    ('L: Final vs M1 ensemble, struct_full', a3, 'Final ens vs M1 ens (struct_full)'),
    ('L: Final vs E1 ensemble, struct_full', a3, 'Final ens vs E1 ens (struct_full)'),
    ('L: E3+M3 vs M3 ensemble, struct_full', a3, 'E3+M3 ens vs M3 ens (struct_full)'),
    ('L: M3+M0 vs M3 ensemble, struct_full', a3, 'M3+M0 ens vs M3 ens (struct_full)'),
]
rows = []
for lab, t, r in FAMILY:
    for m, d, p, lo, hi in [('W-F1', 'dWF1', 'p_WF1', 'WF1_lo', 'WF1_hi'), ('HardCons', 'dHard', 'p_Hard', 'Hard_lo', 'Hard_hi')]:
        p1 = t.loc[r, p]
        rows.append(dict(comparison=lab, metric=m, delta_pts=100 * t.loc[r, d], ci_lo=100 * t.loc[r, lo], ci_hi=100 * t.loc[r, hi],
                         p_one_sided=p1, p_two_sided=max(1 / B, min(1.0, 2 * p1))))
df = pd.DataFrame(rows)
m = len(df); order = np.argsort(df.p_two_sided.to_numpy()); adj = np.empty(m); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * df.p_two_sided.iloc[i])); adj[i] = run
df['p_holm'] = adj
df['ci_excludes_0'] = (df.ci_lo > 0) | (df.ci_hi < 0)
df['significant_after_holm'] = df.p_holm < 0.05
df.to_csv('results_exp/analysis/multiplicity.csv', index=False)
pd.set_option('display.width', 220)
print(f'{m} tests in the family')
print(df[df.ci_excludes_0 | df.significant_after_holm].round(4).to_string(index=False))
