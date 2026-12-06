"""Validation-only tie-break for the final ensemble (A3).

Rule, fixed before running this script:
  1. validation W-F1 under struct_full (higher wins)
  2. validation HardCons (higher wins)
  3. validation mean log-loss of the averaged probabilities (lower wins)
Only validation predictions are read; dev is not touched.
Usage: python 10_tiebreak.py
"""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src.data import load_split, LABELS
from src.decoding import partner_index, decode

tr = load_split('train')
rng = np.random.RandomState(2027); sizes = tr.groupby('pair_id').size(); vids = []
for n in (1, 2):
    ids = sizes[sizes == n].index.to_numpy(); rng.shuffle(ids); vids += list(ids[: int(round(len(ids) * 0.1))])
va = tr[tr.pair_id.isin(set(vids))].reset_index(drop=True)
S = {'M1': 'results_a2/predictions/M1_deberta', 'M2': 'results_a2/predictions/M2_deberta_cons',
     'M3': 'results_a2/predictions/M3_deberta_cons_neg', 'E3': 'results_exp/predictions/E3_nli_large'}
P = {k: [pd.read_csv(f'{v}_seed{s}_val_probs.csv').set_index('instance_id') for s in (13, 42, 87)] for k, v in S.items()}
ids = P['M1'][0].index.tolist()
v = va.set_index('instance_id').loc[ids]; gold = v.label.to_numpy()
pi = partner_index(ids, v.reset_index()); pa = np.array([i for i, j in enumerate(pi) if j > i]); pb = pi[pa]
rows = []
for cand in [('E3', 'M1'), ('E3', 'M2'), ('E3', 'M3')]:
    p = np.mean([d.loc[ids, LABELS].to_numpy() for k in cand for d in P[k]], 0)
    y = np.array(decode(p, pi, 'struct_full'))
    rows.append(dict(ensemble='+'.join(cand), val_wf1=f1_score(gold, y, labels=LABELS, average='weighted'),
                     val_hard=np.mean((gold[pa] == y[pa]) & (gold[pb] == y[pb])),
                     val_logloss=-np.mean(np.log(np.clip(p[np.arange(len(gold)), [LABELS.index(g) for g in gold]], 1e-12, 1)))))
r = pd.DataFrame(rows).sort_values(['val_wf1', 'val_hard', 'val_logloss'], ascending=[False, False, True])
print(r.round(4).to_string(index=False)); print('selected:', r.iloc[0].ensemble)
r.to_csv('results_exp/analysis/tiebreak.csv', index=False)
