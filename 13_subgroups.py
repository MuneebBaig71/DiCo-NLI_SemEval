"""A3 subset analysis: do the main conclusions hold across subsets of dev?

Same subgroup definitions as 07_a2_analysis.py (paired vs single rows; total
pair length and word-overlap terciles). Reports accuracy and W-F1 per subgroup,
seed-averaged, under argmax (no structural rule) and struct_full.

Writes results_exp/analysis/subgroups_a3.csv
Usage: python 13_subgroups.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src.data import split_path, LABELS
from src.decoding import partner_index, decode

part = pd.read_csv(split_path('dev', 'participant_labeled'), keep_default_na=False)
ids = pd.read_csv(split_path('dev', 'submission_template'), keep_default_na=False).instance_id.tolist()
ref = pd.read_csv(split_path('dev', 'reference'), keep_default_na=False).set_index('instance_id').loc[ids]
gold = ref.label.to_numpy(); pi = partner_index(ids, part)
SEEDS = (13, 42, 87)
SYS = {'M0': 'results_a2/predictions/M0_roberta', 'M3': 'results_a2/predictions/M3_deberta_cons_neg',
       'E1': 'results_exp/predictions/E1_nli_base', 'E3': 'results_exp/predictions/E3_nli_large',
       'M1': 'results_a2/predictions/M1_deberta'}
P = {(k, s): pd.read_csv(f'{v}_seed{s}_dev_probs.csv').set_index('instance_id').loc[ids, LABELS].to_numpy()
     for k, v in SYS.items() for s in SEEDS}
def preds(k, m): return [np.array(decode(P[(k, s)], pi, m)) for s in SEEDS]
final = [np.array(decode(np.mean([P[(k, s)] for k in ('E3', 'M1') for s in SEEDS], 0), pi, 'struct_full'))]

w1 = ref.text1.str.split().str.len(); w2 = ref.text2.str.split().str.len()
tot = (w1 + w2).to_numpy()
def toks(s): return set(s.lower().split())
jac = np.array([len(toks(a) & toks(b)) / max(1, len(toks(a) | toks(b))) for a, b in zip(ref.text1, ref.text2)])
paired = pi >= 0
qL = np.quantile(tot, [1/3, 2/3]); qJ = np.quantile(jac, [1/3, 2/3])
grp = {
    'paired rows': paired, 'single rows': ~paired,
    f'short (<= {int(qL[0])} words)': tot <= qL[0],
    f'medium ({int(qL[0])+1}-{int(qL[1])})': (tot > qL[0]) & (tot <= qL[1]),
    f'long (> {int(qL[1])} words)': tot > qL[1],
    f'low overlap (Jaccard <= {qJ[0]:.2f})': jac <= qJ[0],
    'mid overlap': (jac > qJ[0]) & (jac <= qJ[1]),
    f'high overlap (> {qJ[1]:.2f})': jac > qJ[1],
}
rows = []
for g, mask in grp.items():
    r = dict(group=g, n=int(mask.sum()))
    for name, PL in [('M0 argmax', preds('M0', 'argmax')), ('M3 argmax', preds('M3', 'argmax')),
                     ('E1 argmax', preds('E1', 'argmax')), ('E3 argmax', preds('E3', 'argmax')),
                     ('M3 struct_full', preds('M3', 'struct_full')), ('E1 struct_full', preds('E1', 'struct_full')),
                     ('Final struct_full', final)]:
        r[f'{name} acc'] = np.mean([np.mean(p[mask] == gold[mask]) for p in PL])
        r[f'{name} wf1'] = np.mean([f1_score(gold[mask], p[mask], labels=LABELS, average='weighted', zero_division=0) for p in PL])
    rows.append(r)
out = pd.DataFrame(rows)
Path('results_exp/analysis').mkdir(parents=True, exist_ok=True)
out.to_csv('results_exp/analysis/subgroups_a3.csv', index=False)
pd.set_option('display.width', 250)
print(out[['group', 'n'] + [c for c in out.columns if c.endswith('acc')]].round(3).to_string(index=False))
