"""A3 v5 checks (no GPU).

1. Train-dev textual overlap: dev rows whose (text1, text2) also occurs in train,
   counted exactly and case-insensitively. Sensitivity of the final system:
   decoding is always run on the FULL dev set (so every partner is in place),
   and only the evaluation drops rows. Two variants:
     - drop the overlapping rows only
     - drop every row of each affected pair_id group (complete pairs removed)
2. Full SoftCons / HardCons / W-F1 for every system and decoding rule (seed means),
   for the paper's appendix table.

Writes results_exp/analysis/overlap_sensitivity.csv, softcons_all.csv, softcons_table.tex
Usage: python 15_overlap_softcons.py
"""
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src.data import load_split, split_path, LABELS
from src.decoding import partner_index, decode, NEG

part = pd.read_csv(split_path('dev', 'participant_labeled'), keep_default_na=False)
ids = pd.read_csv(split_path('dev', 'submission_template'), keep_default_na=False).instance_id.tolist()
ref = pd.read_csv(split_path('dev', 'reference'), keep_default_na=False).set_index('instance_id').loc[ids]
gold = ref.label.to_numpy(); pi = partner_index(ids, part)
pa = np.array([i for i, j in enumerate(pi) if j > i]); pb = pi[pa]
tr = load_split('train')
SEEDS = (13, 42, 87)
SYS = {'M0': 'results_a2/predictions/M0_roberta', 'M1': 'results_a2/predictions/M1_deberta',
       'M2': 'results_a2/predictions/M2_deberta_cons', 'M3': 'results_a2/predictions/M3_deberta_cons_neg',
       'E1': 'results_exp/predictions/E1_nli_base', 'E2': 'results_exp/predictions/E2_large',
       'E3': 'results_exp/predictions/E3_nli_large'}
P = {(k, s): pd.read_csv(f'{v}_seed{s}_dev_probs.csv').set_index('instance_id').loc[ids, LABELS].to_numpy()
     for k, v in SYS.items() for s in SEEDS}


def metrics(y, keep=None):
    keep = np.ones(len(y), bool) if keep is None else keep
    kp = keep[pa] & keep[pb]
    a, b = y[pa][kp], y[pb][kp]; ga, gb = gold[pa][kp], gold[pb][kp]
    rev = {'EQUIVALENCE': 'EQUIVALENCE', 'FORWARD_ENTAILMENT': 'BACKWARD_ENTAILMENT',
           'BACKWARD_ENTAILMENT': 'FORWARD_ENTAILMENT', 'NEGATIVE_OTHER': None}
    soft = np.mean([(x != 'NEGATIVE_OTHER') and (z == rev[x]) for x, z in zip(a, b)])
    return dict(W_F1=f1_score(gold[keep], y[keep], labels=LABELS, average='weighted'),
                SoftCons=soft, HardCons=np.mean((ga == a) & (gb == b)), rows=int(keep.sum()), pairs=int(kp.sum()))


# ---- 1. overlap
k_exact = set(tr.text1 + '||' + tr.text2)
k_lower = set(tr.text1.str.lower().str.strip() + '||' + tr.text2.str.lower().str.strip())
d_exact = np.array([(a + '||' + b) in k_exact for a, b in zip(ref.text1, ref.text2)])
d_lower = np.array([(a.lower().strip() + '||' + b.lower().strip()) in k_lower for a, b in zip(ref.text1, ref.text2)])
final = np.mean([P[(k, s)] for k in ('E3', 'M1') for s in SEEDS], 0)
rows = []
for defn, dup in (('exact', d_exact), ('case-insensitive', d_lower)):
    groups = set(ref.pair_id[dup])
    grp = ref.pair_id.isin(groups).to_numpy()
    for mode in ('argmax', 'symmetric', 'struct_full'):
        y = np.array(decode(final, pi, mode))          # decoded on the full dev set
        for subset, keep in (('all dev', None), ('drop overlapping rows', ~dup), ('drop affected pair_id groups', ~grp)):
            rows.append(dict(overlap=defn, n_rows=int(dup.sum()), n_groups=len(groups), decoding=mode, subset=subset,
                             **metrics(y, keep)))
ov = pd.DataFrame(rows); ov.to_csv('results_exp/analysis/overlap_sensitivity.csv', index=False)
print(ov.round(3).to_string(index=False))
lab = dict(zip(tr.text1.str.lower().str.strip() + '||' + tr.text2.str.lower().str.strip(), tr.label))
same = [lab[a.lower().strip() + '||' + b.lower().strip()] == g for a, b, g in zip(ref.text1[d_lower], ref.text2[d_lower], gold[d_lower])]
print(f'overlapping dev rows with the same label as their train copy: {sum(same)}/{len(same)}')

# ---- 2. SoftCons for every system and rule
out = []
for k in SYS:
    for mode in ('argmax', 'symmetric', 'struct_pair', 'struct_full'):
        m = pd.DataFrame([metrics(np.array(decode(P[(k, s)], pi, mode))) for s in SEEDS]).mean()
        out.append(dict(system=k, decoding=mode, W_F1=m.W_F1, SoftCons=m.SoftCons, HardCons=m.HardCons))
for name, ks in (('M1 ens', ('M1',)), ('M3 ens', ('M3',)), ('E1 ens', ('E1',)), ('Final E3+M1', ('E3', 'M1'))):
    p = np.mean([P[(k, s)] for k in ks for s in SEEDS], 0)
    for mode in ('argmax', 'symmetric', 'struct_pair', 'struct_full'):
        out.append(dict(system=name, decoding=mode, **{c: v for c, v in metrics(np.array(decode(p, pi, mode))).items()
                                                        if c in ('W_F1', 'SoftCons', 'HardCons')}))
sc = pd.DataFrame(out); sc.to_csv('results_exp/analysis/softcons_all.csv', index=False)
piv = sc.pivot_table(index='system', columns='decoding', values=['SoftCons', 'HardCons'], sort=False)
order = ['M0', 'M1', 'M2', 'M3', 'E1', 'E2', 'E3', 'M1 ens', 'M3 ens', 'E1 ens', 'Final E3+M1']
modes = ['argmax', 'symmetric', 'struct_pair', 'struct_full']
lines = []
for s in order:
    vals = ' & '.join(f"{piv.loc[s, ('SoftCons', m)]:.3f} & {piv.loc[s, ('HardCons', m)]:.3f}" for m in modes)
    lines.append(f"{s} & {vals} \\\\")
open('results_exp/analysis/softcons_table.tex', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
