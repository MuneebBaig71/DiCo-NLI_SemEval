"""Score the frozen probes with the official scorer and compare them by
paired pair_id cluster bootstrap (same procedure and seed as 07/09).
Usage: python 12_frozen_analysis.py   (after 11_frozen_probe.py)"""
import tempfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src.data import split_path, LABELS, write_predictions, score, headline
from src.decoding import partner_index, decode

part = pd.read_csv(split_path('dev', 'participant_labeled'), keep_default_na=False)
ids = pd.read_csv(split_path('dev', 'submission_template'), keep_default_na=False).instance_id.tolist()
gold = pd.read_csv(split_path('dev', 'reference'), keep_default_na=False).set_index('instance_id').loc[ids].label.to_numpy()
meta = part.set_index('instance_id').loc[ids]; pi = partner_index(ids, part)
pa = np.array([i for i, j in enumerate(pi) if j > i]); pb = pi[pa]
tags = [t for t in ['F_generic_base', 'F_nli_base', 'F_generic_large', 'F_nli_large']
        if Path(f'results_exp/predictions/{t}_dev_probs.csv').exists()]
P = {t: pd.read_csv(f'results_exp/predictions/{t}_dev_probs.csv').set_index('instance_id').loc[ids, LABELS].to_numpy() for t in tags}
rows = []
for t in tags:
    for m in ['argmax', 'symmetric', 'struct_pair', 'struct_full']:
        f = tempfile.mktemp(suffix='.csv'); write_predictions(ids, decode(P[t], pi, m), f)
        rows.append(dict(probe=t, decoding=m, **headline(score(f))))
res = pd.DataFrame(rows); Path('results_exp/analysis').mkdir(parents=True, exist_ok=True)
res.to_csv('results_exp/analysis/frozen_probe_results.csv', index=False); print(res.round(3).to_string(index=False))

groups = meta.pair_id.to_numpy(); ug = np.unique(groups); rows_of = {g: np.where(groups == g)[0] for g in ug}
pog = {groups[i]: n for n, i in enumerate(pa)}; rng = np.random.default_rng(2027); draws = []
for _ in range(2000):
    gs = rng.choice(ug, len(ug), replace=True); idx = np.concatenate([rows_of[g] for g in gs]); w = np.zeros(len(pa))
    for g in gs:
        if g in pog: w[pog[g]] += 1
    draws.append((idx, w))
def mv(p, idx=None, w=None):
    f = f1_score(gold if idx is None else gold[idx], p if idx is None else p[idx], labels=LABELS, average='weighted', zero_division=0)
    ok = ((gold[pa] == p[pa]) & (gold[pb] == p[pb])).astype(float)
    return np.array([f, ok.mean() if w is None else (w * ok).sum() / w.sum()])
out = []
for a, b in [('F_nli_base', 'F_generic_base'), ('F_nli_large', 'F_generic_large')]:
    if a in P and b in P:
        for m in ['argmax', 'struct_full']:
            A, B = np.array(decode(P[a], pi, m)), np.array(decode(P[b], pi, m))
            d0 = mv(A) - mv(B); ds = np.array([mv(A, i, w) - mv(B, i, w) for i, w in draws])
            lo, hi = np.percentile(ds, [2.5, 97.5], axis=0)
            p1 = [(ds[:, k] <= 0).mean() if d0[k] > 0 else (ds[:, k] >= 0).mean() for k in range(2)]
            out.append(dict(comparison=f'{a} vs {b} ({m})', dWF1=d0[0], WF1_lo=lo[0], WF1_hi=hi[0], p_WF1=p1[0],
                            dHard=d0[1], Hard_lo=lo[1], Hard_hi=hi[1], p_Hard=p1[1]))
pd.DataFrame(out).to_csv('results_exp/analysis/frozen_probe_bootstrap.csv', index=False)
print(pd.DataFrame(out).round(4).to_string(index=False))
