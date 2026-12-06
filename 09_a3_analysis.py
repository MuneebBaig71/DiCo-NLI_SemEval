"""A3 analysis on saved dev predictions (no GPU needed).

Adds the A3 experiments (E1 NLI-pretrained DeBERTa-v3-base, E3 NLI-pretrained
DeBERTa-v3-large) to the A2 systems and writes, to results_exp/analysis/:
  bootstrap_comparisons.csv  paired cluster bootstrap (pairs resampled whole)
  bootstrap_cis.csv          95% CIs for single systems
  decoding_variants.csv      joint pair decoding vs symmetric averaging
  per_class_prf.csv          per-class precision / recall / F1
  final_errors.csv           every wrong row of the final system, for error analysis
  argmax_error_types.csv     error-type counts before structural decoding

Usage: python 09_a3_analysis.py
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from src.data import split_path, LABELS, score, headline
from src.decoding import partner_index, decode, NEG

A = Path('results_exp/analysis'); A.mkdir(parents=True, exist_ok=True)
part = pd.read_csv(split_path('dev', 'participant_labeled'), keep_default_na=False)
ids = pd.read_csv(split_path('dev', 'submission_template'), keep_default_na=False).instance_id.tolist()
ref = pd.read_csv(split_path('dev', 'reference'), keep_default_na=False).set_index('instance_id').loc[ids]
meta = part.set_index('instance_id').loc[ids]
gold = ref.label.to_numpy(); pi = partner_index(ids, part)
SEEDS = (13, 42, 87)
SYS = {'M0': 'results_a2/predictions/M0_roberta', 'M1': 'results_a2/predictions/M1_deberta',
       'M3': 'results_a2/predictions/M3_deberta_cons_neg',
       'E1': 'results_exp/predictions/E1_nli_base', 'E2': 'results_exp/predictions/E2_large',
       'E3': 'results_exp/predictions/E3_nli_large'}
def probs(stem): return pd.read_csv(f'{stem}_dev_probs.csv').set_index('instance_id').loc[ids, LABELS].to_numpy()
P = {(k, s): probs(f'{v}_seed{s}') for k, v in SYS.items() for s in SEEDS}
def seeds(k, m): return [np.array(decode(P[(k, s)], pi, m)) for s in SEEDS]
def ensp(*ks): return np.mean([P[(k, s)] for k in ks for s in SEEDS], 0)
def ens(m, *ks): return np.array(decode(ensp(*ks), pi, m))
FINAL = ('E3', 'M1')   # chosen by the validation-only tie-break in 10_tiebreak.py

pa = np.array([i for i, j in enumerate(pi) if j > i]); pb = pi[pa]
def wf1(y, p): return f1_score(y, p, labels=LABELS, average='weighted', zero_division=0)

def joint(pr):
    """Pick (Eq,Eq), (Fwd,Bwd) or (Bwd,Fwd) per pair by summed log-probability; singles -> Neg."""
    lp = np.log(np.clip(pr, 1e-12, 1)); out = lp.argmax(1)
    for i, j in zip(pa, pb):
        c = {(0, 0): lp[i, 0] + lp[j, 0], (1, 2): lp[i, 1] + lp[j, 2], (2, 1): lp[i, 2] + lp[j, 1]}
        out[i], out[j] = max(c, key=c.get)
    out[pi < 0] = NEG
    return np.array([LABELS[k] for k in out])

# ---- sanity: local metrics equal the official scorer
x = ens('struct_full', *FINAL)
o = A / '_check.csv'; pd.DataFrame({'instance_id': ids, 'label': x}).to_csv(o, index=False)
h = headline(score(o, 'dev')); o.unlink()
assert abs(wf1(gold, x) - h['weighted_f1']) < 1e-9
assert abs(np.mean((gold[pa] == x[pa]) & (gold[pb] == x[pb])) - h['hard_cons']) < 1e-9
print('local metrics match official scorer; final system', {k: round(v, 4) for k, v in h.items()})

# ---- cluster bootstrap over pair_id groups (same procedure and seed as A2)
groups = meta.pair_id.to_numpy(); ug = np.unique(groups)
rows_of = {g: np.where(groups == g)[0] for g in ug}
pair_of_group = {groups[i]: n for n, i in enumerate(pa)}
rng = np.random.default_rng(2027); B = 2000
draws = []
for _ in range(B):
    gs = rng.choice(ug, len(ug), replace=True)
    idx = np.concatenate([rows_of[g] for g in gs])
    w = np.zeros(len(pa))
    for g in gs:
        if g in pair_of_group: w[pair_of_group[g]] += 1
    draws.append((idx, w))

def metric_vals(PL, idx=None, w=None):
    out = []
    for p in PL:
        f = wf1(gold, p) if idx is None else wf1(gold[idx], p[idx])
        ok = ((gold[pa] == p[pa]) & (gold[pb] == p[pb])).astype(float)
        hc = ok.mean() if w is None else (w * ok).sum() / w.sum()
        out.append((f, hc))
    return np.mean(out, 0)

def compare(name, PA, PB):
    d0 = metric_vals(PA) - metric_vals(PB)
    ds = np.array([metric_vals(PA, i, w) - metric_vals(PB, i, w) for i, w in draws])
    lo, hi = np.percentile(ds, [2.5, 97.5], axis=0)
    p = [(ds[:, k] <= 0).mean() if d0[k] > 0 else (ds[:, k] >= 0).mean() for k in range(2)]
    r = dict(comparison=name, dWF1=d0[0], WF1_lo=lo[0], WF1_hi=hi[0], p_WF1=p[0],
             dHard=d0[1], Hard_lo=lo[1], Hard_hi=hi[1], p_Hard=p[1])
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r

C = [
    ('E1 vs M3 (argmax)', seeds('E1', 'argmax'), seeds('M3', 'argmax')),
    ('E1 vs M3 (struct_full)', seeds('E1', 'struct_full'), seeds('M3', 'struct_full')),
    ('E3 vs E1 (argmax)', seeds('E3', 'argmax'), seeds('E1', 'argmax')),
    ('E3 vs E1 (struct_full)', seeds('E3', 'struct_full'), seeds('E1', 'struct_full')),
    ('E3 vs M3 (argmax)', seeds('E3', 'argmax'), seeds('M3', 'argmax')),
    ('E2 vs M3 (argmax)', seeds('E2', 'argmax'), seeds('M3', 'argmax')),
    ('E2 vs M3 (struct_full)', seeds('E2', 'struct_full'), seeds('M3', 'struct_full')),
    ('E3 vs E2 (argmax)', seeds('E3', 'argmax'), seeds('E2', 'argmax')),
    ('E3 vs E2 (struct_full)', seeds('E3', 'struct_full'), seeds('E2', 'struct_full')),
    ('Final ens vs M3 ens (struct_full)', [ens('struct_full', *FINAL)], [ens('struct_full', 'M3')]),
    ('Final ens vs M1 ens (struct_full)', [ens('struct_full', *FINAL)], [ens('struct_full', 'M1')]),
    ('E3+M3 ens vs M3 ens (struct_full)', [ens('struct_full', 'E3', 'M3')], [ens('struct_full', 'M3')]),
    ('Final ens vs E1 ens (struct_full)', [ens('struct_full', *FINAL)], [ens('struct_full', 'E1')]),
    ('M3+M0 ens vs M3 ens (struct_full)', [ens('struct_full', 'M3', 'M0')], [ens('struct_full', 'M3')]),
    ('Joint vs struct_full (M3 seeds)', [joint(P[('M3', s)]) for s in SEEDS], seeds('M3', 'struct_full')),
    ('Joint vs struct_full (E1 seeds)', [joint(P[('E1', s)]) for s in SEEDS], seeds('E1', 'struct_full')),
]
pd.DataFrame([compare(*c) for c in C]).to_csv(A / 'bootstrap_comparisons.csv', index=False)

def ci(PL):
    v = np.array([metric_vals(PL, i, w) for i, w in draws])
    return metric_vals(PL), np.percentile(v, [2.5, 97.5], axis=0)
cis = {}
for name, PL in [('E1 argmax', seeds('E1', 'argmax')), ('E2 argmax', seeds('E2', 'argmax')), ('E3 argmax', seeds('E3', 'argmax')),
                 ('E1 struct_full', seeds('E1', 'struct_full')), ('E3 struct_full', seeds('E3', 'struct_full')),
                 ('E1 ens struct_full', [ens('struct_full', 'E1')]),
                 ('Final ens struct_full', [ens('struct_full', *FINAL)])]:
    m, (lo, hi) = ci(PL)
    cis[name] = dict(WF1=m[0], WF1_lo=lo[0], WF1_hi=hi[0], Hard=m[1], Hard_lo=lo[1], Hard_hi=hi[1])
pd.DataFrame(cis).T.to_csv(A / 'bootstrap_cis.csv'); print(pd.DataFrame(cis).T.round(3))

# ---- joint decoding vs symmetric averaging: how often do they disagree?
dv = []
for k in ['M0', 'M1', 'M3', 'E1', 'E2', 'E3']:
    for s in SEEDS:
        a, b = joint(P[(k, s)]), np.array(decode(P[(k, s)], pi, 'struct_full'))
        dv.append(dict(system=k, seed=s, pairs_changed=int(np.sum(a[pa] != b[pa])),
                       hard_joint=np.mean((gold[pa] == a[pa]) & (gold[pb] == a[pb])),
                       hard_struct=np.mean((gold[pa] == b[pa]) & (gold[pb] == b[pb]))))
dv = pd.DataFrame(dv); dv.to_csv(A / 'decoding_variants.csv', index=False)
print(dv.groupby('system')[['pairs_changed', 'hard_joint', 'hard_struct']].mean().round(3))

# ---- per-class P/R/F1 (mean over seeds) and final-system confusion matrix
pr = []
for k, m in [('M3', 'argmax'), ('E1', 'argmax'), ('E2', 'argmax'), ('E3', 'argmax'), ('E1', 'struct_full')]:
    v = np.mean([precision_recall_fscore_support(gold, p, labels=LABELS, zero_division=0)[:3] for p in seeds(k, m)], 0)
    for li, lab in enumerate(LABELS):
        pr.append(dict(system=k, mode=m, label=lab, precision=v[0][li], recall=v[1][li], f1=v[2][li]))
pr = pd.DataFrame(pr); pr.to_csv(A / 'per_class_prf.csv', index=False)
print(pr.pivot_table(index=['system', 'mode'], columns='label', values='f1').round(3).to_string())
cm = confusion_matrix(gold, x, labels=LABELS)
pd.DataFrame(cm, index=[f'gold {l}' for l in LABELS], columns=LABELS).to_csv(A / 'confusion_final_struct_full.csv')
print(pd.DataFrame(cm, index=LABELS, columns=LABELS))

# ---- error-type counts before structural decoding (argmax, mean over seeds)
SH = {'EQUIVALENCE': 'Eq', 'FORWARD_ENTAILMENT': 'Fwd', 'BACKWARD_ENTAILMENT': 'Bwd', 'NEGATIVE_OTHER': 'Neg'}
def etype(g, p):
    if g == p: return None
    if p == 'NEGATIVE_OTHER': return 'E1 false Neg (related pair called Neg)'
    if g == 'NEGATIVE_OTHER': return 'E2 missed Neg (Neg pair called related)'
    if {g, p} == {'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT'}: return 'E3 direction swap (Fwd<->Bwd)'
    if p == 'EQUIVALENCE': return 'E4 over-equivalence (Fwd/Bwd called Eq)'
    return 'E5 under-equivalence (Eq called Fwd/Bwd)'
et = []
for k in ['M0', 'M3', 'E1', 'E2', 'E3']:
    c = pd.Series([t for p in seeds(k, 'argmax') for t in map(etype, gold, p) if t]).value_counts() / 3
    et.append(c.rename(k))
et = pd.concat(et, axis=1).fillna(0).sort_index(); et.loc['total'] = et.sum()
et.to_csv(A / 'argmax_error_types.csv'); print(et.round(1))

# ---- final-system errors for manual categorisation
ep = ensp(*FINAL)
rows = []
for i in np.where(x != gold)[0]:
    j = pi[i]
    rows.append(dict(instance_id=ids[i], pair_id=meta.pair_id.iloc[i], text1=ref.text1.iloc[i], text2=ref.text2.iloc[i],
                     gold=SH[gold[i]], pred=SH[x[i]], type=etype(gold[i], x[i]),
                     partner_gold=SH[gold[j]] if j >= 0 else '', partner_pred=SH[x[j]] if j >= 0 else '',
                     **{f'p_{SH[l]}': round(ep[i, n], 3) for n, l in enumerate(LABELS)}))
fe = pd.DataFrame(rows).sort_values(['pair_id', 'instance_id']); fe.to_csv(A / 'final_errors.csv', index=False)
print('final system wrong rows:', len(fe), 'in', fe.pair_id.nunique(), 'pairs'); print(fe.type.value_counts())
