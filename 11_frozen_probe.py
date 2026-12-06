"""Frozen-encoder probe (A3, ablation G).

Question: is the NLI-pretrained encoder's *starting* representation better for
DiCo-NLI, before any fine-tuning?  We freeze each encoder, extract one feature
vector per row, and train the same linear classifier on top.

Identical conditions for every encoder:
  * same rows: the A2 train portion (2,738 rows) and validation split (304 rows,
    pair_id-grouped, split seed 2027), and the 660 dev rows
  * same input: "[CLS] t1 [SEP] t2 [SEP]", cased tokenizer, max 64 tokens, fp32
  * same features: last-layer first-token vector concatenated with the
    attention-masked mean of the last layer (2 x hidden size)
  * same classifier: standardised features, multinomial logistic regression
    (L2, lbfgs, max_iter 3000, no class weights); C picked from
    {0.001, 0.01, 0.1, 1} by validation argmax W-F1; fitted on the train portion only
  * the encoder's own classification head (if any) is discarded

The classifier is deterministic, so there are no seeds; reliability comes from
the pair_id cluster bootstrap in 12_frozen_analysis.py.

Writes results_exp/predictions/<tag>_{val,dev}_probs.csv (same format as the
fine-tuned runs) and results_exp/runs/<tag>.json.

Usage (Colab, T4):  python 11_frozen_probe.py            # the two base encoders
                    python 11_frozen_probe.py --large    # also the two large ones
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer
from src.data import load_split, LABELS, LABEL2ID, ROOT
from src.train_a2 import group_split

ENCODERS = [("F_generic_base", "microsoft/deberta-v3-base"),
            ("F_nli_base", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")]
LARGE = [("F_generic_large", "microsoft/deberta-v3-large"),
         ("F_nli_large", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")]
C_GRID = [0.001, 0.01, 0.1, 1.0]
OUT = ROOT / "results_exp"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def features(model, tok, df, bs=64):
    out = []
    for s in range(0, len(df), bs):
        sub = df.iloc[s:s + bs]
        enc = tok(list(sub.text1), list(sub.text2), truncation=True, max_length=64,
                  padding=True, return_tensors="pt").to(DEV)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1)
        out.append(torch.cat([h[:, 0], mean], -1).cpu().numpy())
    return np.concatenate(out)


def save_probs(df, probs, path):
    d = pd.DataFrame(probs, columns=LABELS); d["instance_id"] = df.instance_id.values
    d.to_csv(path, index=False)


def main(use_large=False):
    (OUT / "predictions").mkdir(parents=True, exist_ok=True); (OUT / "runs").mkdir(parents=True, exist_ok=True)
    tr, va = group_split(load_split("train"), 0.1, 2027)
    dv = load_split("dev")
    y_tr, y_va = tr.label.map(LABEL2ID).to_numpy(), va.label.map(LABEL2ID).to_numpy()
    for tag, name in ENCODERS + (LARGE if use_large else []):
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(DEV).eval()   # backbone only; any NLI head is dropped
        for p in model.parameters():
            p.requires_grad_(False)
        X_tr, X_va, X_dv = (features(model, tok, d) for d in (tr, va, dv))
        t_feat = time.time() - t0
        del model; torch.cuda.empty_cache()
        sc = StandardScaler().fit(X_tr)
        X_tr, X_va, X_dv = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_dv)
        grid = {}
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=3000).fit(X_tr, y_tr)
            grid[C] = f1_score(y_va, clf.predict(X_va), average="weighted")
        C = max(grid, key=grid.get)
        clf = LogisticRegression(C=C, max_iter=3000).fit(X_tr, y_tr)
        save_probs(va, clf.predict_proba(X_va), OUT / f"predictions/{tag}_val_probs.csv")
        save_probs(dv, clf.predict_proba(X_dv), OUT / f"predictions/{tag}_dev_probs.csv")
        meta = dict(tag=tag, encoder=name, feature_dim=int(X_tr.shape[1]), C=C, val_wf1_grid=grid,
                    best_val_wf1=grid[C], seconds_features=round(t_feat), seconds_total=round(time.time() - t0),
                    device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
        json.dump(meta, open(OUT / f"runs/{tag}.json", "w"), indent=1)
        print(f"{tag}: C={C}  val W-F1 {grid[C]:.4f}  ({meta['seconds_total']}s)", flush=True)


if __name__ == "__main__":
    main(use_large="--large" in sys.argv)
