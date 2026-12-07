"""Demo helpers for the A3 presentation (used by demo_colab.ipynb).

Two parts, kept separate on purpose:

1. LIVE: one fine-tuned E1 model (NLI-pretrained DeBERTa-v3-base, M3 recipe)
   scores any two phrases typed in, in both orientations. Only decoding rules
   that follow from the task's reversal rule are applied (argmax, symmetric).
   The structural rules are NOT applied: a typed-in pair has no dataset
   pair_id, and forcing "paired rows are never Neg" on arbitrary phrases
   would turn unrelated phrases into entailments.

2. FINAL SYSTEM: the reported E3+M1 ensemble on real dev pairs, from the
   saved probabilities (no GPU), under argmax, symmetric and struct_full,
   scored with the official scorer.

Every printed result is also appended to LOG, which the notebook saves as a
plain-text fallback for the presentation.
"""
import tempfile
import numpy as np
import pandas as pd

from src.data import LABELS, split_path, write_predictions, score, headline
from src.decoding import partner_index, decode, SWAP, NEG

SHORT = {"EQUIVALENCE": "Eq", "FORWARD_ENTAILMENT": "Fwd",
         "BACKWARD_ENTAILMENT": "Bwd", "NEGATIVE_OTHER": "Neg"}
NAME = {"Eq": "Equivalence (both directions)", "Fwd": "Forward entailment (A => B)",
        "Bwd": "Backward entailment (B => A)", "Neg": "Neither / other (Neg)"}
REV = {"Eq": "Eq", "Fwd": "Bwd", "Bwd": "Fwd", "Neg": "Neg"}
LOG = []


def _out(text=""):
    print(text)
    LOG.append(text)


def _bar(p, width=30):
    n = int(round(p * width))
    return "#" * n + "." * (width - n)


# ------------------------------------------------------------------ live part

def load_model(path):
    """Load a checkpoint saved by src.train_a2 (save_checkpoint=True)."""
    from src.train_a2 import load_checkpoint
    return load_checkpoint(path)          # (model, tokenizer, cfg)


def probs_both_ways(model, tok, a, b, max_len=64):
    """Softmax probabilities for (a, b) and (b, a), same input format as training."""
    import torch
    dev = next(model.parameters()).device
    enc = tok([a, b], [b, a], truncation=True, max_length=max_len, padding=True,
              return_tensors="pt").to(dev)
    with torch.no_grad():
        p = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
    return p[0], p[1]


def show_pair(model, tok, a, b, expected=None):
    """Print both orientations, the per-row (argmax) labels and the symmetric label."""
    p_ab, p_ba = probs_both_ways(model, tok, a, b)
    arg_ab, arg_ba = SHORT[LABELS[p_ab.argmax()]], SHORT[LABELS[p_ba.argmax()]]
    sym = 0.5 * (p_ab + p_ba[SWAP])                 # A->B view of both orientations
    sym_ab = SHORT[LABELS[sym.argmax()]]
    _out("=" * 72)
    _out(f"A: {a}")
    _out(f"B: {b}")
    for title, p in (("A -> B", p_ab), ("B -> A", p_ba)):
        _out(f"  {title}")
        for k, lab in enumerate(LABELS):
            _out(f"    {SHORT[lab]:<4}{p[k]:6.1%}  {_bar(p[k])}")
    coherent = (arg_ba == REV[arg_ab])
    _out(f"  Independent (argmax):  A->B {arg_ab},  B->A {arg_ba}   "
         f"{'coherent under the reversal rule' if coherent else 'NOT coherent: the two directions disagree'}")
    _out(f"  Symmetric decoding:    A->B {sym_ab},  B->A {REV[sym_ab]}   -> {NAME[sym_ab]}"
         f"  (confidence {sym.max():.0%})")
    if expected:
        ok = "matches" if expected == sym_ab else "does NOT match"
        _out(f"  Expected (our judgement): {expected}  -> prediction {ok}")
    return dict(a=a, b=b, p_ab=p_ab, p_ba=p_ba, argmax=(arg_ab, arg_ba), symmetric=sym_ab)


# A few prepared pairs. 'expected' is our own judgement, not a gold label,
# except where the pair is taken from the dev set (marked 'dev').
PREPARED = [
    ("a monochrome photograph", "a black and white photo", "Eq", "task-description example"),
    ("Japanese PM Shinzo Abe", "Abe", "Fwd", "task-description example"),
    ("in southern Iraq", "in northern Iraq", "Neg", "task-description example"),
    ("A red sports car", "A car", "Fwd", "new"),
    ("a young dog", "a puppy", "Eq", "new"),
    ("two men playing guitars", "a woman reading a book", "Neg", "new: unrelated"),
    ("fresh election for president", "fresh presidential election", "Eq", "dev: known failure of the final system"),
    ("having a meal", "eat", "Fwd", "dev: known failure of the final system"),
]


# ------------------------------------------------------------ final-system part

def _dev():
    part = pd.read_csv(split_path("dev", "participant_labeled"), keep_default_na=False)
    ids = pd.read_csv(split_path("dev", "submission_template"), keep_default_na=False).instance_id.tolist()
    ref = pd.read_csv(split_path("dev", "reference"), keep_default_na=False).set_index("instance_id").loc[ids]
    return ids, ref, partner_index(ids, part)


def final_system_probs(members=(("results_exp/predictions/E3_nli_large", (13, 42, 87)),
                                ("results_a2/predictions/M1_deberta", (13, 42, 87)))):
    """Average the saved dev probabilities of the final E3+M1 ensemble (6 models)."""
    ids, ref, pi = _dev()
    ps = [pd.read_csv(f"{stem}_seed{s}_dev_probs.csv").set_index("instance_id").loc[ids, LABELS].to_numpy()
          for stem, seeds in members for s in seeds]
    return ids, ref, pi, np.mean(ps, 0)


def final_system_scores():
    """Official-scorer metrics of the final system under each decoding rule."""
    ids, ref, pi, p = final_system_probs()
    rows = []
    for mode in ("argmax", "symmetric", "struct_pair", "struct_full"):
        f = tempfile.mktemp(suffix=".csv")
        write_predictions(ids, decode(p, pi, mode), f)
        h = headline(score(f))
        rows.append(dict(decoding=mode, W_F1=round(h["weighted_f1"], 3), SoftCons=round(h["soft_cons"], 3),
                         HardCons=round(h["hard_cons"], 3)))
    df = pd.DataFrame(rows)
    _out("Final system (E3 + M1 ensemble) on dev, official scorer:")
    _out(df.to_string(index=False))
    _out("argmax / symmetric use no dataset structure; struct_* use the pair-structure shortcut (reported separately).")
    return df


def show_dev_pair(pair_id):
    """One real dev pair through the final system: both orientations, three decoding rules, gold."""
    ids, ref, pi, p = final_system_probs()
    rows = [i for i, x in enumerate(ref.pair_id) if x == pair_id]
    dec = {m: decode(p, pi, m) for m in ("argmax", "symmetric", "struct_full")}
    _out("=" * 72)
    for i in rows:
        r = ref.iloc[i]
        _out(f"{r.text1}  ->  {r.text2}")
        _out("    " + "  ".join(f"{SHORT[l]} {p[i, k]:.0%}" for k, l in enumerate(LABELS)))
        _out(f"    gold {SHORT[r.label]:<4} | argmax {SHORT[dec['argmax'][i]]:<4} | symmetric {SHORT[dec['symmetric'][i]]:<4}"
             f" | struct_full {SHORT[dec['struct_full'][i]]:<4}"
             f"  {'correct' if dec['struct_full'][i] == r.label else 'WRONG'}")
    if len(rows) == 1:
        _out("    (single row: no reversed partner, so struct_full labels it Neg)")


# Real dev pairs chosen to show each behaviour; ids are from the dev pair_id column.
DEV_SHOWCASE = {
    "correct, both directions": None,           # filled by pick_showcase()
    "struct_full fixes a false Neg": None,
    "length-consistent error": "dico_phrasis_0000936",
    "structure-forced error": "dico_phrasis_0001103",
    "single Neg row": None,
}


def pick_showcase():
    """Pick reproducible examples for the categories not fixed by hand."""
    ids, ref, pi, p = final_system_probs()
    arg, full = decode(p, pi, "argmax"), decode(p, pi, "struct_full")
    gold = ref.label.to_numpy(); pids = ref.pair_id.to_numpy()
    out = dict(DEV_SHOWCASE)
    pa = [i for i, j in enumerate(pi) if j > i]
    both_ok = [pids[i] for i in pa if gold[i] == arg[i] == full[i] and gold[pi[i]] == arg[pi[i]]
               and gold[i] == "FORWARD_ENTAILMENT" and p[i].max() > 0.9
               and ref.text1.iloc[i][:1].isalpha() and len(ref.text1.iloc[i].split()) >= 3]
    fixed = [pids[i] for i in pa if arg[i] == "NEGATIVE_OTHER" and full[i] == gold[i] and full[pi[i]] == gold[pi[i]]]
    single = [pids[i] for i in range(len(pi)) if pi[i] < 0 and arg[i] != "NEGATIVE_OTHER"]
    out["correct, both directions"] = both_ok[0] if both_ok else None
    out["struct_full fixes a false Neg"] = fixed[0] if fixed else None
    out["single Neg row"] = single[0] if single else None
    return out
