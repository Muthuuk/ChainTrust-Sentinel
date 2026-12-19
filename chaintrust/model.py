"""Features, graph propagation, detectors and honest test splits.

Detectors compared (from simplest to most graph-aware):
  * lookup   - no learning: flags an account if the wallet that funded it was
               seen funding illicit accounts in training (the "sender shortcut").
  * tabular  - gradient boosting on the account's own behaviour only.
  * sgc      - Simplified Graph Convolution (Wu et al., 2019): features are
               averaged over 1- and 2-hop neighbours, then a logistic
               regression classifies. This is a light graph neural network.
  * sgc_gb   - the same propagated features with a gradient-boosted head.

Splits (how we test):
  * random   - shuffle accounts (the usual, optimistic test)
  * temporal - train on early time steps, test on later ones (drift)
  * sender   - accounts funded by the same wallet stay on one side (no shortcut)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["in_deg", "out_deg", "in_amt", "out_amt", "balance_ratio",
            "n_counterparties", "bridge_share", "round_share", "burst",
            "fan_ratio"]


def account_features(acc: pd.DataFrame, tx: pd.DataFrame) -> pd.DataFrame:
    """Behaviour of each account, built only from its own payments."""
    n = len(acc)
    f = pd.DataFrame(index=range(n))
    out_g, in_g = tx.groupby("src"), tx.groupby("dst")
    f["out_deg"] = out_g.size().reindex(range(n), fill_value=0)
    f["in_deg"] = in_g.size().reindex(range(n), fill_value=0)
    f["out_amt"] = np.log1p(out_g["amount"].sum().reindex(range(n), fill_value=0))
    f["in_amt"] = np.log1p(in_g["amount"].sum().reindex(range(n), fill_value=0))
    # money in vs money out: pass-through wallets sit close to 1.0
    tot_in = np.expm1(f["in_amt"]); tot_out = np.expm1(f["out_amt"])
    f["balance_ratio"] = np.minimum(tot_in, tot_out) / (np.maximum(tot_in, tot_out) + 1)
    cp = pd.concat([tx[["src", "dst"]].rename(columns={"src": "a", "dst": "b"}),
                    tx[["dst", "src"]].rename(columns={"dst": "a", "src": "b"})])
    f["n_counterparties"] = cp.groupby("a")["b"].nunique().reindex(range(n), fill_value=0)
    both = pd.concat([tx.assign(a=tx.src), tx.assign(a=tx.dst)])
    f["bridge_share"] = both.groupby("a")["bridge"].mean().reindex(range(n), fill_value=0)
    both["round"] = (both["amount"] % 100 == 0).astype(int)
    f["round_share"] = both.groupby("a")["round"].mean().reindex(range(n), fill_value=0)
    # burst: share of activity squeezed into a single time step
    per_t = both.groupby(["a", "t"]).size()
    f["burst"] = (per_t.groupby(level=0).max() / per_t.groupby(level=0).sum()).reindex(range(n), fill_value=0)
    f["fan_ratio"] = (f["out_deg"] + 1) / (f["in_deg"] + 1)
    return f[FEATURES].astype(float)


def funding_sender(acc: pd.DataFrame, tx: pd.DataFrame) -> np.ndarray:
    """For each account, the wallet that sent it the most money (or -1)."""
    top = tx.sort_values("amount").groupby("dst").tail(1).set_index("dst")["src"]
    return top.reindex(range(len(acc)), fill_value=-1).to_numpy()


def propagate(X: np.ndarray, tx: pd.DataFrame, n: int, hops: int = 2) -> np.ndarray:
    """SGC-style smoothing: [X, ÂX, Â²X] with a normalised undirected graph."""
    a = sp.coo_matrix((np.ones(len(tx)), (tx.src, tx.dst)), shape=(n, n))
    a = ((a + a.T) > 0).astype(float) + sp.eye(n)
    d = np.asarray(a.sum(1)).ravel()
    dinv = sp.diags(1 / np.sqrt(d))
    a_hat = dinv @ a @ dinv
    out, cur = [X], X
    for _ in range(hops):
        cur = a_hat @ cur
        out.append(cur)
    return np.hstack(out)


def splits(acc: pd.DataFrame, sender: np.ndarray, seed: int = 0) -> dict:
    """Return {name: (train_idx, test_idx)} for the three honest-testing splits."""
    idx = np.arange(len(acc))
    y = acc["label"].to_numpy()
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=y)
    t = acc["first_t"].to_numpy()
    temporal = (idx[t <= 25], idx[t >= 31])
    # accounts with no funder get their own group so they spread across sides
    groups = np.where(sender >= 0, sender, -(idx + 1))
    gs = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    s_tr, s_te = next(gs.split(idx, y, groups))
    return {"random": (tr, te), "temporal": temporal, "sender": (s_tr, s_te)}


def _lookup_scores(sender, y, tr, te):
    """Illicit rate of each funding wallet in training, applied to the test set."""
    df = pd.DataFrame({"s": sender[tr], "y": y[tr]})
    rate = df.groupby("s")["y"].mean()
    return pd.Series(sender[te]).map(rate).fillna(0).to_numpy()


def build_models(seed: int = 0) -> dict:
    gb = dict(max_iter=200, learning_rate=0.08, random_state=seed)
    return {
        "tabular": HistGradientBoostingClassifier(**gb),
        "sgc": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "sgc_gb": HistGradientBoostingClassifier(**gb),
    }


def recall_at_budget(y, s, budget: float = 0.10) -> tuple[float, np.ndarray]:
    """Recall when analysts can only review the top ``budget`` share of accounts."""
    k = max(1, int(len(s) * budget))
    top = np.argsort(-s)[:k]
    flagged = np.zeros(len(s), bool); flagged[top] = True
    return float(y[flagged].sum() / max(1, y.sum())), flagged


def evaluate(acc, tx, seed: int = 0, budget: float = 0.10) -> dict:
    """Train every detector on every split. Returns scores and the raw pieces."""
    X = account_features(acc, tx).to_numpy()
    Xg = propagate(X, tx, len(acc))
    y = acc["label"].to_numpy()
    sender = funding_sender(acc, tx)
    results, store = [], {}
    for split_name, (tr, te) in splits(acc, sender, seed).items():
        for name in ["lookup", "tabular", "sgc", "sgc_gb"]:
            if name == "lookup":
                s = _lookup_scores(sender, y, tr, te); model = None
            else:
                model = build_models(seed)[name]
                feats = X if name == "tabular" else Xg
                model.fit(feats[tr], y[tr])
                s = model.predict_proba(feats[te])[:, 1]
            rec, flagged = recall_at_budget(y[te], s, budget)
            results.append({"split": split_name, "model": name,
                            "pr_auc": round(float(average_precision_score(y[te], s)), 3),
                            "recall_at_budget": round(rec, 3)})
            store[(split_name, name)] = {"scores": s, "test": te, "flagged": flagged,
                                         "model": model}
    return {"table": pd.DataFrame(results), "store": store, "X": X, "Xg": Xg,
            "y": y, "sender": sender}
