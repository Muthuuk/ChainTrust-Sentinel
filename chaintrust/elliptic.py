"""Run the trust checks on the real Elliptic Bitcoin dataset (Weber et al., 2019).

Download the three CSV files from Kaggle ("elliptic-data-set"):
  elliptic_txs_features.csv, elliptic_txs_edgelist.csv, elliptic_txs_classes.csv
Nodes are transactions; label "1" = illicit, "2" = licit, "unknown" is dropped
from scoring but kept in the graph.

Honest splits used here:
  * random   - shuffled labelled transactions
  * temporal - train on time steps 1-34, test on 35-49 (after the dark-market
               shutdown reported by Weber et al., 2019)
  * cluster  - Elliptic hides wallet identities, so the sender split is
               replaced by keeping each connected cluster on one side
               (a proxy for "unseen entities").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import recall_at_budget


def load(folder: str):
    f = pd.read_csv(f"{folder}/elliptic_txs_features.csv", header=None)
    e = pd.read_csv(f"{folder}/elliptic_txs_edgelist.csv")
    c = pd.read_csv(f"{folder}/elliptic_txs_classes.csv")
    f.columns = ["txId", "time_step"] + [f"f{i}" for i in range(f.shape[1] - 2)]
    pos = {t: i for i, t in enumerate(f["txId"])}
    lab = c.set_index("txId")["class"].reindex(f["txId"]).astype(str).to_numpy()
    y = np.where(lab == "1", 1, np.where(lab == "2", 0, -1))
    src = e.iloc[:, 0].map(pos).to_numpy(); dst = e.iloc[:, 1].map(pos).to_numpy()
    X = f.iloc[:, 2:96].to_numpy(float)          # the 94 local features only
    return X, y, f["time_step"].to_numpy(), src, dst


def run(folder: str, seed: int = 0, budget: float = 0.10) -> pd.DataFrame:
    X, y, t, src, dst = load(folder)
    n = len(y)
    a = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    a = ((a + a.T) > 0).astype(float) + sp.eye(n)
    dinv = sp.diags(1 / np.sqrt(np.asarray(a.sum(1)).ravel()))
    ah = dinv @ a @ dinv
    Xs = StandardScaler().fit_transform(X)
    Xg = np.hstack([Xs, ah @ Xs, ah @ (ah @ Xs)])
    _, comp = connected_components(a, directed=False)
    lab = np.where(y >= 0)[0]
    tr, te = train_test_split(lab, test_size=0.3, random_state=seed, stratify=y[lab])
    gs = GroupShuffleSplit(1, test_size=0.3, random_state=seed)
    c_tr, c_te = next(gs.split(lab, y[lab], comp[lab]))
    splits = {"random": (tr, te),
              "temporal": (lab[t[lab] <= 34], lab[t[lab] >= 35]),
              "cluster": (lab[c_tr], lab[c_te])}
    models = {"tabular": (lambda: HistGradientBoostingClassifier(max_iter=200, random_state=seed), Xs),
              "sgc": (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), Xg),
              "sgc_gb": (lambda: HistGradientBoostingClassifier(max_iter=200, random_state=seed), Xg)}
    rows = []
    for sname, (a_tr, a_te) in splits.items():
        for mname, (make, feats) in models.items():
            m = make().fit(feats[a_tr], y[a_tr])
            s = m.predict_proba(feats[a_te])[:, 1]
            rec, _ = recall_at_budget(y[a_te], s, budget)
            rows.append({"split": sname, "model": mname,
                         "pr_auc": round(float(average_precision_score(y[a_te], s)), 3),
                         "recall_at_budget": round(rec, 3)})
    return pd.DataFrame(rows)
