"""Open datasets: load, compare detectors, check trust, and predict new cases.

This module lets ChainTrust Sentinel work on real, openly published crypto
crime data instead of only the built-in synthetic network. It accepts three
shapes of data, which together cover the common open datasets:

  * "accounts"     - one row per wallet or address, with a label column
                     (e.g. the Kaggle Ethereum Fraud Detection dataset,
                     BitcoinHeist ransomware addresses).
  * "transactions" - one row per payment, with sender, receiver, amount and a
                     laundering flag (e.g. IBM AMLworld / "IBM Transactions
                     for Anti Money Laundering"). Payments are turned into
                     wallet behaviour plus a money-flow graph.
  * "elliptic"     - the three Elliptic Bitcoin files (features, edges,
                     classes). Too large for a web upload, so run in Colab.

For every dataset the same steps run:
  1. profile the data (size, share of illicit cases, missing values);
  2. find the strongest warning signs (features that differ most between
     illicit and normal cases);
  3. compare detectors under honest tests (random, later-time, unseen-group);
  4. collect trust evidence (validation, drift, evasion, explanation
     faithfulness and, when a group column is given, fairness) and run the
     V-EGRCSPbyD assessment; checks that cannot run are reported as missing,
     never guessed;
  5. predict new cases: unlabelled rows, or a second "new" file, are scored
     by the most trustworthy detector and ranked for review.
"""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import model, trust

# ---------------------------------------------------------------------------
# Catalogue of open datasets (shown on the "Open datasets" page)
# ---------------------------------------------------------------------------
REGISTRY = [
    {"key": "elliptic", "name": "Elliptic Bitcoin dataset", "source": "Weber et al. (2019)",
     "chain": "Bitcoin", "unit": "Transactions", "shape": "elliptic",
     "size": "About 204,000 transactions, 234,000 links, 49 time steps; about 2% labelled illicit, 21% licit, the rest unknown",
     "url": "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set", "where": "Colab",
     "use": "The standard benchmark. The 'unknown' transactions are scored as new cases."},
    {"key": "ellipticpp", "name": "Elliptic++", "source": "Elmougy and Liu (2023)",
     "chain": "Bitcoin", "unit": "Transactions and wallet addresses", "shape": "accounts",
     "size": "About 204,000 transactions and 822,000 wallet addresses with features",
     "url": "https://github.com/git-disl/EllipticPlusPlus", "where": "Colab (wallet file can be uploaded as a sample)",
     "use": "Adds wallet-level labels, so detectors can be judged on wallets as well as transactions."},
    {"key": "elliptic2", "name": "Elliptic2", "source": "Bellei et al. (2024)",
     "chain": "Bitcoin", "unit": "Labelled subgraphs (money-flow shapes)", "shape": "elliptic",
     "size": "Very large (tens of millions of nodes); about 122,000 labelled subgraphs",
     "url": "https://www.elliptic.co/elliptic2", "where": "Colab or a server",
     "use": "Tests whether a detector recognises laundering shapes, not single wallets."},
    {"key": "wormhole", "name": "Wormhole bridge hack (Feb 2022) transactions", "source": "Samadi, Dong and Xia (2025)",
     "chain": "Ethereum (cross-chain bridge attack)", "unit": "Wallets around the hack", "shape": "transactions",
     "size": "About 220,000 wallets, 236,000 links, 158 marked as attack-linked (as reported by the authors)",
     "url": "https://arxiv.org/abs/2508.12641", "where": "No ready download: rebuild from Ethereum records (e.g. Etherscan export), then upload",
     "use": "A real cross-chain attack; tests whether a detector follows money moved out through a bridge."},
    {"key": "live_chain", "name": "Live Bitcoin or Ethereum payments + sanctions list", "source": "Google BigQuery public ledgers; US Treasury (OFAC) list",
     "chain": "Bitcoin or Ethereum", "unit": "Payments, labelled per wallet", "shape": "transactions",
     "size": "Any date range you choose; the sample is kept small enough to upload",
     "url": "https://github.com/0xB10C/ofac-sanctioned-digital-currency-addresses", "where": "Colab Part 4 builds the file, then upload it here",
     "use": "Real, current payments. Wallets that dealt with sanctioned wallets are predicted as new cases."},
    {"key": "ibm_aml", "name": "IBM Transactions for Anti-Money Laundering (AMLworld)", "source": "Altman et al. (2023)",
     "chain": "Bank-style payments, incl. Bitcoin as a currency", "unit": "Payments", "shape": "transactions",
     "size": "Six versions; the smallest (HI-Small) has about 5 million payments",
     "url": "https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml", "where": "Upload a sample (up to 25 MB) or Colab for the full file",
     "use": "Synthetic but realistic, with known laundering patterns (fan-out, fan-in, cycles)."},
    {"key": "eth_fraud", "name": "Ethereum Fraud Detection dataset", "source": "Kaggle (vagifa)",
     "chain": "Ethereum", "unit": "Wallet addresses", "shape": "accounts",
     "size": "About 9,800 addresses, about 22% flagged as fraud",
     "url": "https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset", "where": "Upload (about 3 MB)",
     "use": "Small and quick; a good first test of the upload page."},
    {"key": "bitcoinheist", "name": "BitcoinHeist ransomware addresses", "source": "Akcora et al. (2019)",
     "chain": "Bitcoin", "unit": "Address per day", "shape": "accounts",
     "size": "About 2.9 million rows; ransomware families labelled, 'white' = not known to be ransomware",
     "url": "https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset", "where": "Upload a sample or Colab",
     "use": "Tests detection of ransomware payment addresses over time (by year and day)."},
]

LABEL_NAMES = ["FLAG", "flag", "label", "Label", "class", "Class", "is_fraud", "isFraud",
               "fraud", "illicit", "is_illicit", "is_laundering", "Is Laundering", "target", "y"]
TIME_NAMES = ["time_step", "Time step", "timestep", "time", "t", "step", "block", "date",
              "timestamp", "Timestamp", "first_t"]
ID_NAMES = {"index", "address", "addr", "txid", "account", "account.1", "wallet", "hash", "id", "txhash"}


def _is_id(col: str, values: pd.Series | None = None) -> bool:
    """True for row numbers and identifiers (never learn from these)."""
    c = col.lower().replace(" ", "").replace("_", "")
    if c in ID_NAMES or c.startswith("unnamed"):
        return True
    if values is not None:
        v = pd.to_numeric(values, errors="coerce")
        if v.notna().all() and v.is_unique and v.is_monotonic_increasing and len(v) > 50:
            return True       # a running row number
    return False
NORMAL_WORDS = {"0", "0.0", "false", "no", "licit", "normal", "benign", "white", "2", "legit"}
UNKNOWN_WORDS = {"unknown", "", "nan", "none", "?", "-1"}

MODEL_NAMES = {
    "simple": "Simple score (logistic regression)",
    "boost": "Gradient boosting on own behaviour",
    "graph": "Graph model (SGC, a light graph neural network)",
    "graph_boost": "Graph features + gradient boosting",
}
# Checklist answers used for open-data runs: the same organisation as the
# built-in scenario, so only the automatic evidence differs.
from .pipeline import SCENARIO  # noqa: E402


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def read_table(raw: bytes | str, max_rows: int | None = None) -> pd.DataFrame:
    """Read a CSV from bytes or a path (comma, semicolon or tab separated)."""
    src = io.BytesIO(raw) if isinstance(raw, (bytes, bytearray)) else raw
    df = pd.read_csv(src, sep=None, engine="python", nrows=max_rows)
    df.columns = [str(c) for c in df.columns]
    return df


def _find(cols, names):
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in cols:
            return n
        if n.lower() in low:
            return low[n.lower()]
    return None


def to_label(series: pd.Series) -> np.ndarray:
    """Map any label column to 1 (illicit), 0 (normal) or -1 (unknown)."""
    s = series.astype(str).str.strip().str.lower()
    out = np.where(s.isin(UNKNOWN_WORDS), -1, np.where(s.isin(NORMAL_WORDS), 0, 1))
    # numeric labels: anything above 0 is illicit (but Elliptic's "2" is licit)
    return out.astype(int)


def _time_index(df: pd.DataFrame):
    if "year" in df.columns and "day" in df.columns:
        return (pd.to_numeric(df["year"], errors="coerce") * 366
                + pd.to_numeric(df["day"], errors="coerce")).to_numpy(), "year and day"
    col = _find(df.columns, TIME_NAMES)
    if col is None:
        return None, None
    t = pd.to_numeric(df[col], errors="coerce")
    if t.isna().mean() > 0.5:   # text dates
        d = pd.to_datetime(df[col], errors="coerce")
        t = (d - d.min()).dt.days
    return t.to_numpy(float), col


def detect_shape(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    tx_src = {"Account", "src", "from", "sender", "from_address", "source"}
    tx_dst = {"Account.1", "dst", "to", "receiver", "to_address", "target"}
    if cols & tx_src and cols & tx_dst:
        return "transactions"
    return "accounts"


def load_accounts(df: pd.DataFrame, label_col=None, group_col=None, name="Uploaded data") -> dict:
    """One row per wallet/address."""
    label_col = label_col or _find(df.columns, LABEL_NAMES)
    if label_col is None:
        raise ValueError("No label column found. Name it FLAG, label, class or is_fraud.")
    y = to_label(df[label_col])
    t, tcol = _time_index(df)
    group = df[group_col].astype(str).to_numpy() if group_col and group_col in df.columns else None
    skip = {label_col, group_col, tcol, "year", "day"}
    feats = []
    for c in df.columns:
        if c in skip or _is_id(c, df[c]):
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() >= 0.5 and v.nunique() > 1:
            feats.append(c)
    if not feats:
        raise ValueError("No usable number columns were found to learn from.")
    X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    ids = df[_find(df.columns, ["Address", "address", "txId", "account", "wallet"])].astype(str).to_numpy() \
        if _find(df.columns, ["Address", "address", "txId", "account", "wallet"]) else np.arange(len(df)).astype(str)
    return {"name": name, "shape": "accounts", "X": X, "features": feats, "y": y, "t": t,
            "time_col": tcol, "group": group, "group_col": group_col if group is not None else None,
            "edges": None, "ids": ids, "label_col": label_col, "unit": "wallet"}


def load_transactions(df: pd.DataFrame, name="Uploaded payments") -> dict:
    """One row per payment -> wallet behaviour plus a money-flow graph."""
    cols = df.columns
    s_col = _find(cols, ["Account", "src", "from", "sender", "from_address", "source"])
    d_col = _find(cols, ["Account.1", "dst", "to", "receiver", "to_address", "target"])
    a_col = _find(cols, ["Amount Paid", "amount", "Amount", "value", "Amount Received"])
    l_col = _find(cols, ["Is Laundering", "is_laundering", "label", "isFraud", "is_fraud", "FLAG", "class"])
    # Wallet-level labels (e.g. live chain data labelled from sanctions lists)
    wallet_labels = "src_label" in cols and "dst_label" in cols
    if None in (s_col, d_col, a_col) or (l_col is None and not wallet_labels):
        raise ValueError("Payments need sender, receiver, amount and a laundering flag "
                         "(or src_label and dst_label columns).")
    src = df[s_col].astype(str)
    dst = df[d_col].astype(str)
    if "From Bank" in cols and "To Bank" in cols:      # IBM: account ids repeat across banks
        src = df["From Bank"].astype(str) + ":" + src
        dst = df["To Bank"].astype(str) + ":" + dst
    codes, uniq = pd.factorize(pd.concat([src, dst], ignore_index=True))
    n = len(uniq)
    t_raw, _ = _time_index(df)
    t = np.zeros(len(df)) if t_raw is None else t_raw
    t = np.nan_to_num(t - np.nanmin(t))
    if np.nanmax(t) > 60:                                 # bucket into 40 periods
        t = np.floor(40 * t / (np.nanmax(t) + 1e-9))
    pay_c = _find(cols, ["Payment Currency"]); rec_c = _find(cols, ["Receiving Currency"])
    bridge = (df[pay_c] != df[rec_c]).astype(int).to_numpy() if pay_c and rec_c else np.zeros(len(df), int)
    tx = pd.DataFrame({"src": codes[:len(df)], "dst": codes[len(df):],
                       "amount": pd.to_numeric(df[a_col], errors="coerce").fillna(0).to_numpy(),
                       "t": t.astype(int), "bridge": bridge})
    acc = pd.DataFrame(index=range(n))
    if wallet_labels:
        # each wallet keeps its own label: 1 listed, 0 other, -1 unknown (to predict)
        bad = np.full(n, -1)
        both = np.concatenate([to_label(df["src_label"]), to_label(df["dst_label"])])
        np.maximum.at(bad, codes, both)
        l_col = "src_label / dst_label"
    else:
        lab = to_label(df[l_col])
        # a wallet is illicit if it sent or received a laundering payment
        bad = np.zeros(n, int)
        bad[tx.loc[lab == 1, "src"].to_numpy()] = 1
        bad[tx.loc[lab == 1, "dst"].to_numpy()] = 1
    X = model.account_features(acc, tx).to_numpy()
    first_t = pd.concat([tx[["src", "t"]].rename(columns={"src": "a"}),
                         tx[["dst", "t"]].rename(columns={"dst": "a"})]).groupby("a")["t"].min()
    sender = model.funding_sender(acc, tx)
    groups = np.where(sender >= 0, sender, -(np.arange(n) + 1))
    return {"name": name, "shape": "transactions", "X": X, "features": list(model.FEATURES),
            "y": bad, "t": first_t.reindex(range(n)).to_numpy(float), "time_col": "first payment",
            "group": None, "group_col": None, "edges": (tx.src.to_numpy(), tx.dst.to_numpy()),
            "ids": np.asarray(uniq).astype(str), "label_col": l_col, "unit": "wallet",
            "split_groups": groups, "split_group_name": "funding wallet", "n_payments": len(tx)}


def load_elliptic(folder: str, name="Elliptic Bitcoin dataset") -> dict:
    from .elliptic import load
    X, y, t, src, dst = load(folder)
    ok = ~(np.isnan(src.astype(float)) | np.isnan(dst.astype(float)))
    src, dst = src[ok].astype(int), dst[ok].astype(int)
    ids = pd.read_csv(f"{folder}/elliptic_txs_features.csv", header=None, usecols=[0])[0].astype(str).to_numpy()
    return {"name": name, "shape": "elliptic", "X": X, "features": [f"local_{i}" for i in range(X.shape[1])],
            "y": y, "t": t.astype(float), "time_col": "time step", "group": None, "group_col": None,
            "edges": (src, dst), "ids": ids, "label_col": "class", "unit": "transaction"}


def load_any(raw, label_col=None, group_col=None, name="Uploaded data", max_rows=None) -> dict:
    df = read_table(raw, max_rows)
    if detect_shape(df) == "transactions":
        return load_transactions(df, name)
    return load_accounts(df, label_col, group_col, name)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def _graph(n, edges):
    src, dst = edges
    a = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    a = ((a + a.T) > 0).astype(float) + sp.eye(n)
    dinv = sp.diags(1 / np.sqrt(np.asarray(a.sum(1)).ravel()))
    return (dinv @ a @ dinv).tocsr(), a


def _prop(ah, Xs, hops=2):
    out, cur = [Xs], Xs
    for _ in range(hops):
        cur = ah @ cur
        out.append(cur)
    return np.hstack(out)


def _makers(seed):
    gb = dict(max_iter=200, learning_rate=0.08, random_state=seed)
    return {
        "simple": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
        "boost": lambda: HistGradientBoostingClassifier(**gb),
        "graph": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5)),
        "graph_boost": lambda: HistGradientBoostingClassifier(**gb),
    }


def _r(x, k=3):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), k)


def _signals(X, y, names, k=8):
    """Features that differ most between illicit and normal.

    The gap is the difference between the two groups' middle values, divided by
    the spread of the middle half of all values (robust to extreme outliers,
    which are common in crypto amounts)."""
    lab = y >= 0
    Xl, yl = X[lab], y[lab]
    rows = []
    for j, nm in enumerate(names):
        a, b = Xl[yl == 1, j], Xl[yl == 0, j]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) < 3 or len(b) < 3:
            continue
        # robust spread (middle 50% of values), so a few extreme wallets do not hide real gaps
        col = Xl[:, j][~np.isnan(Xl[:, j])]
        spread = np.subtract(*np.percentile(col, [75, 25])) or np.nanstd(col) or 1.0
        gap = (np.median(a) - np.median(b)) / spread
        rows.append({"feature": nm, "gap": round(float(gap), 2),
                     "illicit_median": _r(np.median(a)), "normal_median": _r(np.median(b)),
                     "direction": "higher" if gap > 0 else "lower"})
    rows.sort(key=lambda r: -abs(r["gap"]))
    return rows[:k]


def analyse(ds: dict, seed: int = 0, budget: float = 0.10, max_rows: int = 250_000,
            new: dict | None = None) -> dict:
    """Profile, compare, assess trust and predict. Returns plain JSON-ready data."""
    X_raw, y = ds["X"].astype(float), np.asarray(ds["y"]).astype(int)
    n = len(y)
    rng = np.random.default_rng(seed)
    notes = []
    # keep big uploads within a small server's memory (graphs are kept whole)
    if ds["edges"] is None and n > max_rows:
        keep = np.sort(rng.choice(n, max_rows, replace=False))
        notes.append(f"Large file: a random sample of {max_rows:,} of {n:,} rows was used.")
        ds = {**ds, "X": X_raw[keep], "y": y[keep], "ids": ds["ids"][keep],
              "t": None if ds["t"] is None else ds["t"][keep],
              "group": None if ds["group"] is None else ds["group"][keep]}
        X_raw, y, n = ds["X"], ds["y"], max_rows
    lab = np.where(y >= 0)[0]
    pos = int((y == 1).sum())
    if pos < 10 or (y == 0).sum() < 10:
        raise ValueError("Need at least 10 illicit and 10 normal labelled rows to compare detectors.")

    # ---- profile ---------------------------------------------------------
    miss = np.isnan(X_raw).mean(0)
    profile = {"rows": n, "labelled": int(len(lab)), "illicit": pos,
               "illicit_share": _r(pos / max(1, len(lab)), 4), "unknown": int((y < 0).sum()),
               "features": len(ds["features"]), "missing_share": _r(float(np.isnan(X_raw).mean()), 4),
               "most_missing": [{"feature": ds["features"][j], "share": _r(miss[j])}
                                for j in np.argsort(-miss)[:3] if miss[j] > 0],
               "has_graph": ds["edges"] is not None,
               "links": int(len(ds["edges"][0])) if ds["edges"] is not None else 0,
               "time": ds.get("time_col"), "unit": ds.get("unit", "row"),
               "payments": ds.get("n_payments")}
    signals = _signals(X_raw, y, ds["features"])

    # ---- features ----------------------------------------------------------
    imp = SimpleImputer(strategy="median").fit(X_raw[lab])
    Xi = imp.transform(X_raw)
    scaler = StandardScaler().fit(Xi[lab])
    Xs = np.clip(scaler.transform(Xi), -10, 10)
    feats = {"simple": Xi, "boost": X_raw}
    if ds["edges"] is not None:
        ah, adj = _graph(n, ds["edges"])
        feats["graph"] = feats["graph_boost"] = _prop(ah, Xs)
    makers = _makers(seed)
    names = [m for m in MODEL_NAMES if m in feats]

    # ---- honest splits -----------------------------------------------------
    tr, te = train_test_split(lab, test_size=0.3, random_state=seed, stratify=y[lab])
    splits = {"random": (tr, te)}
    t = ds.get("t")
    if t is not None and np.isfinite(t[lab]).sum() > 0.8 * len(lab):
        tl = np.nan_to_num(t[lab], nan=np.nanmedian(t[lab]))
        cut = np.quantile(tl, 0.7)
        a_tr, a_te = lab[tl <= cut], lab[tl > cut]
        if (y[a_te] == 1).sum() >= 5 and (y[a_tr] == 1).sum() >= 5:
            splits["later time"] = (a_tr, a_te)
    groups, gname = ds.get("split_groups"), ds.get("split_group_name")
    if groups is None and ds["edges"] is not None:
        _, groups = connected_components(adj, directed=False); gname = "connected cluster"
    if groups is not None and len(np.unique(groups[lab])) > 20:
        g_tr, g_te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(lab, y[lab], groups[lab]))
        if (y[lab[g_te]] == 1).sum() >= 5 and (y[lab[g_tr]] == 1).sum() >= 5:
            splits[f"unseen {gname}"] = (lab[g_tr], lab[g_te])

    rows, store = [], {}
    for sname, (a_tr, a_te) in splits.items():
        for m in names:
            mdl = makers[m]().fit(feats[m][a_tr], y[a_tr])
            s = mdl.predict_proba(feats[m][a_te])[:, 1]
            rec, flagged = model.recall_at_budget(y[a_te], s, budget)
            rows.append({"split": sname, "model": m, "label": MODEL_NAMES[m],
                         "pr_auc": _r(average_precision_score(y[a_te], s)),
                         "roc_auc": _r(roc_auc_score(y[a_te], s)),
                         "recall_at_budget": _r(rec), "base_rate": _r(y[a_te].mean())})
            store[(sname, m)] = (mdl, a_te, s, flagged)

    # ---- trust evidence per model -------------------------------------------
    grp = ds.get("group")
    evidence, trust_out = {}, {}
    for m in names:
        r = {x["split"]: x for x in rows if x["model"] == m}
        r_pr = r["random"]["pr_auc"]
        worst = min(x["pr_auc"] for x in r.values())
        ev = {"worst_pr_auc": worst, "split_drop": max(0.0, (r_pr - worst) / max(r_pr, 1e-6)),
              "random_pr_auc": r_pr}
        if "later time" in r:
            ev["drift_drop"] = max(0.0, (r["random"]["recall_at_budget"] - r["later time"]["recall_at_budget"])
                                   / max(r["random"]["recall_at_budget"], 1e-6))
        mdl, a_te, s, flagged = store[("random", m)]
        y_te = y[a_te]
        if grp is not None:
            g_te = grp[a_te]
            neg = y_te == 0
            rates = {g: flagged[neg & (g_te == g)].mean() for g in np.unique(g_te)
                     if (neg & (g_te == g)).sum() >= 20}
            if len(rates) >= 2:
                hi, lo = max(rates.values()), min(rates.values())
                ev["fpr_ratio"] = float(hi / max(lo, 1e-3))
                ev["fpr_by_group"] = {str(k): _r(v) for k, v in rates.items()}
        caught = a_te[flagged & (y_te == 1)]
        if len(caught) >= 5:
            thresh = np.sort(s)[-max(1, int(len(a_te) * budget))]
            normal_mid = np.median(Xs[y == 0], axis=0)
            # evasion: caught launderers copy normal behaviour half-way
            Xc = Xs.copy(); Xc[caught] = 0.5 * Xc[caught] + 0.5 * normal_mid
            ev["evasion_drop"] = float(1 - (mdl.predict_proba(_view(m, Xc, scaler, imp, ds, ah if ds["edges"] is not None else None)[caught])[:, 1] >= thresh).mean())
            # explanation faithfulness: remove the 3 cited reasons vs 3 random features
            ev["faithfulness"] = _faithful(m, mdl, Xs, caught, normal_mid, scaler, imp, ds,
                                           ah if ds["edges"] is not None else None, rng)
        evidence[m] = {k: (_r(v) if isinstance(v, float) else v) for k, v in ev.items()}
        trust_out[m] = trust.assess(ev, SCENARIO)

    best = max(names, key=lambda m: (trust_out[m]["trust_index"], evidence[m]["worst_pr_auc"]))
    missing = [lbl for key, lbl in (("fpr_ratio", "Fairness (add a group column, e.g. region or customer type)"),
                                    ("drift_drop", "Drift (needs a time column)"),
                                    ("evasion_drop", "Evasion test (too few caught cases)"),
                                    ("faithfulness", "Explanation faithfulness (too few caught cases)"))
               if key not in evidence[best]]

    # ---- predict new cases ---------------------------------------------------
    final = makers[best]().fit(feats[best][lab], y[lab])
    predictions, new_check = [], None
    if new is not None:
        Xn_raw = _align(new, ds)
        Xn_i = imp.transform(Xn_raw)
        Xn_s = np.clip(scaler.transform(Xn_i), -10, 10)
        if best in ("graph", "graph_boost"):
            if new.get("edges") is not None:
                Xn = _prop(_graph(len(Xn_s), new["edges"])[0], Xn_s)
            else:
                Xn = _prop(sp.eye(len(Xn_s)).tocsr(), Xn_s)
                notes.append("The new file has no links, so the graph model used each wallet on its own.")
        else:
            Xn = Xn_raw if best == "boost" else Xn_i
        sn = final.predict_proba(Xn)[:, 1]
        yn = np.asarray(new["y"]).astype(int)
        order = np.argsort(-sn)
        predictions = [{"id": str(new["ids"][i]), "score": _r(sn[i]),
                        "known_label": None if yn[i] < 0 else int(yn[i]),
                        "reasons": _reasons(Xn_s[i], scaler, ds["features"], normal_mid=None)} for i in order]
        if (yn >= 0).sum() >= 20 and (yn == 1).sum() >= 3:
            ln = yn >= 0
            rec, _ = model.recall_at_budget(yn[ln], sn[ln], budget)
            new_check = {"rows": int(ln.sum()), "pr_auc": _r(average_precision_score(yn[ln], sn[ln])),
                         "recall_at_budget": _r(rec)}
        source = "new file"
    else:
        unk = np.where(y < 0)[0]
        if len(unk):
            sn = final.predict_proba(feats[best][unk])[:, 1]
            order = np.argsort(-sn)
            predictions = [{"id": str(ds["ids"][unk[i]]), "score": _r(sn[i]), "known_label": None,
                            "reasons": _reasons(Xs[unk[i]], scaler, ds["features"])} for i in order]
            source = "unlabelled rows"
        else:
            mdl, a_te, s, _ = store[("random", best)]
            order = np.argsort(-s)
            predictions = [{"id": str(ds["ids"][a_te[i]]), "score": _r(s[i]), "known_label": int(y[a_te[i]]),
                            "reasons": _reasons(Xs[a_te[i]], scaler, ds["features"])} for i in order]
            source = "held-out test rows (no unlabelled rows to score)"
    k = max(1, int(len(predictions) * budget))

    return {"name": ds["name"], "shape": ds["shape"], "profile": profile, "signals": signals,
            "splits": list(splits), "models": names, "model_labels": {m: MODEL_NAMES[m] for m in names},
            "table": rows, "evidence": evidence, "trust": trust_out, "best": best,
            "missing_evidence": missing, "notes": notes, "budget": budget,
            "predictions": {"source": source, "count": len(predictions), "review_count": k,
                            "top": predictions[:25], "all": predictions, "check": new_check}}


def _view(m, Xs_mod, scaler, imp, ds, ah):
    """Turn (possibly modified) standardised features into model inputs."""
    if m in ("graph", "graph_boost"):
        return _prop(ah, Xs_mod)
    Xi = scaler.inverse_transform(Xs_mod)
    return Xi


def _faithful(m, mdl, Xs, caught, normal_mid, scaler, imp, ds, ah, rng, k=3):
    base = mdl.predict_proba(_view(m, Xs, scaler, imp, ds, ah)[caught])[:, 1]
    d = Xs.shape[1]
    if d <= k:
        return 1.0

    def drop(choose):
        Xc = Xs.copy()
        for i in caught:
            cols = choose(i)
            Xc[i, cols] = normal_mid[cols]
        return float(np.mean(base - mdl.predict_proba(_view(m, Xc, scaler, imp, ds, ah)[caught])[:, 1]))

    cited = drop(lambda i: np.argsort(-np.abs(Xs[i] - normal_mid))[:k])
    rand = np.mean([drop(lambda i: rng.choice(d, k, replace=False)) for _ in range(3)])
    return float(max(0.0, cited) / max(abs(rand), 1e-3))


def _reasons(xs_row, scaler, names, normal_mid=None, k=3):
    """Plain reasons: the features furthest from typical (in standard units)."""
    idx = np.argsort(-np.abs(xs_row))[:k]
    return [f"{names[j]} is {'high' if xs_row[j] > 0 else 'low'}" for j in idx if abs(xs_row[j]) >= 1]


def _align(new: dict, ds: dict) -> np.ndarray:
    """Put the new file's columns in the training order (missing ones left empty)."""
    pos = {f: i for i, f in enumerate(new["features"])}
    out = np.full((len(new["y"]), len(ds["features"])), np.nan)
    for j, f in enumerate(ds["features"]):
        if f in pos:
            out[:, j] = new["X"][:, pos[f]]
    return out


def load_new(raw, ds: dict, name="New data") -> dict:
    """Read a 'new cases' file; labels are optional."""
    df = read_table(raw)
    if ds["shape"] == "transactions" or detect_shape(df) == "transactions":
        return load_transactions(df, name)
    lc = ds.get("label_col")
    if lc not in df.columns:
        df[lc] = "unknown"
    keep = [c for c in df.columns if c in ds["features"] or c == lc
            or _is_id(c) or c in ("year", "day")]
    out = load_accounts(df[keep], lc, None, name)
    return out


def predictions_csv(result: dict) -> str:
    rows = [{"rank": i + 1, "id": p["id"], "risk_score": p["score"],
             "in_review_budget": i < result["predictions"]["review_count"],
             "known_label": p["known_label"], "reasons": "; ".join(p["reasons"])}
            for i, p in enumerate(result["predictions"]["all"])]
    return pd.DataFrame(rows).to_csv(index=False)


def to_json(result: dict) -> dict:
    """A smaller copy for saving (keeps the top 200 predictions)."""
    out = dict(result)
    out["predictions"] = {**result["predictions"], "all": result["predictions"]["all"][:200]}
    return out
