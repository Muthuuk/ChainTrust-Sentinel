"""Synthetic two-chain transaction data for ChainTrust Sentinel.

Real crypto anti-money laundering (AML) data such as the Elliptic dataset
cannot be shipped inside a small web app, so this module generates a
labelled, clearly synthetic stand-in. The design follows the idea behind
IBM AMLworld (Altman et al., 2023): simulate ordinary users, then inject
known laundering typologies (fan-out, fan-in, gather-scatter, peel chains
and, from time step 31, cross-chain "chain-hopping").

Three deliberate traps are built in so the trust model has something to find:
  1. Sender shortcut  - a small set of "controller" wallets fund many
     laundering rings, so a model can score well by remembering senders.
  2. Concept drift    - a new typology (chain-hopping) appears late, so
     models trained on early data meet behaviour they never saw.
  3. Fairness trap    - honest users in a remittance-heavy region (region 2)
     naturally fan money out and use bridges, so they look "suspicious".

Every value is generated with a fixed seed so results are repeatable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

T_MAX = 40          # number of time steps (think: weeks)
DRIFT_START = 31    # chain-hopping typology starts here


def _accounts(rng: np.random.Generator, n_a: int, n_b: int) -> pd.DataFrame:
    """Create the account table: id, chain, region and first-active time."""
    n = n_a + n_b
    chain = np.array(["A"] * n_a + ["B"] * n_b)
    # Region 2 is a remittance corridor: honest but busy cross-border users.
    region = rng.choice([0, 1, 2], size=n, p=[0.55, 0.30, 0.15])
    first_t = rng.integers(1, T_MAX + 1, size=n)
    return pd.DataFrame({"account": np.arange(n), "chain": chain,
                         "region": region, "first_t": first_t, "label": 0,
                         "ring": -1, "typology": "none"})


def _normal_tx(rng, acc: pd.DataFrame, per_account: float) -> list[tuple]:
    """Ordinary payments. Region-2 users fan out more and bridge more often."""
    rows = []
    ids = acc["account"].to_numpy()
    chains = acc["chain"].to_numpy()
    regions = acc["region"].to_numpy()
    by_chain = {c: ids[chains == c] for c in ("A", "B")}
    for a in ids:
        k = rng.poisson(per_account * (2.2 if regions[a] == 2 else 1.0))
        t0 = acc.at[a, "first_t"]
        for _ in range(k):
            bridge = rng.random() < (0.25 if regions[a] == 2 else 0.04)
            pool = by_chain["B" if (chains[a] == "A") == bridge else "A"]
            b = int(rng.choice(pool))
            if b == a:
                continue
            t = int(min(T_MAX, t0 + rng.integers(0, 6)))
            amt = float(np.round(rng.lognormal(6.0, 1.6), 2))
            rows.append((a, b, t, amt, int(bridge)))
    return rows


def _ring(rng, acc, controller, members, t, typ, rows):
    """Inject one laundering ring of a given typology among ``members``."""
    chains = acc["chain"].to_numpy()
    big = float(rng.uniform(5_000, 50_000))
    if rng.random() < 0.5:          # half the rings use round sums
        big = float(np.round(big, -2))

    def jit(x):                      # small random noise hides exact splits
        return round(x * rng.uniform(0.85, 1.15), 2)
    m = list(members)
    if typ == "fan_out":
        rows.append((controller, m[0], t, big, 0))
        for b in m[1:]:
            rows.append((m[0], b, t + int(rng.integers(0, 3)), jit(big / (len(m) - 1)), 0))
    elif typ == "fan_in":
        for a in m[:-1]:
            rows.append((controller, a, t, jit(big / (len(m) - 1)), 0))
            rows.append((a, m[-1], t + int(rng.integers(1, 4)), jit(big / (len(m) - 1) * 0.98), 0))
    elif typ == "gather_scatter":
        hub = m[0]
        half = len(m) // 2
        for a in m[1:half]:
            rows.append((controller, a, t, round(big / half, 2), 0))
            rows.append((a, hub, t, round(big / half, 2), 0))
        for b in m[half:]:
            rows.append((hub, b, t + 1, round(big / (len(m) - half), 2), 0))
    elif typ == "peel":
        rows.append((controller, m[0], t, big, 0))
        amt = big
        for a, b in zip(m[:-1], m[1:]):
            amt = round(amt * 0.9, 2)
            rows.append((a, b, t, amt, 0))
    elif typ == "chain_hop":
        # money crosses the bridge, then is split on the other chain
        rows.append((controller, m[0], t, big, 0))
        # mules then hold the money and release it slowly, in odd amounts,
        # so the old "burst" and "round sum" signals no longer help
        for b in m[1:]:
            part = jit(big / (len(m) - 1))
            rows.append((m[0], b, t, part, int(chains[m[0]] != chains[b])))
            for _ in range(int(rng.integers(2, 5))):
                dest = int(rng.integers(0, len(acc)))
                rows.append((b, dest, min(T_MAX, t + int(rng.integers(1, 9))),
                             jit(part / 3), 0))
    return rows


def generate(seed: int = 7, n_a: int = 6000, n_b: int = 4000,
             n_rings: int = 80, n_controllers: int = 12):
    """Return (accounts, transactions) DataFrames for the synthetic world."""
    rng = np.random.default_rng(seed)
    acc = _accounts(rng, n_a, n_b)
    rows = _normal_tx(rng, acc, per_account=3.0)

    controllers = rng.choice(acc["account"].to_numpy(), n_controllers, replace=False)
    free = np.setdiff1d(acc["account"].to_numpy(), controllers)
    rng.shuffle(free)
    chains = acc["chain"].to_numpy()
    free_a = [int(x) for x in free if chains[x] == "A"]
    free_b = [int(x) for x in free if chains[x] == "B"]
    old_types = ["fan_out", "fan_in", "gather_scatter", "peel"]
    for r in range(n_rings):
        t = int(rng.integers(1, T_MAX + 1))
        typ = ("chain_hop" if t >= DRIFT_START and rng.random() < 0.7
               else str(rng.choice(old_types)))
        size = int(rng.integers(5, 12))
        if typ == "chain_hop":   # hub on chain A, mules on chain B
            members = [free_a.pop()] + [free_b.pop() for _ in range(size - 1)]
        else:
            pool = free_a if rng.random() < 0.6 else free_b
            members = [pool.pop() for _ in range(size)]
        controller = int(rng.choice(controllers))
        rows = _ring(rng, acc, controller, members, t, typ, rows)
        acc.loc[members, ["label", "ring", "typology", "first_t"]] = [1, r, typ, t]

    # Honest remittance agents in region 2: they collect family money and
    # send it on across the bridge, often in round sums. Legal, but it
    # looks a lot like laundering to a naive model (the fairness trap).
    regions = acc["region"].to_numpy()
    r2 = [int(x) for x in acc["account"] if regions[x] == 2 and acc.at[x, "label"] == 0
          and x not in set(controllers)]
    for hub in rng.choice(r2, size=int(len(r2) * 0.08), replace=False):
        t = int(rng.integers(1, T_MAX + 1))
        for _ in range(int(rng.integers(4, 9))):
            rows.append((int(rng.integers(0, len(acc))), int(hub), t,
                         float(np.round(rng.uniform(200, 2000), -2)), 0))
        for _ in range(int(rng.integers(3, 7))):
            rows.append((int(hub), int(rng.integers(0, len(acc))), t + int(rng.integers(0, 2)),
                         float(np.round(rng.uniform(300, 3000), -2)), 1))

    tx = pd.DataFrame(rows, columns=["src", "dst", "t", "amount", "bridge"])
    acc["is_controller"] = acc["account"].isin(controllers).astype(int)
    return acc, tx
