"""Live public-chain data: Bitcoin and Ethereum payments with open "known bad" labels.

Bitcoin and Ethereum are public ledgers. Google BigQuery keeps free public
copies of both (bigquery-public-data.crypto_bitcoin / crypto_ethereum), so a
Colab notebook can pull real payments for any date range.

Labels come from open lists of wallets that are publicly known to be bad:
  * the US Treasury (OFAC) sanctions list of crypto addresses, read from the
    GitHub mirror github.com/0xB10C/ofac-sanctioned-digital-currency-addresses
    (rebuilt from the official list every day);
  * optionally the Ransomwhere list of ransomware payment addresses
    (api.ransomwhe.re/export), or any list you add yourself.

How the sample is drawn (so the file stays small enough for the app):
  1. every payment to or from a listed wallet in the date range ("hop 1");
  2. a random share of the other payments of those counterparties ("hop 2");
  3. a random background sample of ordinary payments.

How wallets are labelled (an honest reading of open lists):
  * on a list                                  -> 1  (known bad)
  * paid or was paid by a listed wallet        -> unknown: the app predicts these
  * everything else in the sample              -> 0  (not linked to any list)
"Not linked" does not prove a wallet is clean; results are leads for a human
analyst, never findings of wrongdoing.

The output is a CSV in the app's payments layout (src, dst, amount, timestamp,
src_label, dst_label), ready for the Open datasets page or opendata.analyse.
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

OFAC_URL = ("https://raw.githubusercontent.com/0xB10C/ofac-sanctioned-digital-currency-addresses/"
            "lists/sanctioned_addresses_{code}.txt")
CHAIN_CODE = {"ethereum": "ETH", "bitcoin": "XBT"}
RANSOMWHERE_URL = "https://api.ransomwhe.re/export"
ETH_ADDR = re.compile(r"^0x[0-9a-fA-F]{40}$")
BTC_ADDR = re.compile(r"^(bc1[0-9a-z]{8,87}|[13][1-9A-HJ-NP-Za-km-z]{25,39})$")


# ---------------------------------------------------------------------------
# Open "known bad" lists
# ---------------------------------------------------------------------------
def clean_addresses(lines, chain: str) -> list[str]:
    """Keep only well-formed addresses for the chain (Ethereum is lower-cased)."""
    pat = ETH_ADDR if chain == "ethereum" else BTC_ADDR
    out = {ln.strip() for ln in lines if ln and pat.match(ln.strip())}
    if chain == "ethereum":
        out = {a.lower() for a in out}
    return sorted(out)


def ofac_addresses(chain: str, text: str | None = None) -> list[str]:
    """Sanctioned addresses for the chain. Pass ``text`` to use a saved copy."""
    if text is None:
        import requests
        text = requests.get(OFAC_URL.format(code=CHAIN_CODE[chain]), timeout=30).text
    return clean_addresses(text.splitlines(), chain)


def ransomwhere_addresses(chain: str = "bitcoin", data: dict | None = None) -> list[str]:
    """Ransomware payment addresses from Ransomwhere (mostly Bitcoin)."""
    if data is None:
        import requests
        data = requests.get(RANSOMWHERE_URL, timeout=60).json()
    rows = data.get("result", data) if isinstance(data, dict) else data
    want = {"ethereum": "ethereum", "bitcoin": "bitcoin"}[chain]
    return clean_addresses([r.get("address", "") for r in rows
                            if str(r.get("blockchain", "bitcoin")).lower() == want], chain)


# ---------------------------------------------------------------------------
# BigQuery SQL (run in Colab with your Google account; free tier is ample)
# ---------------------------------------------------------------------------
def _date(s: str) -> str:
    return dt.date.fromisoformat(s).isoformat()      # rejects anything that is not a date


def _addr_list(addrs: list[str], chain: str) -> str:
    good = clean_addresses(addrs, chain)
    if not good:
        raise ValueError("No valid addresses to look for.")
    return ", ".join(f"'{a}'" for a in good)


def ethereum_sql(listed: list[str], start: str, end: str, hop2_rate: float = 0.05,
                 background_rate: float = 0.0005, cap: int = 120_000) -> str:
    """Payments around listed wallets, plus a background sample (Ethereum)."""
    return f"""
WITH listed AS (SELECT a FROM UNNEST([{_addr_list(listed, 'ethereum')}]) AS a),
tx AS (
  SELECT `hash` AS tx_hash, from_address AS src, to_address AS dst,
         CAST(value AS FLOAT64) / 1e18 AS amount, block_timestamp AS timestamp
  FROM `bigquery-public-data.crypto_ethereum.transactions`
  WHERE block_timestamp >= TIMESTAMP('{_date(start)}')
    AND block_timestamp <  TIMESTAMP(DATE_ADD(DATE '{_date(end)}', INTERVAL 1 DAY))
    AND receipt_status = 1 AND to_address IS NOT NULL AND value > 0),
hop1 AS (SELECT *, 'hop1' AS part FROM tx
         WHERE src IN (SELECT a FROM listed) OR dst IN (SELECT a FROM listed)),
near AS (SELECT src AS w FROM hop1 UNION DISTINCT SELECT dst FROM hop1),
hop2 AS (SELECT *, 'hop2' AS part FROM tx
         WHERE (src IN (SELECT w FROM near) OR dst IN (SELECT w FROM near))
           AND RAND() < {float(hop2_rate)} LIMIT {int(cap)}),
bg AS (SELECT *, 'background' AS part FROM tx WHERE RAND() < {float(background_rate)} LIMIT {int(cap)})
SELECT * FROM hop1 UNION ALL SELECT * FROM hop2 UNION ALL SELECT * FROM bg
"""


def bitcoin_sql(listed: list[str], start: str, end: str, hop2_rate: float = 0.05,
                background_rate: float = 0.0005, cap: int = 120_000) -> str:
    """Bitcoin payments: the first input address pays each output address.

    Bitcoin has no single sender, so the first input is used as the payer and
    outputs back to the payer (change) are dropped. Amounts are in BTC.
    """
    return f"""
WITH listed AS (SELECT a FROM UNNEST([{_addr_list(listed, 'bitcoin')}]) AS a),
tx AS (
  SELECT t.`hash` AS tx_hash, t.inputs[SAFE_OFFSET(0)].addresses[SAFE_OFFSET(0)] AS src,
         o.addresses[SAFE_OFFSET(0)] AS dst, CAST(o.value AS FLOAT64) / 1e8 AS amount,
         t.block_timestamp AS timestamp
  FROM `bigquery-public-data.crypto_bitcoin.transactions` AS t, UNNEST(t.outputs) AS o
  WHERE t.block_timestamp_month BETWEEN DATE_TRUNC(DATE '{_date(start)}', MONTH)
                                    AND DATE_TRUNC(DATE '{_date(end)}', MONTH)
    AND t.block_timestamp >= TIMESTAMP('{_date(start)}')
    AND t.block_timestamp <  TIMESTAMP(DATE_ADD(DATE '{_date(end)}', INTERVAL 1 DAY))
    AND NOT t.is_coinbase),
pay AS (SELECT * FROM tx WHERE src IS NOT NULL AND dst IS NOT NULL AND src != dst),
hop1 AS (SELECT *, 'hop1' AS part FROM pay
         WHERE src IN (SELECT a FROM listed) OR dst IN (SELECT a FROM listed)),
near AS (SELECT src AS w FROM hop1 UNION DISTINCT SELECT dst FROM hop1),
hop2 AS (SELECT *, 'hop2' AS part FROM pay
         WHERE (src IN (SELECT w FROM near) OR dst IN (SELECT w FROM near))
           AND RAND() < {float(hop2_rate)} LIMIT {int(cap)}),
bg AS (SELECT *, 'background' AS part FROM pay WHERE RAND() < {float(background_rate)} LIMIT {int(cap)})
SELECT * FROM hop1 UNION ALL SELECT * FROM hop2 UNION ALL SELECT * FROM bg
"""


def build_sql(chain: str, listed: list[str], start: str, end: str, **kw) -> str:
    return (ethereum_sql if chain == "ethereum" else bitcoin_sql)(listed, start, end, **kw)


# ---------------------------------------------------------------------------
# Turn query results into the app's payments file
# ---------------------------------------------------------------------------
def to_payments(raw: pd.DataFrame, listed: list[str], chain: str) -> pd.DataFrame:
    """Label each wallet (1 listed / unknown near a listed wallet / 0 other)."""
    df = raw.copy()
    if "tx_hash" in df.columns:
        df = df.drop_duplicates(subset=["tx_hash", "src", "dst", "amount"])
    df = df.dropna(subset=["src", "dst"])
    if chain == "ethereum":
        df["src"] = df["src"].str.lower(); df["dst"] = df["dst"].str.lower()
    bad = set(clean_addresses(listed, chain))
    touch = df["src"].isin(bad) | df["dst"].isin(bad)
    near = (set(df.loc[touch, "src"]) | set(df.loc[touch, "dst"])) - bad

    def lab(w):
        return np.where(w.isin(bad), "1", np.where(w.isin(near), "unknown", "0"))

    out = pd.DataFrame({"src": df["src"].to_numpy(), "dst": df["dst"].to_numpy(),
                        "amount": pd.to_numeric(df["amount"], errors="coerce").fillna(0).round(8),
                        "timestamp": pd.to_datetime(df["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")})
    out["src_label"] = lab(out["src"]); out["dst_label"] = lab(out["dst"])
    return out.sort_values("timestamp").reset_index(drop=True)


def summary(pay: pd.DataFrame) -> dict:
    """Quick counts so you can check the sample before analysing it."""
    w = pd.concat([pay[["src", "src_label"]].set_axis(["w", "l"], axis=1),
                   pay[["dst", "dst_label"]].set_axis(["w", "l"], axis=1)]).drop_duplicates("w")
    return {"payments": len(pay), "wallets": len(w),
            "listed_wallets_active": int((w.l == "1").sum()),
            "wallets_near_listed (to predict)": int((w.l == "unknown").sum()),
            "other_wallets": int((w.l == "0").sum()),
            "from": pay["timestamp"].min(), "to": pay["timestamp"].max()}
