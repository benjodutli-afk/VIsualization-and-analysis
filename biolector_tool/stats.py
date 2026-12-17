"""Statistical comparison of replicate groups (GUI-free).

Input is a DataFrame with columns ``Group`` and ``Value`` (one row per well).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

POSTHOC_METHODS = ("Welch t-test", "Mann-Whitney U", "Tukey HSD", "Dunnett (vs control)")
CORRECTIONS = ("Holm", "Bonferroni", "Benjamini-Hochberg", "None")


def stars(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def adjust_pvalues(p: np.ndarray, method: str) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = p.copy()
    ok = np.isfinite(p)
    m = ok.sum()
    if m == 0 or method == "None":
        return out
    pv = p[ok]
    if method == "Bonferroni":
        adj = np.minimum(pv * m, 1.0)
    elif method == "Holm":
        order = np.argsort(pv)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (m - rank) * pv[idx])
            adj[idx] = min(running, 1.0)
    elif method == "Benjamini-Hochberg":
        order = np.argsort(pv)[::-1]
        adj = np.empty(m)
        running = 1.0
        for rank, idx in enumerate(order):
            running = min(running, pv[idx] * m / (m - rank))
            adj[idx] = running
    else:
        raise ValueError(f"Unknown correction: {method}")
    out[ok] = adj
    return out


def _samples(df: pd.DataFrame) -> dict[str, np.ndarray]:
    clean = df.dropna(subset=["Value"])
    return {g: v["Value"].to_numpy(float) for g, v in clean.groupby("Group", sort=False)}


def group_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, x in _samples(df).items():
        rows.append(
            {
                "Group": g,
                "N": len(x),
                "Mean": x.mean(),
                "Std": x.std(ddof=1) if len(x) > 1 else np.nan,
                "Median": np.median(x),
                "Shapiro p": sps.shapiro(x).pvalue if len(x) >= 3 and np.ptp(x) > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def omnibus(df: pd.DataFrame) -> pd.DataFrame:
    """One-way ANOVA and Kruskal-Wallis across groups with at least 2 values."""
    samples = [x for x in _samples(df).values() if len(x) >= 2]
    rows = []
    if len(samples) < 2:
        return pd.DataFrame(columns=["Test", "Statistic", "p", "Significance"])
    for name, fn in (("One-way ANOVA (F)", sps.f_oneway), ("Kruskal-Wallis (H)", sps.kruskal)):
        try:
            res = fn(*samples)
            stat, p = float(res.statistic), float(res.pvalue)
        except ValueError:  # e.g. all values identical
            stat, p = np.nan, np.nan
        rows.append({"Test": name, "Statistic": stat, "p": p, "Significance": stars(p)})
    return pd.DataFrame(rows)


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def pairwise(df: pd.DataFrame, method: str = "Welch t-test", correction: str = "Holm", control: str | None = None) -> pd.DataFrame:
    """Pairwise comparisons. Columns: A, B, MeanA, MeanB, Diff (A-B), p, p_adj, Significance, Hedges g, nA, nB."""
    samples = _samples(df)
    groups = list(samples)
    if method.startswith("Dunnett"):
        if control not in samples:
            raise ValueError("Select a control group for Dunnett's test.")
        pairs = [(g, control) for g in groups if g != control]
    else:
        pairs = list(combinations(groups, 2))

    p = np.full(len(pairs), np.nan)
    if method == "Tukey HSD":
        usable = [g for g in groups if len(samples[g]) >= 2]
        if len(usable) >= 2:
            res = sps.tukey_hsd(*[samples[g] for g in usable])
            idx = {g: i for i, g in enumerate(usable)}
            for k, (a, b) in enumerate(pairs):
                if a in idx and b in idx:
                    p[k] = res.pvalue[idx[a], idx[b]]
    elif method.startswith("Dunnett"):
        usable = [g for g in groups if g != control and len(samples[g]) >= 2]
        if usable and len(samples[control]) >= 2:
            res = sps.dunnett(*[samples[g] for g in usable], control=samples[control])
            pm = dict(zip(usable, res.pvalue))
            for k, (a, _) in enumerate(pairs):
                p[k] = pm.get(a, np.nan)
    else:
        for k, (a, b) in enumerate(pairs):
            xa, xb = samples[a], samples[b]
            if len(xa) < 2 or len(xb) < 2:
                continue
            try:
                if method == "Welch t-test":
                    p[k] = sps.ttest_ind(xa, xb, equal_var=False).pvalue
                elif method == "Mann-Whitney U":
                    p[k] = sps.mannwhitneyu(xa, xb, alternative="two-sided").pvalue
                else:
                    raise ValueError(f"Unknown method: {method}")
            except ValueError as exc:
                if "Unknown method" in str(exc):
                    raise
                p[k] = np.nan

    # Tukey and Dunnett already control the family-wise error rate.
    adj = p.copy() if method in ("Tukey HSD",) or method.startswith("Dunnett") else adjust_pvalues(p, correction)
    rows = []
    for k, (a, b) in enumerate(pairs):
        xa, xb = samples[a], samples[b]
        rows.append(
            {
                "A": a,
                "B": b,
                "MeanA": xa.mean(),
                "MeanB": xb.mean(),
                "Diff (A-B)": xa.mean() - xb.mean(),
                "p": p[k],
                "p_adj": adj[k],
                "Significance": stars(adj[k]),
                "Hedges g": hedges_g(xa, xb),
                "nA": len(xa),
                "nB": len(xb),
            }
        )
    return pd.DataFrame(rows)
