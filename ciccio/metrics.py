"""Aggregation of per-run records into per-dataset means, CIs and tables.

A run record has at least ``dataset``, ``order``, ``seed`` and a score column
(``final_acc`` by default, the TSCIL final accuracy ``A_T``).  Reporting is
over the 5 class orders x 5 seeds = 25 runs per dataset:

* per-dataset mean = mean of the 25 runs;
* 95 % CI = ``t(0.975, df=4)`` over the **five order means** (each order mean
  over its 5 seeds);
* the five-dataset mean is the mean over datasets of the order means, with the
  same t interval over its five order-level values.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np
from scipy import stats

DATASETS = ("har", "uwave", "dailysports", "wisdm", "grabmyo")
N_RUNS_PER_DATASET = 25
T_975_DF4 = 2.7764451051977987

#: Reference TSCIL final accuracies reported by the TRACE baseline
#: (Qiao et al., "TRACE: A Comprehensive Benchmark for Continual Learning in
#: Time Series Classification", KDD 2024), used only for the comparison column.
TRACE_REFERENCE = {"har": 90.06, "uwave": 93.22, "dailysports": 98.52,
                   "wisdm": 80.02, "grabmyo": 82.46}
TRACE_MEAN = 88.85


def load_runs(path) -> list[dict]:
    """Read a per-run CSV into typed records."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        if not row:
            continue
        rec = {}
        for k, v in row.items():
            if k in ("dataset", "arm", "device", "g_input", "fusion"):
                rec[k] = v
            elif k in ("order", "seed", "m", "k"):
                rec[k] = int(v)
            else:
                rec[k] = float(v)
        out.append(rec)
    return out


def _order_means(records: list[dict], value: str) -> np.ndarray:
    per_order = defaultdict(list)
    for r in records:
        per_order[int(r["order"])].append(float(r[value]))
    orders = sorted(per_order)
    assert orders, "no records"
    return np.array([np.mean(per_order[o]) for o in orders], dtype=np.float64)


def summarize(records: list[dict], value: str = "final_acc") -> dict:
    """Mean, SD over runs and the 95 % CI over the order means.

    With the full grid (5 orders) the interval is the paper's: ``t`` with
    ``df = 4`` over the five order means.  A partial grid (fewer orders, e.g. a
    lift-width point that shipped only seed 0) uses ``df = n_orders - 1`` and
    reports the count so the table can mark it.
    """
    assert records, "no records"
    values = np.array([float(r[value]) for r in records], dtype=np.float64)
    order_means = _order_means(records, value)
    k = int(order_means.size)
    mean = float(order_means.mean())
    if k < 2:
        return {"n": int(values.size), "n_orders": k, "mean": mean,
                "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "ci_lo": float("nan"), "ci_hi": float("nan"),
                "order_means": order_means}
    se = float(order_means.std(ddof=1) / math.sqrt(k))
    t = T_975_DF4 if k == 5 else float(stats.t.ppf(0.975, k - 1))
    return {"n": int(values.size), "n_orders": k, "mean": mean,
            "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "ci_lo": mean - t * se, "ci_hi": mean + t * se,
            "order_means": order_means}


def by_group(records: list[dict], key: str, value: str = "final_acc") -> dict:
    """``{group: summary}`` for one grouping column (e.g. ``dataset``)."""
    groups = defaultdict(list)
    for r in records:
        groups[r[key]].append(r)
    return {g: summarize(rs, value) for g, rs in sorted(groups.items())}


def dataset_table(records: list[dict], value: str = "final_acc",
                  datasets=DATASETS, reference: dict | None = None) -> dict:
    """Per-dataset summaries plus the five-dataset mean."""
    groups = by_group(records, "dataset", value)
    missing = [d for d in datasets if d not in groups]
    assert not missing, f"no records for {missing}"
    order_level = np.array(
        [[groups[d]["order_means"][i] for d in datasets] for i in range(5)],
        dtype=np.float64).mean(axis=1)
    se = float(order_level.std(ddof=1) / math.sqrt(order_level.size))
    overall = {"mean": float(order_level.mean()),
               "ci_lo": float(order_level.mean() - T_975_DF4 * se),
               "ci_hi": float(order_level.mean() + T_975_DF4 * se)}
    table = {d: dict(groups[d]) for d in datasets}
    if reference is not None:
        for d in datasets:
            table[d]["reference"] = reference.get(d)
    return {"datasets": table, "overall": overall}


def verdict(ci_lo: float, ci_hi: float, reference: float) -> str:
    """WIN if the CI lies above the reference, LOSS below, TIE otherwise."""
    if ci_lo > reference:
        return "WIN"
    if ci_hi < reference:
        return "LOSS"
    return "TIE"


def format_table(table: dict, title: str, value_label: str = "A_T",
                 reference: dict | None = None) -> str:
    """Markdown rendering of one :func:`dataset_table` result."""
    lines = [f"### {title}", "",
             f"| dataset | {value_label} mean | SD | 95% CI |"
             + (" reference | verdict |" if reference else ""),
             "|---|---|---|---|" + ("---|---|" if reference else "")]
    for d, s in table["datasets"].items():
        row = (f"| {d} | {s['mean']:.2f} | {s['sd']:.2f} | "
               f"[{s['ci_lo']:.2f}, {s['ci_hi']:.2f}] |")
        if reference:
            ref = reference[d]
            row += f" {ref:.2f} | {verdict(s['ci_lo'], s['ci_hi'], ref)} |"
        lines.append(row)
    o = table["overall"]
    row = (f"| **mean** | {o['mean']:.2f} | | "
           f"[{o['ci_lo']:.2f}, {o['ci_hi']:.2f}] |")
    if reference:
        ref = TRACE_MEAN
        row += f" {ref:.2f} | {verdict(o['ci_lo'], o['ci_hi'], ref)} |"
    lines.append(row)
    lines.append("")
    return "\n".join(lines)
