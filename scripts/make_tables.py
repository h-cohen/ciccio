#!/usr/bin/env python
"""Rebuild the paper's tables from the per-run CSVs in ``results/``.

No model is rerun: the main table and the memory curve are aggregated from the
stored run records; the K = 1 and branch-G input ablation tables are added when
their record CSVs (``k1_m<M>.csv``, ``ginput_arms_m<M>.csv``) are present in
``results/``.  The fusion-weight sensitivity is recomputed from saved per-step
branch scores (``scores.npz``) when a run tree is available, since it only needs
the two branches' score matrices.

Example::

    uv run python scripts/make_tables.py            # print all tables
    uv run python scripts/make_tables.py --check    # verify the paper means
    uv run python scripts/make_tables.py --scores-dir runs --out tables.md
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ciccio import branch_r, data as tsdata, fusion, metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MAIN_M = 18_500


def _table_main(rows):
    table = metrics.dataset_table(rows, reference=metrics.TRACE_REFERENCE)
    state = {}
    for d, s in table["datasets"].items():
        info = tsdata.dataset_info(d)
        mib_g = float(np.mean([r["retained_mib_G"] for r in rows
                               if r["dataset"] == d]))
        mem = branch_r.memory_accounting(
            m=MAIN_M, n_classes=int(info["n_classes"]),
            d_raw=branch_r.f2_dim(info["channels"]), mib_g_branch=mib_g)
        state[d] = mem["mib_total_state"]
    lines = [f"### Main results, M = {MAIN_M}, fused z-score (w = 0.75)", "",
             "| dataset | A_T mean | SD | 95% CI | reference | verdict | "
             "state (MiB) |",
             "|---|---|---|---|---|---|---|"]
    for d, s in table["datasets"].items():
        ref = metrics.TRACE_REFERENCE[d]
        lines.append(
            f"| {d} | {s['mean']:.2f} | {s['sd']:.2f} | "
            f"[{s['ci_lo']:.2f}, {s['ci_hi']:.2f}] | {ref:.2f} | "
            f"{metrics.verdict(s['ci_lo'], s['ci_hi'], ref)} | {state[d]:.0f} |")
    o = table["overall"]
    lines.append(
        f"| **mean** | {o['mean']:.2f} | | [{o['ci_lo']:.2f}, {o['ci_hi']:.2f}] "
        f"| {metrics.TRACE_MEAN:.2f} | "
        f"{metrics.verdict(o['ci_lo'], o['ci_hi'], metrics.TRACE_MEAN)} | |")
    lines.append("")
    return "\n".join(lines), table


def _table_state(rows):
    lines = [f"### Retained state at M = {MAIN_M} (released solver)", "",
             "| dataset | packed Gram | C + counts + standardiser | "
             "branch G (measured) | total | lift (data-free) |",
             "|---|---|---|---|---|---|"]
    totals = []
    for d in metrics.DATASETS:
        info = tsdata.dataset_info(d)
        mib_g = float(np.mean([r["retained_mib_G"] for r in rows
                               if r["dataset"] == d]))
        mem = branch_r.memory_accounting(
            m=MAIN_M, n_classes=int(info["n_classes"]),
            d_raw=branch_r.f2_dim(info["channels"]), mib_g_branch=mib_g)
        rest = (mem["mib_C"] + mem["mib_labels_counts"]
                + mem["mib_standardizer"])
        totals.append(mem["mib_total_state"])
        lines.append(f"| {d} | {mem['mib_G']:.0f} | {rest:.0f} | {mib_g:.0f} | "
                     f"{mem['mib_total_state']:.0f} | "
                     f"{mem['mib_lift_weights']:.0f} |")
    lines.append(f"| **mean** | | | | {np.mean(totals):.0f} | |")
    lines.append("")
    return "\n".join(lines)


def _table_memory_curve(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["m"])].append(r)
    lines = [f"### Lift-width curve (branch R, w = 0.75)", "",
             "| dataset | M | runs | A_T mean | 95% CI |", "|---|---|---|---|---|"]
    by_m = defaultdict(list)
    for (dataset, m), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        s = metrics.summarize(rs)
        ci = ("-" if not np.isfinite(s["ci_lo"])
              else f"[{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]")
        lines.append(f"| {dataset} | {m} | {s['n']} | {s['mean']:.2f} | {ci} |")
        by_m[m].append(s["mean"])
    for m in sorted(by_m):
        vals = np.asarray(by_m[m], dtype=np.float64)
        if vals.size == len(metrics.DATASETS):
            lines.append(f"| **mean** | {m} | | {vals.mean():.2f} | |")
    lines.append("")
    return "\n".join(lines)


def _table_k1(rows_main, rows_k1):
    main = metrics.by_group(rows_main, "dataset")
    k1 = metrics.by_group(rows_k1, "dataset")
    lines = ["### Ablation: one Gaussian per class (K = 1)", "",
             "| dataset | K = 32 (method) | K = 1 | delta |",
             "|---|---|---|---|"]
    for d in metrics.DATASETS:
        delta = k1[d]["mean"] - main[d]["mean"]
        lines.append(f"| {d} | {main[d]['mean']:.2f} | {k1[d]['mean']:.2f} | "
                     f"{delta:+.2f} |")
    mean_main = float(np.mean([main[d]["mean"] for d in metrics.DATASETS]))
    mean_k1 = float(np.mean([k1[d]["mean"] for d in metrics.DATASETS]))
    lines.append(f"| **mean** | {mean_main:.2f} | {mean_k1:.2f} | "
                 f"{mean_k1 - mean_main:+.2f} |")
    lines.append("")
    return "\n".join(lines)


def _table_g_input(rows_main, rows_arms):
    full = [dict(r, arm="full") for r in rows_main]
    rows = full + rows_arms
    arms = metrics.by_group(rows, "arm")
    names = {"full": "full (method)", "no_whiten": "no whitening",
             "xw": "whitened x only", "x": "x only"}
    order = [a for a in ("full", "no_whiten", "xw", "x") if a in arms]
    lines = ["### Ablation: branch-G input channels", "",
             "| dataset | " + " | ".join(names[a] for a in order) + " |",
             "|---|" + "---|" * len(order)]
    per_arm = defaultdict(list)
    for d in metrics.DATASETS:
        cells = []
        for a in order:
            sub = [r for r in rows if r["arm"] == a and r["dataset"] == d]
            s = metrics.summarize(sub)
            per_arm[a].append(s["mean"])
            cells.append(f"{s['mean']:.2f}")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    means = [f"{np.mean(per_arm[a]):.2f}" for a in order]
    lines.append("| **mean** | " + " | ".join(means) + " |")
    lines.append("")
    return "\n".join(lines)


def _load_scores(path: Path):
    z = np.load(path)
    n_steps = sum(1 for k in z.files if k.startswith("G_t"))
    g = [z[f"G_t{t}"] for t in range(n_steps)]
    r = [z[f"R_t{t}"] for t in range(n_steps)]
    return g, r, z["y_test"], z["test_task"]


def _final_acc(score_g, score_r, y_test, test_task, kind, w=None) -> float:
    T = len(score_g)
    preds = []
    for t in range(T):
        seen = np.unique(y_test[test_task <= t])
        fused = fusion.fuse(kind, score_g[t], score_r[t],
                            w=0.5 if w is None else w)
        preds.append(seen[np.argmax(fused, axis=1)])
    mat = np.full((T, T), np.nan)
    pooled = []
    for t in range(T):
        seen = np.unique(y_test[test_task <= t])
        for s in range(t + 1):
            idx = test_task == s
            mat[t, s] = np.mean(preds[t][idx] == y_test[idx]) * 100.0
        mask = np.isin(y_test, seen)
        pooled.append(np.mean(preds[t][mask] == y_test[mask]) * 100.0)
    return float(mat[T - 1].mean())


def _table_w_sensitivity(scores_dir: Path):
    runs = sorted(p for p in scores_dir.glob("*/metrics.json"))
    runs = [p for p in runs if (p.parent / "scores.npz").is_file()]
    if not runs:
        return ("### Fusion sensitivity\n\nNo saved scores found; run\n"
                "`uv run python scripts/run_grid.py --out-dir runs` and rerun "
                "this script with `--scores-dir runs`.\n")
    import json

    recs = {("z", w): [] for w in fusion.W_GRID}
    recs[("rank", None)] = []
    for p in runs:
        rec = json.loads(p.read_text())
        sg, sr, y_test, test_task = _load_scores(p.parent / "scores.npz")
        for w in fusion.W_GRID:
            recs[("z", w)].append(dict(dataset=rec["dataset"],
                                       order=rec["order"], seed=rec["seed"],
                                       final_acc=_final_acc(
                                           sg, sr, y_test, test_task, "z", w)))
        recs[("rank", None)].append(dict(
            dataset=rec["dataset"], order=rec["order"], seed=rec["seed"],
            final_acc=_final_acc(sg, sr, y_test, test_task, "rank")))
    lines = ["### Fusion sensitivity (from saved scores)", "",
             "| fusion | " + " | ".join(metrics.DATASETS) + " | mean |",
             "|---|" + "---|" * (len(metrics.DATASETS) + 1)]
    for key in list(recs):
        rows = recs[key]
        per_ds = []
        for d in metrics.DATASETS:
            sub = [r for r in rows if r["dataset"] == d]
            per_ds.append(metrics.summarize(sub)["mean"] if sub else float("nan"))
        label = f"rank fusion" if key[0] == "rank" else f"z, w = {key[1]:g}"
        lines.append(f"| {label} | " + " | ".join(f"{v:.2f}" for v in per_ds)
                     + f" | {np.mean(per_ds):.2f} |")
    lines.append("")
    return "\n".join(lines)


def check_expected(table, path: Path) -> list[str]:
    """Compare the rebuilt per-dataset and overall means with ``path``."""
    with open(path, newline="") as fh:
        expected = list(csv.DictReader(fh))
    problems = []
    for row in expected:
        name = row["dataset"]
        want = float(row["mean"])
        if name == "mean":
            got, lo, hi = (table["overall"]["mean"], table["overall"]["ci_lo"],
                           table["overall"]["ci_hi"])
        else:
            s = table["datasets"][name]
            got, lo, hi = s["mean"], s["ci_lo"], s["ci_hi"]
        if abs(got - want) > 0.005:
            problems.append(f"{name}: expected {want:.2f}, got {got:.2f}")
        if abs(lo - float(row["ci_lo"])) > 0.006 or \
                abs(hi - float(row["ci_hi"])) > 0.006:
            problems.append(
                f"{name}: CI [{lo:.2f}, {hi:.2f}] vs "
                f"[{row['ci_lo']}, {row['ci_hi']}]")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--scores-dir", default="")
    p.add_argument("--expected", default=str(RESULTS / "expected.csv"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    results = Path(args.results)

    rows_main = metrics.load_runs(results / f"main_m{MAIN_M}.csv")
    k1_csv = results / f"k1_m{MAIN_M}.csv"
    arms_csv = results / f"ginput_arms_m{MAIN_M}.csv"
    rows_k1 = metrics.load_runs(k1_csv) if k1_csv.is_file() else None
    rows_arms = metrics.load_runs(arms_csv) if arms_csv.is_file() else None
    rows_curve = metrics.load_runs(results / "memory_curve.csv")

    text_main, table = _table_main(rows_main)
    parts = [text_main, _table_state(rows_main), _table_memory_curve(rows_curve)]
    if rows_k1 is not None:
        parts.append(_table_k1(rows_main, rows_k1))
    if rows_arms is not None:
        parts.append(_table_g_input(rows_main, rows_arms))
    if args.scores_dir:
        parts.append(_table_w_sensitivity(Path(args.scores_dir)))
    text = "# Tables\n\n" + "\n".join(parts)

    if args.check:
        problems = check_expected(table, Path(args.expected))
        if problems:
            print("MISMATCH:\n  " + "\n  ".join(problems))
            return 1
        print(f"OK: rebuilt means match {args.expected}")
        o = table["overall"]
        print("  5-dataset mean "
              f"{o['mean']:.2f} [{o['ci_lo']:.2f}, {o['ci_hi']:.2f}]")
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
