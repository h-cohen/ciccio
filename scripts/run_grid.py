#!/usr/bin/env python
"""Run a grid of cells, skipping the ones already finished.

The default grid is the paper's: 5 datasets x 5 class orders x 5 seeds at
``M = 18500``, fused with ``w = 0.75``.  One process runs the cells in order;
``--shard i/n`` splits the grid across ``n`` independent processes (useful to
fill a machine), and ``--device`` selects CPU or a GPU.

Example::

    uv run python scripts/run_grid.py --m 18500 --device cuda:0
    uv run python scripts/run_grid.py --datasets wisdm --m 10000 --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ciccio import branch_g, branch_r, fusion, metrics, protocol  # noqa: E402


def parse_orders(spec: str) -> list[int]:
    return [int(v) for v in str(spec).split(",") if v.strip()]


def parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", default=",".join(metrics.DATASETS))
    p.add_argument("--orders", default="0,1,2,3,4")
    p.add_argument("--seeds", default="0-4")
    p.add_argument("--m", type=int, default=branch_r.LIFT_M)
    p.add_argument("--k", type=int, default=branch_g.K_FIXED)
    p.add_argument("--g-input", default="full", choices=branch_g.G_INPUTS)
    p.add_argument("--fusion", default="z", choices=fusion.FUSIONS)
    p.add_argument("--w", type=float, default=fusion.W)
    p.add_argument("--n-kernels", type=int, default=branch_g.N_KERNELS)
    p.add_argument("--p", type=int, default=branch_g.P_PCA)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--shard", default="0/1",
                   help="only run the shard's slice of the grid, i/n")
    p.add_argument("--dry-run", action="store_true",
                   help="print the grid and exit")
    return p


def cell_key(dataset: str, order: int, seed: int) -> str:
    return f"{dataset}_o{int(order)}_s{int(seed)}"


def is_done(rdir: Path, args) -> bool:
    path = rdir / "metrics.json"
    if not path.is_file():
        return False
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (rec.get("status") == "ok"
            and int(rec.get("m", -1)) == int(args.m)
            and int(rec.get("k", -1)) == int(args.k)
            and str(rec.get("g_input")) == str(args.g_input)
            and str(rec.get("fusion")) == str(args.fusion)
            and float(rec.get("w", -1.0)) == float(args.w)
            and int(rec.get("n_kernels", -1)) == int(args.n_kernels)
            and int(rec.get("p", -1)) == int(args.p)
            and bool((rdir / "scores.npz").is_file()))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    jobs = [(d, o, s) for d in datasets
            for o in parse_orders(args.orders) for s in parse_range(args.seeds)]
    shard, n_shards = (int(v) for v in str(args.shard).split("/"))
    assert 0 <= shard < n_shards >= 1
    jobs = [j for i, j in enumerate(jobs) if i % n_shards == shard]
    out = Path(args.out_dir)
    todo = [j for j in jobs if not is_done(out / cell_key(*j), args)]
    print(f"[grid] {len(jobs)} cells in shard {shard}/{n_shards}, "
          f"{len(todo)} to run (m={args.m}, k={args.k}, g={args.g_input}, "
          f"fusion={args.fusion}, w={args.w:g}, device={args.device})",
          flush=True)
    if args.dry_run:
        for j in todo:
            print("  ", cell_key(*j))
        return 0

    t0 = time.perf_counter()
    failed = []
    for i, (dataset, order, seed) in enumerate(todo, 1):
        t_cell = time.perf_counter()
        try:
            rec = protocol.run_cell(
                dataset, order, seed, m=args.m, k=args.k,
                g_input=args.g_input, kind=args.fusion, w=args.w,
                n_kernels=args.n_kernels, p=args.p, device=args.device)
        except Exception as exc:                       # noqa: BLE001
            failed.append((cell_key(dataset, order, seed), repr(exc)))
            print(f"[grid] {i}/{len(todo)} FAILED {cell_key(dataset, order, seed)}"
                  f": {exc!r}", flush=True)
            continue
        rdir = out / rec["run_id"]
        rdir.mkdir(parents=True, exist_ok=True)
        import numpy as np

        scores = rec.pop("scores")
        y_test = rec.pop("y_test")
        test_task = rec.pop("test_task")
        arrays = {}
        for t, S in enumerate(scores["G"]):
            arrays[f"G_t{t}"] = np.asarray(S, dtype=np.float32)
        for t, S in enumerate(scores["R"]):
            arrays[f"R_t{t}"] = np.asarray(S, dtype=np.float32)
        arrays["y_test"] = np.asarray(y_test, dtype=np.int64)
        arrays["test_task"] = np.asarray(test_task, dtype=np.int64)
        tmp = rdir / "scores.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(rdir / "scores.npz")
        tmp = rdir / "metrics.json.tmp"
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(rdir / "metrics.json")
        print(f"[grid] {i}/{len(todo)} {rec['run_id']} "
              f"A_T={rec['metrics']['final_acc']:.2f} "
              f"({time.perf_counter() - t_cell:.0f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"[grid] finished {len(todo) - len(failed)}/{len(todo)} in "
          f"{elapsed:.0f}s", flush=True)
    for key, err in failed:
        print(f"[grid] failed {key}: {err}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
