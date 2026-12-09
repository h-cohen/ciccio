#!/usr/bin/env python
"""Run one cell: dataset, class order, seed -> metrics.json + scores.npz.

Example::

    uv run python scripts/run.py --dataset wisdm --order 0 --seed 0 --m 18500
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ciccio import branch_g, branch_r, fusion, protocol  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True,
                   choices=("har", "uwave", "dailysports", "wisdm", "grabmyo"))
    p.add_argument("--order", type=int, default=0, help="class order index 0-4")
    p.add_argument("--seed", type=int, default=0, help="split seed 0-4")
    p.add_argument("--m", type=int, default=branch_r.LIFT_M,
                   help="lift width M (default 18500)")
    p.add_argument("--k", type=int, default=branch_g.K_FIXED,
                   help="branch-G GMM components (default 32; K=1 ablation)")
    p.add_argument("--g-input", default="full", choices=branch_g.G_INPUTS,
                   help="branch-G channel arm (default full = the method)")
    p.add_argument("--fusion", default="z", choices=fusion.FUSIONS)
    p.add_argument("--w", type=float, default=fusion.W,
                   help="fusion weight on branch G (z fusion only, default 0.75)")
    p.add_argument("--n-kernels", type=int, default=branch_g.N_KERNELS)
    p.add_argument("--p", type=int, default=branch_g.P_PCA)
    p.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    p.add_argument("--out-dir", default="runs", help="output tree")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    record = protocol.run_cell(
        args.dataset, args.order, args.seed, m=args.m, k=args.k,
        g_input=args.g_input, kind=args.fusion, w=args.w,
        n_kernels=args.n_kernels, p=args.p, device=args.device,
        verbose=not args.quiet)

    rdir = Path(args.out_dir) / record["run_id"]
    rdir.mkdir(parents=True, exist_ok=True)
    scores = record.pop("scores")
    y_test = record.pop("y_test")
    test_task = record.pop("test_task")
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
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(rdir / "metrics.json")

    m = record["metrics"]
    print(f"{record['run_id']} m={record['m']} fusion={record['fusion']} "
          f"w={record['w']:g}: A_T={m['final_acc']:.2f} "
          f"inc={m['avg_inc_acc']:.2f} forget={m['forgetting']:.2f} "
          f"state={m['retained_mib']:.1f} MiB -> {rdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
