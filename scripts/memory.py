#!/usr/bin/env python
"""Report the retained state of the method in MiB.

Branch R keeps the packed upper triangle of the Gram ``G = sum phi phi^T``
(float32, ``(M+1)(M+2)/2`` entries), the cross-product ``C`` (float64,
``(M+1) x n_classes``) and the per-class counts; the ReLU projection matrix is
regenerated from its seed whenever rows are lifted and freed right after --
0 MiB retained, its transient peak reported separately.  Branch G keeps its
per-class GMM parameters plus the PCA basis and the standardiser.

Either print a formula breakdown for a given lift width, or read the measured
breakdown stored in a run's ``metrics.json``.

Example::

    uv run python scripts/memory.py --m 18500 --d-raw 20022 --n-classes 18
    uv run python scripts/memory.py --run runs/wisdm_o0_s0/metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ciccio import branch_r  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="", help="metrics.json of a finished run")
    p.add_argument("--m", type=int, default=branch_r.LIFT_M)
    p.add_argument("--d-raw", type=int, default=0,
                   help="branch-R feature dimension before the lift")
    p.add_argument("--n-classes", type=int, default=0)
    p.add_argument("--g-mib", type=float, default=None,
                   help="measured branch-G state (MiB), if known")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.run:
        rec = json.loads(Path(args.run).read_text())
        mem = rec["memory"]
        rows = [
            ("branch R: packed Gram (fp32)", mem["mib_G"]),
            ("branch R: cross-product C (fp64)", mem["mib_C"]),
            ("branch R: standardiser", mem["mib_standardizer"]),
            ("branch R: MiniRocket parameters", mem["mib_minirocket"] or 0.0),
            ("branch R: labels + counts", mem["mib_labels_counts"]),
            ("branch R total", mem["mib_state_R"]),
            ("branch G total", mem["mib_G_branch"] or 0.0),
            ("total retained state", mem["mib_total_state"]),
            ("lift (regenerated, not retained)", 0.0),
            ("lift transient peak (per lift)", mem["mib_lift_weights"]),
            ("dense Gram reference", mem["mib_G_dense"]),
        ]
        print(f"# {rec.get('run_id', args.run)} (m={rec.get('m')})")
        for label, value in rows:
            print(f"{label:38s} {value:10.2f} MiB")
        return 0

    assert args.d_raw > 0 and args.n_classes > 0, \
        "pass --d-raw and --n-classes (or --run)"
    mem = branch_r.memory_accounting(m=args.m, n_classes=args.n_classes,
                                     d_raw=args.d_raw, mib_g_branch=args.g_mib)
    rows = [
        ("branch R: packed Gram (fp32)", mem["mib_G"]),
        ("branch R: cross-product C (fp64)", mem["mib_C"]),
        ("branch R: standardiser", mem["mib_standardizer"]),
        ("branch R: labels + counts", mem["mib_labels_counts"]),
        ("branch R total (without MiniRocket params)", mem["mib_state_R"]),
        ("lift (regenerated, not retained)", 0.0),
        ("lift transient peak (per lift)", mem["mib_lift_weights"]),
        ("dense Gram reference", mem["mib_G_dense"]),
    ]
    print(f"# formula, m={args.m}, d_raw={args.d_raw}, "
          f"n_classes={args.n_classes}")
    for label, value in rows:
        print(f"{label:46s} {value:10.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
