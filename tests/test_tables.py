"""The paper's main table is reproduced from the stored run records."""

from pathlib import Path

import numpy as np
import pytest

from ciccio import branch_r, data as tsdata, metrics

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_main_table_matches_expected_means():
    rows = metrics.load_runs(RESULTS / "main_m40000.csv")
    table = metrics.dataset_table(rows, reference=metrics.TRACE_REFERENCE)
    expected = {r["dataset"]: float(r["mean"])
                for r in metrics.load_runs(RESULTS / "expected.csv")}
    for name, want in expected.items():
        got = (table["overall"]["mean"] if name == "mean"
               else table["datasets"][name]["mean"])
        assert got == pytest.approx(want, abs=0.005), name
    for d in metrics.DATASETS:
        assert table["datasets"][d]["n"] == 25
        assert table["datasets"][d]["ci_lo"] < table["datasets"][d]["ci_hi"]
        assert table["datasets"][d]["reference"] == metrics.TRACE_REFERENCE[d]


def test_every_dataset_row_has_the_expected_feature_dimension():
    rows = metrics.load_runs(RESULTS / "main_m40000.csv")
    for d in metrics.DATASETS:
        info = tsdata.dataset_info(d)
        C = int(info["channels"])
        assert branch_r.f2_dim(C) == 2 * 84 * 119 + 8 * C + C * (C + 1) // 2
    # the reported retained state is dominated by the packed Gram
    mem = branch_r.memory_accounting(m=40_000, n_classes=18, d_raw=20022)
    assert np.isclose(mem["mib_G"], 40_001 * 40_002 / 2 * 4 / 2 ** 20)
    assert mem["mib_G"] > 100 * mem["mib_C"]
