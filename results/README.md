# Per-run records

One row per run: `dataset, order, seed` and the final TSCIL accuracy `A_T`
(`final_acc`), the average incremental accuracy and the forgetting of the fused
method.  These files let `scripts/make_tables.py` rebuild every table without
rerunning a model.

| file | configuration | runs |
|---|---|---|
| `main_m40000.csv` | method (`M = 40000`, `w = 0.75`, `K = 32`, full branch-G input) | 125 (25 per dataset) |
| `k1_m40000.csv` | `K = 1`: one Gaussian per class | 125 |
| `ginput_arms_m40000.csv` | branch-G input ablations (`no_whiten`, `xw`, `x`) at `M = 40000` | 375 |
| `memory_curve.csv` | lift-width curve, seed 0 | as finished |
| `expected.csv` | per-dataset and five-dataset means checked by `make_tables.py --check` | - |

`retained_mib_G` is the measured branch-G state of that run (MiB).  The
branch-R state is not stored per run because it is a closed-form function of
the lift width and the feature dimension; `scripts/make_tables.py` recomputes it
with `ciccio.branch_r.memory_accounting`, and `scripts/memory.py` prints the
breakdown.

Regenerate the lift-width curve (all cells, seeds 0-4):

```bash
for m in 2500 5000 10000 20000; do
  uv run python scripts/run_grid.py --m "$m" --seeds 0 --out-dir runs
done
```

then re-run `scripts/make_tables.py`.

The per-run `metrics.json` and `scores.npz` files of a fresh grid land in
`runs/<dataset>_o<order>_s<seed>/`; `scores.npz` holds the two branches'
per-step score matrices (`G_t*`, `R_t*`, float32), the test labels (`y_test`)
and the task index of every test row (`test_task`), which is all the
fusion-weight sensitivity needs.
