# downstream_cls — does the CpG representation help sample-level classification?
Shared `harness.py` (read its docstring). Per dataset: `prep_<name>.py` builds the arrays, calls `run_all`,
results in `outputs/downstream_cls/<name>/results_seed<seed>.json` + `REPORT.md`.
GPU runs are serialized with: `flock /tmp/claude-1016/gpu.lock python ...` (one GPU process at a time).
