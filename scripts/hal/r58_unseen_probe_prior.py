#!/usr/bin/env python3
"""R58 item 8a: held-out chr20-22 probe-prior and oracle rows (VALIDATION patients, CPU) for the NTv3 2026 readers (seed 17).
Wrapper over r10_probe_prior_eval.py (same code, same self-check against the stored unseen_locus metrics): the benchmark folder, output folder and arms are swapped.
The ridge probe (embedding -> train-patient mean beta) is fitted on the reader's train loci only (no chr20-22 beta) and cached as probe_<arm>.npz in the output folder
(the 'train-only probe cache' that r58_unseen_test_probe.py reads for the test rows). Writes outputs/ntv3_v2/unseen_chr20_22/{probe_prior/,summary_probe_prior.csv}.
  python scripts/hal/r58_unseen_probe_prior.py [--smoke]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_probe_prior_eval as R  # noqa: E402

R.BENCH = R.ROOT / "outputs/ntv3_v2/unseen_chr20_22/benchmark/masking/tcga_array_genomewide"
R.OUT = R.ROOT / "outputs/ntv3_v2/unseen_chr20_22/probe_prior"
R.ARMS = ["ntv3_v2_pre", "ntv3_v2_post"]

if __name__ == "__main__":
    R.main()
    if "--smoke" not in sys.argv and R.SEED == 17:  # same table the test script merges against (columns of the 2025 summary_probe_prior.csv + seed); seeds 42/97 (R58_MS): unseen_loci_summary.py with UNSEEN_WRITE
        pd.read_csv(R.OUT / "results.csv").assign(seed=17).to_csv(R.OUT.parent / "summary_probe_prior.csv", index=False)
