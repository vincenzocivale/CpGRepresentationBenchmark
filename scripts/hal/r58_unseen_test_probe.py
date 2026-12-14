#!/usr/bin/env python3
"""R58 item 8b (TEST, GATED): held-out chr20-22 readers of the NTv3 2026 arms on the 918 TEST patients with the global, probe and oracle prior (seed 17),
the rows the 2025 table has (r42_test_eval.py) and the 2026 table of R55 lacks (global prior only). A SECOND read of the TEST split of the same readers:
needs Vincenzo's explicit ok in R58_TEST_OK="<who/when>"; refuses to overwrite. Reads the probe cache of r58_unseen_probe_prior.py (never refitted here).
  --view validation  dry run (no ok needed): reproduces the stored validation numbers, writes test_eval_probe_oracle/dryrun_validation/
  --view test        R58_TEST_OK=... python scripts/hal/r58_unseen_test_probe.py --view test
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r42_test_eval as T  # noqa: E402
import r58_ms  # noqa: E402  (R58_MS=1: NTv3-pre-2026 at seeds 17/42/97 like the 2025 arm; NTv3-post had seed 17 only; outputs in test_eval_probe_oracle_ms)

R = T.R
R.BENCH = R.ROOT / "outputs/ntv3_v2/unseen_chr20_22/benchmark/masking/tcga_array_genomewide"
R.OUT = R.ROOT / "outputs/ntv3_v2/unseen_chr20_22/probe_prior"
R.ARMS = ["ntv3_v2_pre", "ntv3_v2_post"]
T.OUTDIR = r58_ms.sfx(R.ROOT / "outputs/ntv3_v2/unseen_chr20_22/test_eval_probe_oracle")
T.SEEDS_BY_ARM = {"ntv3_v2_pre": (17, 42, 97) if r58_ms.MS else (17,), "ntv3_v2_post": (17,)}

if __name__ == "__main__":
    if "test" in sys.argv and not os.environ.get("R58_TEST_OK", "").strip():
        sys.exit("TEST split refused: set R58_TEST_OK='<who/when authorised>' only after Vincenzo's explicit ok")
    T.main()
