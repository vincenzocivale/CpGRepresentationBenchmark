#!/usr/bin/env python3
"""Run one B1/B2 baseline arm through the UNMODIFIED `scripts/run_masking_benchmark.py`.

Only difference: if `representation.locus_adapter` is set (learnable per-locus lookup), the reconstructor built by the
benchmark script gets its locus adapter swapped via `representations.baselines.apply_locus_adapter_hook`. Without that key this
wrapper is a pure pass-through (same model, loss, splits, optimizer budget). Usage identical to run_masking_benchmark.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_masking_benchmark as rmb

from cpg_repr_benchmark.config import load_config
from cpg_repr_benchmark.representations.baselines import apply_locus_adapter_hook

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--config", type=Path)
cfg_path = p.parse_known_args()[0].config
rep_cfg = load_config(cfg_path)["representation"]
_Base = rmb.MaskedMethylomeReconstructor


class _Hooked(_Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        apply_locus_adapter_hook(self, rep_cfg)


rmb.MaskedMethylomeReconstructor = _Hooked

if __name__ == "__main__":
    rmb.main()
