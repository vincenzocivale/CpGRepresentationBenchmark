"""R58: the validation predictions of an arm exist more than once (the Oct 2026 runs and later re-evaluations that drew another panel of masked entries).
The NTv3 2026 readers share the Oct panel, so paired analyses with them keep, per arm, the latest run on exactly that panel (same samples and CpG columns)."""
import glob
from pathlib import Path

import numpy as np

_REF = {}
import os
SEEDS_MS = (17, 42, 97) if os.environ.get('R58_MS') == '1' else None  # R58 multi-seed: the NTv3 2026 readers at the seeds of the 2025 arms


def pick(root, cands, seed):
    """Candidates (file paths) restricted to those on the panel of ntv3_v2_post at this seed (validation, seen, mask 0.50); order kept."""
    if seed not in _REF:
        g = sorted(glob.glob(str(Path(root) / f"outputs/ntv3_v2/masking/benchmark/masking/tcga_array_genomewide/ntv3_v2_post/native_frozen/seed_{seed}/*/evaluation/validation/seen/mask_0.50/predictions.npz")))
        z = np.load(g[-1]); _REF[seed] = (z["sample_index"], z["target_matrix_column"])
    out = []
    for c in cands:
        z = np.load(c)
        if np.array_equal(z["sample_index"], _REF[seed][0]) and np.array_equal(z["target_matrix_column"], _REF[seed][1]):
            out.append(c)
    return out
