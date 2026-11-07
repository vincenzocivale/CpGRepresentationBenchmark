#!/usr/bin/env python3
"""Enformer track-group ablation: drop a functional track group from enformer_functional_native (5313 cols), then
re-run the fixed TCGA masking benchmark. Only representation.store_h5 differs from enformer_functional__seed*.yaml.
Arms: drop_histone_dnase (the group the regulatory arm is built from), drop_tf, drop_cage, and a random
same-size control for each (seed 0), so any loss is attributable to the group and not to dimensionality."""
import copy, sys
from pathlib import Path
import h5py, numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/cache/representations/enformer_functional_native.h5"
t = pd.read_csv(ROOT / "data/external/enformer_targets_human.txt", sep="\t")  # basenji/calico targets_human.txt
kind, name = t.description.str.split(":").str[0], t.description.str.split(":").str[1]
hist = (kind == "CHIP") & name.str.match(r"^H[1-4]")
G = {"histone_dnase": hist | kind.isin(["DNASE", "ATAC"]),
     "tf": (kind == "CHIP") & ~hist,
     "cage": kind == "CAGE"}
assert sum(m.sum() for m in G.values()) == len(t) == 5313

ARMS = {}
for g, m in G.items():
    ARMS[f"drop_{g}"] = ~m.values
    ARMS[f"drop_rand{int(m.sum())}"] = ~np.isin(np.arange(5313), np.random.default_rng(0).choice(5313, m.sum(), replace=False))

def main():
    only = sys.argv[1:] or list(ARMS)
    with h5py.File(SRC) as f:
        idx, emb = f["cpg_idx"][:], f["embedding"]
        for arm in only:
            keep = ARMS[arm]; out = ROOT / f"data/cache/representations/enformer_ablate_{arm}.h5"
            if not out.exists():
                with h5py.File(out, "w") as o:
                    o["cpg_idx"] = idx
                    d = o.create_dataset("embedding", (len(idx), keep.sum()), dtype="f2")
                    cols = np.flatnonzero(keep)
                    for i in range(0, len(idx), 50000): d[i:i+50000] = emb[i:i+50000][:, cols]
                    o.attrs["kept_track_index"] = cols
            for seed in (42, 17, 97):
                c = yaml.safe_load((ROOT / f"configs/experiments/masking/enformer_functional__seed{seed}.yaml").read_text())
                r = c["representation"]
                r["name"] = f"enformer_ablate_{arm}"; r["store_h5"] = str(out.relative_to(ROOT))
                r["provenance"]["dim"] = int(keep.sum()); r["provenance"]["role"] = "ablation"
                r["source"] = f"enformer_functional_native with {arm} ({int((~keep).sum())} of 5313 tracks removed)"
                c["experiment"]["name"] = f"enformer_ablate_{arm}_s{seed}_m50"
                c["experiment"]["output_root"] = "outputs/enformer_ablation/benchmark"
                p = ROOT / f"configs/experiments/enformer_ablation/{arm}__seed{seed}.yaml"
                p.parent.mkdir(parents=True, exist_ok=True); p.write_text(yaml.safe_dump(c, sort_keys=False))
            print(arm, int(keep.sum()), "kept")

if __name__ == "__main__":
    main()
