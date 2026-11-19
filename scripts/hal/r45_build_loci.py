#!/usr/bin/env python3
"""R45 step 2: coordinates of EPIC-only CpGs (SeSAMe/Zhou hg38 manifests) as extractor input registries.

Output registries have the columns the locus-store builders read (array_cpg_map.parquet layout):
raw_cpg_row, cpg_idx, chr, pos, chr_pos; pos = 1-based cytosine of the CpG on the + strand (= CpG_beg + 1).
cpg_idx = canonical chr_code*1e9+pos (docs/COORDINATE_NATIVE_DATA.md) for the new EPIC-only loci (>= 1e9, cannot collide with legacy
indices); control loci keep the cpg_idx of array_cpg_map (= the key of the stored locus stores). Legacy index of new loci, where one exists, is
in the annotated tsv.

  python scripts/hal/r45_build_loci.py --manifests DIR --out data/derived/r45_loci
DIR holds EPIC.hg38.manifest.tsv.gz and HM450.hg38.manifest.tsv.gz (zhouserver.research.chop.edu/InfiniumAnnotation/20180909/).
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from pyfaidx import Fasta

FASTA = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
REG = "data/cpg/registries/"
AUT = [f"chr{i}" for i in range(1, 23)]
COLS = ["probeID", "CpG_chrm", "CpG_beg", "probe_strand", "MASK_general"]


def stratified(df, n, rng, chroms=AUT):
    """n rows, per-chromosome counts proportional to df (largest remainder), random within chromosome."""
    cnt = df.chr.value_counts().reindex(chroms).fillna(0)
    q = cnt / cnt.sum() * n
    k = q.astype(int)
    k[(q - k).sort_values(ascending=False, kind="stable").index[: n - k.sum()]] += 1
    return pd.concat([df[df.chr == c].sample(int(k[c]), random_state=int(rng.integers(2**31))) for c in chroms if k[c]])


def to_reg(df, idx=None):
    d = df[["chr", "pos"] + (["cpg_idx"] if idx else [])].copy()
    if not idx:
        d["cpg_idx"] = d.chr.str[3:].astype(int) * 1_000_000_000 + d.pos
    d = d.sort_values(["chr", "pos"], key=lambda s: s.str[3:].astype(int) if s.name == "chr" else s).reset_index(drop=True)
    d["chr_pos"] = d.chr + "_" + d.pos.astype(str)
    d.insert(0, "raw_cpg_row", np.arange(len(d)))
    return d[["raw_cpg_row", "cpg_idx", "chr", "pos", "chr_pos"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=17); ap.add_argument("--n-new", type=int, default=60000); ap.add_argument("--n-ctrl", type=int, default=5000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rd = lambda n: pd.read_csv(Path(a.manifests) / f"{n}.hg38.manifest.tsv.gz", sep="\t", usecols=COLS)
    epic, hm = rd("EPIC"), rd("HM450")
    arr = pd.read_parquet(REG + "array_cpg_map.parquet"); wgbs = pd.read_parquet(REG + "wgbs_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"])
    fa = Fasta(FASTA, as_raw=True, sequence_always_upper=True)
    chk = {}

    # coordinate self-check: manifest -> store convention, 20 shared probes (10 per strand) + all shared
    hm = hm.dropna(subset=["CpG_chrm", "CpG_beg"]).assign(pos=lambda d: d.CpG_beg.astype(int) + 1)
    store = set(zip(arr.chr, arr.pos)); hm["in_store"] = [(c, p) in store for c, p in zip(hm.CpG_chrm, hm.pos)]
    sh = hm[hm.in_store]
    chk["shared_450k_probes_in_store"] = int(len(sh)); chk["store_loci"] = len(arr)
    chk["store_loci_hit_by_manifest_pos=beg+1"] = int(arr.set_index(["chr", "pos"]).index.isin(list(zip(hm.CpG_chrm, hm.pos))).sum())
    for off in (0, 2):
        chk[f"alt_offset_beg+{off}_hits"] = int(sum((c, p - 1 + off) in store for c, p in zip(hm.CpG_chrm, hm.pos)))
    s20 = pd.concat([sh[sh.probe_strand == s].sample(10, random_state=a.seed) for s in "+-"])
    ok = [(arr[(arr.chr == r.CpG_chrm) & (arr.pos == r.pos)].shape[0] == 1) and fa[r.CpG_chrm][r.pos - 1 : r.pos + 1] == "CG" for r in s20.itertuples()]
    chk["20_probes"] = {"ids": s20.probeID.tolist(), "all_reproduce_store_and_FASTA_is_CG": bool(all(ok))}
    chk["store_loci_FASTA_CG_rate_sample5000"] = float(np.mean([fa[r.chr][r.pos - 1 : r.pos + 1] == "CG" for r in arr.sample(5000, random_state=a.seed).itertuples()]))
    assert all(ok) and chk["20_probes"]["all_reproduce_store_and_FASTA_is_CG"]

    # EPIC-only pool
    e = epic[epic.probeID.str.startswith("cg")].dropna(subset=["CpG_chrm", "CpG_beg"]).assign(pos=lambda d: d.CpG_beg.astype(int) + 1).rename(columns={"CpG_chrm": "chr"})
    chk["epic_cg_probes_mapped"] = len(e)
    e = e[~e.probeID.isin(hm.probeID)]; chk["after_not_450k_probe_id"] = len(e)
    known = set(zip(arr.chr, arr.pos)) | set(zip(hm.CpG_chrm, hm.pos)); e = e[[(c, p) not in known for c, p in zip(e.chr, e.pos)]]; chk["after_not_450k_coordinate"] = len(e)
    e = e[e.chr.isin(AUT)]; chk["after_autosomal"] = len(e)
    e = e[e.MASK_general.astype(str).str.upper() == "FALSE"]; chk["after_MASK_general_false"] = len(e)
    dup = e.duplicated(["chr", "pos"], keep=False); chk["dropped_shared_coordinate_between_epic_probes"] = int(dup.sum()); e = e[~dup]
    cg = np.array([fa[c][p - 1 : p + 1] == "CG" for c, p in zip(e.chr, e.pos)]); chk["dropped_not_CG_in_FASTA"] = int((~cg).sum()); e = e[cg]
    chk["pool"] = len(e); chk["pool_per_chr"] = e.chr.value_counts().reindex(AUT).astype(int).to_dict()

    rng = np.random.default_rng(a.seed)
    sub = stratified(e, a.n_new, rng)
    tr = arr[arr.chr.isin([f"chr{i}" for i in range(1, 20)])]  # training chromosomes only (chr20-22 are the held-out loci)
    ctl = stratified(tr, a.n_ctrl, rng, AUT[:19])

    pool_r, sub_r, ctl_r = to_reg(e), to_reg(sub), to_reg(ctl, idx=True)
    leg = pd.concat([wgbs, pd.read_parquet(REG + "epic_cpg_map.parquet", columns=["cpg_idx", "chr", "pos"])]).drop_duplicates(["chr", "pos"]).rename(columns={"cpg_idx": "legacy_cpg_idx"})
    chk["pool_with_legacy_idx"] = int(pool_r.merge(leg, on=["chr", "pos"]).shape[0])
    chk["control_idx_equals_store_idx"] = bool(ctl_r.merge(arr, on=["chr", "pos"]).eval("cpg_idx_x == cpg_idx_y").all())
    assert chk["control_idx_equals_store_idx"]
    allr = pd.concat([sub_r, ctl_r]); allr = allr.sort_values(["chr", "pos"], key=lambda s: s.str[3:].astype(int) if s.name == "chr" else s).reset_index(drop=True); allr["raw_cpg_row"] = np.arange(len(allr))
    assert allr.cpg_idx.is_unique and not (set(sub_r.chr_pos) & set(ctl_r.chr_pos))
    pool_r.to_parquet(out / "epic_only_pool.parquet"); sub_r.to_parquet(out / f"epic_only_subset{a.n_new//1000}k_seed{a.seed}.parquet")
    ctl_r.to_parquet(out / f"control_450k_{a.n_ctrl}_seed{a.seed}.parquet"); allr.to_parquet(out / "r45_loci_all.parquet")
    ann = allr.merge(e[["chr", "pos", "probeID", "probe_strand"]], on=["chr", "pos"], how="left"); ann = ann.merge(leg, on=["chr", "pos"], how="left"); ann["set"] = np.where(ann.probeID.notna(), "epic_only_new", "control_450k")
    ann.to_csv(out / "r45_loci_annotated.tsv.gz", sep="\t", index=False)
    pool_probe = pool_r.merge(e[["chr", "pos", "probeID", "probe_strand"]], on=["chr", "pos"]); pool_probe.to_csv(out / "epic_only_pool_probes.tsv.gz", sep="\t", index=False)
    chk.update(n_subset=len(sub_r), n_control=len(ctl_r), n_all=len(allr), subset_per_chr=sub_r.chr.value_counts().reindex(AUT).astype(int).to_dict())
    json.dump(chk, open(out / "r45_loci_selfcheck.json", "w"), indent=1); print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
