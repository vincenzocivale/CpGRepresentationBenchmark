"""Assembly identity check around every CpG of the array universe (408,399 loci).

Compares the Ensembl GRCh38 top-level FASTA (CpGPT, DeepCpG) with the NCBI GRCh38 no-alt analysis set
(all other models) over [pos-flank, pos+flank], case-insensitive, for every CpG of the universe.
Contig naming: universe 'chr1' -> top-level '1' (chrX->X, chrY->Y, chrM->MT); no-alt uses 'chr1'.
Coordinates: registry `pos` is 1-based (verified below: the base at pos is C followed by G on the + strand
for most loci, tested for both conventions and reported); the window is 1-based inclusive.

Method: per chromosome load both sequences, upper-case, take the positions where they differ (sparse), then
count/attribute differences per CpG window with searchsorted.

  python scripts/hal/assembly_identity_check.py --flanks 500 1000 --out data/registry/assembly_identity
"""
import argparse, json, os
import numpy as np, pandas as pd

TOP = "/data2/home/vcivale/projects/methylation/methylation-fm-benchmark/data/cpgpt/dna_dependencies/genomes/homo_sapiens.GRCh38.dna.toplevel.fa"
NOALT = "/data2/utility/references/genomics/GCA_000001405.15_GRCh38_no_alt_analysis_set.fasta"
REG = "data/cpg/registries/array_cpg_map.parquet"


def load_fai(path):
    d = {}
    for l in open(path + ".fai"):
        n, ln, off, lb, lw = l.rstrip("\n").split("\t")[:5]
        d[n] = (int(ln), int(off), int(lb), int(lw))
    return d


def read_seq(path, fai, name):
    ln, off, lb, lw = fai[name]
    nlines = -(-ln // lb)
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(ln + nlines * (lw - lb))
    a = np.frombuffer(raw, dtype=np.uint8)
    a = a[(a != 10) & (a != 13)][:ln]
    assert a.size == ln, (name, a.size, ln)
    return (a & 0xDF).copy()  # upper-case ASCII letters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flanks", type=int, nargs="+", default=[500, 1000])
    ap.add_argument("--registry", default=REG)
    ap.add_argument("--out", default="data/registry/assembly_identity")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    reg = pd.read_parquet(a.registry)
    fT, fN = load_fai(TOP), load_fai(NOALT)
    rows, per_cpg = [], []
    conv = {"1based_CG": 0, "0based_CG": 0, "n": 0}
    genome_diff = {}
    for chrom, g in reg.groupby("chr", sort=False):
        tname = chrom[3:] if chrom != "chrM" else "MT"
        assert fT[tname][0] == fN[chrom][0], (chrom, fT[tname][0], fN[chrom][0])
        sT, sN = read_seq(TOP, fT, tname), read_seq(NOALT, fN, chrom)
        d = np.flatnonzero(sT != sN)  # 0-based indices of differing bases
        genome_diff[chrom] = int(d.size)
        pos = g["pos"].to_numpy(np.int64)  # 1-based
        # coordinate convention check (on the no-alt sequence)
        i1 = pos - 1
        conv["1based_CG"] += int(((sN[i1] == ord("C")) & (sN[i1 + 1] == ord("G"))).sum())
        conv["0based_CG"] += int(((sN[pos] == ord("C")) & (sN[pos + 1] == ord("G"))).sum())
        conv["n"] += len(pos)
        for fl in a.flanks:
            lo = np.searchsorted(d, (pos - 1 - fl), side="left")   # 0-based window [pos-1-fl, pos-1+fl]
            hi = np.searchsorted(d, (pos - 1 + fl), side="right")
            cnt = hi - lo
            for j in np.flatnonzero(cnt > 0):
                for k in d[lo[j]:hi[j]]:
                    t, n = chr(sT[k]), chr(sN[k])
                    kind = "N_vs_base" if (t == "N") != (n == "N") else ("N_vs_N" if t == "N" else "substitution")
                    per_cpg.append((fl, chrom, int(pos[j]), int(k + 1), int(k + 1 - pos[j]), t, n, kind))
            rows.append(dict(flank=fl, chrom=chrom, n_cpg=len(pos), n_cpg_with_diff=int((cnt > 0).sum()), n_diff_bases_summed_over_cpg=int(cnt.sum())))
        print(chrom, len(pos), "genome-wide diffs on chrom:", d.size, flush=True)
    pc = pd.DataFrame(per_cpg, columns=["flank", "chrom", "cpg_pos", "diff_pos", "offset", "base_ensembl_toplevel", "base_noalt", "kind"])
    pc.to_csv(f"{a.out}/differing_bases.tsv", sep="\t", index=False)
    pr = pd.DataFrame(rows); pr.to_csv(f"{a.out}/per_chrom.tsv", sep="\t", index=False)
    summ = {"toplevel_fasta": TOP, "noalt_fasta": NOALT, "registry": a.registry, "n_cpg": int(len(reg)),
            "coordinate_convention_check": conv, "genome_wide_differing_bases_on_universe_chroms": genome_diff, "flanks": {}}
    for fl in a.flanks:
        p, r = pc[pc.flank == fl], pr[pr.flank == fl]
        summ["flanks"][str(fl)] = {
            "window_bp": 2 * fl + 1, "n_cpg_checked": int(r.n_cpg.sum()), "n_cpg_with_any_diff": int(r.n_cpg_with_diff.sum()),
            "distinct_differing_bases": int(p[["chrom", "diff_pos"]].drop_duplicates().shape[0]),
            "differing_base_instances_summed_over_cpg_windows": int(len(p)),
            "kinds": p.kind.value_counts().to_dict(),
            "abs_offset_min_median_max": ([int(p.offset.abs().min()), float(p.offset.abs().median()), int(p.offset.abs().max())] if len(p) else None)}
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
