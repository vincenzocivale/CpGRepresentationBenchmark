#!/usr/bin/env python3
"""R27 illustration for Fig. 1a: two CpGs in young Alu (AluY) copies with (nearly) identical surrounding sequence but different methylation.

Selection rule (fixed before looking at beta):
1. Candidates: the AluY array CpGs of R27 (rmsk_young family AluY, 841 CpGs); beta from TRAIN patients only (patients.npz 'train').
2. Window = 20 bp + the CpG dinucleotide + 20 bp of the hg38 reference (42 bp; +-50 bp, the first choice, has no eligible pair, see DEVIATION), reverse-complemented when the Alu element is on the - strand
   (the CpG stays at window offsets 20,21). Eligible pair: different chromosomes or > 1 Mb apart, <= 2 EDITS (see deviation) in the window,
   CpG intact (CG) in both, no N, and >= 90% non-missing train-patient beta for both CpGs.
3. Rank eligible pairs by |difference in train mean beta|, descending. Report the number of eligible pairs and the quantiles
   (0.5/0.9/0.99/max) of |delta mean beta|.
4. Output the top 5 pairs plus the pair at the median |delta| (rank = middle of the sorted list).
DEVIATION (decided from pair counts only, before beta was read): with +-50 bp the minimum edit distance between two far AluY windows is 3 (2 pairs at +-30: 5-6; ~150 at +-25 with <= 6) and 0 pairs have <= 2 mismatches; with +-20 bp 51 pairs have <= 2 edits.
So the window is +-20 bp. Mismatches are counted as Levenshtein edits (substitution/insertion/deletion = 1, banded DP, global over the window) because Alu copies differ by small indels that shift the flank;
`--flank` and `--max-mismatch` set window and cutoff.
Outputs outputs/paper_state_info_v1/r27_example/{pairs.csv,sequences.tsv,beta_<rank>.csv,eligible_summary.csv,README.md}. CPU only, no embeddings recomputed.
Out-of-fold mean-beta predictions come from the saved R25 files (r25/oof_<arm>.npz, column 0 = mean beta).   python scripts/hal/r27_alu_example.py
"""
import argparse

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta

import state_info_common as S

ARMS = ["composition", "alphagenome_locus", "ntv3_post_latent_native", "enformer_latent_native", "ntv3_pre_latent_native", "cpgpt_large_locus", "ntv3_v2_pre", "ntv3_v2_post"]  # R58: the v2 arms only where their R25 files exist
FLANK, MIN_NONMISSING, MIN_DIST = 50, 0.9, 1_000_000
RC = str.maketrans("ACGT", "TGCA")
ROOT = S.ROOT
H5 = ROOT / "data/methylation/tcga_array_official_full.h5"
CANCER = "/data2/home/vcivale/projects/methylation/MethylFM/MethylProphetData/parquet/241231-tcga_array/cancer_type.parquet"


def banded_edit(X, Y, k):
    """Levenshtein distance (substitution/insertion/deletion = 1) of row pairs of equal-length uint8/char arrays, exact when <= k, else > k (band 2k+1)."""
    N, L = X.shape; INF = 99; W = 2 * k + 1
    D = np.full((N, W), INF, np.int16); D[:, k:] = np.arange(k + 1)  # row 0: D[0][j] = j, column index d + k
    for i in range(1, L + 1):
        new = np.full((N, W), INF, np.int16)
        for d in range(-k, k + 1):
            jj = i + d
            if jj < 0 or jj > L:
                continue
            c = d + k; best = np.full(N, INF, np.int16)
            if jj >= 1:
                best = D[:, c] + (X[:, i - 1] != Y[:, jj - 1])  # diagonal
            if c + 1 < W:
                best = np.minimum(best, D[:, c + 1] + 1)  # up: skip X[i-1]
            if d > -k and jj >= 1:
                best = np.minimum(best, new[:, c - 1] + 1)  # left: skip Y[jj-1]
            new[:, c] = np.minimum(best, INF)
        D = new
    return D[:, k]


def align(x, y):
    """Full Levenshtein alignment with traceback: returns (x_aligned, y_aligned, marks, edit offsets in x_aligned)."""
    n, m = len(x), len(y); T = np.zeros((n + 1, m + 1), int); T[:, 0] = range(n + 1); T[0, :] = range(m + 1)
    for p in range(1, n + 1):
        for q in range(1, m + 1):
            T[p, q] = min(T[p - 1, q - 1] + (x[p - 1] != y[q - 1]), T[p - 1, q] + 1, T[p, q - 1] + 1)
    p, q, xa, ya = n, m, "", ""
    while p or q:
        if p and q and T[p, q] == T[p - 1, q - 1] + (x[p - 1] != y[q - 1]):
            xa, ya, p, q = x[p - 1] + xa, y[q - 1] + ya, p - 1, q - 1
        elif p and T[p, q] == T[p - 1, q] + 1:
            xa, ya, p = x[p - 1] + xa, "-" + ya, p - 1
        else:
            xa, ya, q = "-" + xa, y[q - 1] + ya, q - 1
    marks = "".join("^" if u != v else " " for u, v in zip(xa, ya))
    return xa, ya, marks, [k for k, c in enumerate(marks) if c == "^"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-mismatch", type=int, default=2); ap.add_argument("--band", type=int, default=6); ap.add_argument("--flank", type=int, default=20); ap.add_argument("--count-only", action="store_true"); a = ap.parse_args(); MAXMM = a.max_mismatch; FLANK = a.flank
    od = S.outdir("r27_example", False); r25 = S.sib(od, "r25")
    U = S.universe(); E = S.rmsk_young(); elem = S.assign_elements(U, E)
    # strand and subfamily of the element (rmsk_young drops the strand column): rejoin on coordinates
    raw = pd.read_csv(S.RMSK, sep="\t", header=None, usecols=[5, 6, 7, 9, 10], names=["chrom", "start", "end", "strand", "rep"]).drop_duplicates(["chrom", "start", "end", "rep"])
    E = E.merge(raw, on=["chrom", "start", "end", "rep"], how="left"); assert E.strand.notna().all()
    t = np.load(ROOT / "outputs/mean_beta_decodability_v1/target_train_mean_beta.npz")
    n_train = len(t["train_rows"]); cnt = pd.Series(t["count"], index=t["cpg_idx"])
    U["frac_nonmissing"] = cnt.reindex(U.cpg_idx).to_numpy() / n_train
    sel = np.flatnonzero((elem >= 0) & (E.family.reindex(np.maximum(elem, 0)).to_numpy() == "AluY"))
    C = U.iloc[sel].reset_index(drop=True).join(E.loc[elem[sel]].reset_index(drop=True).rename(columns={"start": "el_start", "end": "el_end", "rep": "subfamily"})[["subfamily", "el_start", "el_end", "strand"]])
    print("AluY array CpGs:", len(C), flush=True)
    fa = Fasta(str(S.FASTA), as_raw=True, sequence_always_upper=True)
    seqs = []
    for r in C.itertuples():
        w = fa[r.chrom][r.pos - 1 - FLANK:r.pos + 1 + FLANK]
        seqs.append(w.translate(RC)[::-1] if r.strand == "-" else w)
    C["seq"] = seqs
    ok = (C.seq.str.len() == 2 * FLANK + 2) & (C.seq.str[FLANK:FLANK + 2] == "CG") & ~C.seq.str.contains("N") & (C.frac_nonmissing >= MIN_NONMISSING)
    C = C[ok].reset_index(drop=True); print("candidates after CpG-intact / no-N / >=90% non-missing:", len(C), flush=True)
    A = np.array([list(x) for x in C.seq]); n = len(C)
    far = (C.chrom.to_numpy()[:, None] != C.chrom.to_numpy()[None, :]) | (np.abs(C.pos.to_numpy()[:, None] - C.pos.to_numpy()[None, :]) > MIN_DIST)
    i, j = np.where(np.triu(far, 1))
    ham = (A[i] != A[j]).sum(1); ed = banded_edit(A[i], A[j], a.band)
    print("far pairs:", len(i), "| ungapped mismatches <= 2:", int((ham <= 2).sum()), "| edit distance counts:",
          {int(k): int(v) for k, v in zip(*np.unique(ed[ed <= a.band], return_counts=True))}, flush=True)
    if a.count_only: return
    keep = ed <= MAXMM; i, j = i[keep], j[keep]
    P = pd.DataFrame(dict(a=i, b=j, n_edits=ed[keep], n_mismatch_ungapped=ham[keep], abs_delta_mean=np.abs(C["mean"].to_numpy()[i] - C["mean"].to_numpy()[j])))
    P = P.sort_values("abs_delta_mean", ascending=False, kind="stable").reset_index(drop=True); P["rank"] = np.arange(1, len(P) + 1)
    q = P.abs_delta_mean.quantile([0.5, 0.9, 0.99, 1.0]).to_numpy()
    summ = pd.DataFrame(dict(n_alu_y_array_cpgs=[len(sel)], n_candidates=[n], n_far_pairs=[len(ham)], n_far_pairs_ungapped_le2=[int((ham <= 2).sum())], max_edits=[MAXMM], n_eligible_pairs=[len(P)], n_distinct_cpgs_in_pairs=[len(set(i) | set(j))],
                             q50=[q[0]], q90=[q[1]], q99=[q[2]], max=[q[3]]))
    summ.to_csv(od / "eligible_summary.csv", index=False); print(summ.T, flush=True)
    top = pd.concat([P.head(5), P.iloc[[len(P) // 2]].assign(rank=len(P) // 2 + 1)]).reset_index(drop=True)
    top["role"] = ["top"] * 5 + ["median"]

    oof = {}
    for arm in [x for x in ARMS if (r25 / f"oof_{x}.npz").exists()]:
        z = np.load(r25 / f"oof_{arm}.npz"); oof[arm] = pd.Series(z["oof"][:, 0], index=z["cpg_idx"])
    cancer = pd.read_parquet(CANCER).drop_duplicates("Sample").set_index("Sample").Cancer
    with h5py.File(H5) as f:
        names = f["sample_name"][:].astype(str); cols = pd.Series(np.arange(f["cpg_idx"].shape[0]), index=f["cpg_idx"][:])
        tr = np.sort(np.load(ROOT / "outputs/encode_atlas_v1/patients.npz")["train"]); assert (tr == np.sort(t["train_rows"])).all()
        rows, seqrows = [], []
        for _, p in top.iterrows():
            ab = {}
            for s, k in (("A", p.a), ("B", p.b)):
                c = C.iloc[int(k)]; ab[s] = c
                d = dict(rank=p["rank"], role=p.role, side=s, cpg_idx=c.cpg_idx, chrom=c.chrom, pos=c.pos, alu_strand=c.strand, subfamily=c.subfamily,
                         element=f"{c.chrom}:{c.el_start}-{c.el_end}", n_edits=p.n_edits, n_mismatch_ungapped=p.n_mismatch_ungapped, mean_beta=c["mean"], sd_beta=c.sd,
                         frac_nonmissing=c.frac_nonmissing, abs_delta_mean=p.abs_delta_mean)
                d.update({f"oof_mean_{arm}": oof[arm].get(c.cpg_idx, np.nan) for arm in oof}); rows.append(d)
            xa, ya, mark, offs = align(ab["A"].seq, ab["B"].seq); assert len(offs) == p.n_edits or len(offs) >= p.n_edits  # end gaps may add marks
            for s_, al in (("A", xa), ("B", ya)):
                seqrows.append(dict(rank=p["rank"], side=s_, cpg_idx=ab[s_].cpg_idx, seq_oriented=ab[s_].seq, seq_aligned=al, edit_marks=mark,
                                    edit_offsets_in_alignment=",".join(map(str, offs)) or "-"))
            b = [f["beta"][:, cols[ab[s].cpg_idx]][tr] for s in "AB"]
            pid = names[tr]
            pd.DataFrame(dict(patient=pid, project=cancer.reindex(pid).fillna("unknown").to_numpy(), **{f"beta_{s}_{ab[s].cpg_idx}": v for s, v in zip("AB", b)})
                         ).to_csv(od / f"beta_{p['rank']}.csv", index=False)
            print("rank", p["rank"], "done", flush=True)
    pd.DataFrame(rows).to_csv(od / "pairs.csv", index=False)
    pd.DataFrame(seqrows).to_csv(od / "sequences.tsv", sep="\t", index=False)
    (od / "README.md").write_text(f"""# R27 example: same sequence, different methylation (Fig. 1a, left)

Selection rule (fixed before looking at beta):

{__doc__.split("Selection rule (fixed before looking at beta):")[1].split("Outputs")[0].strip()}

## Counts
{summ.T.to_string(header=False)}

|delta mean beta| quantiles over eligible pairs: 0.5 = {q[0]:.3f}, 0.9 = {q[1]:.3f}, 0.99 = {q[2]:.3f}, max = {q[3]:.3f}.
Training patients: {n_train} (mean/SD/non-missing from `target_train_mean_beta.npz` and the beta file; validation/test never read).
Counts by window (far pairs with edit distance <= 6, band 6): +-50: 0, +-40: 0, +-30: 2 (5-6 edits), +-25: 148 (min 3 edits), +-20: 1,487 (<= 2 edits: 51). Ungapped mismatches <= 2: 0 at +-50/40/30/25, 50 at +-20.
Pairs 1-5 are the top by |delta|; the sixth is the median-|delta| pair (its rank is given in `pairs.csv`). The same CpG may appear in several top pairs.
`pairs.csv` carries the out-of-fold mean-beta predictions saved by R25 (chromosome-held-out ridge probe on PCA-512 embeddings; composition = k-mer composition probe). Nothing was recomputed.
`beta_<rank>.csv`: per training patient beta of both CpGs and the TCGA/TARGET cancer type from the MethylProphet `cancer_type.parquet` ('unknown' if absent).
`sequences.tsv`: oriented 42 bp windows (CpG at offsets 20,21 of `seq_oriented`), their Levenshtein alignment (`-` = gap) and `^` marks at substitutions/gaps.
""")


if __name__ == "__main__":
    main()
