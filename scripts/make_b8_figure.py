"""B8 figure from outputs/b8_downstream/*.csv (read-only). Panels: clock MAE (T1, C1 Hannum, S2), T2 pooled endpoints."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs" / "b8_downstream"
COL = {"cpgpt_large_locus": "#0072B2", "deepcpg_dna_locus": "#E69F00", "alphagenome_locus": "#009E73", "enformer_latent_native": "#CC79A7",
       "regulatory_histone_dnase": "#555555", "functional_annotations_pca": "#999999", "prior_fill": "#D55E00", "oracle": "#000000"}
MK = {"regulatory_histone_dnase": "s", "functional_annotations_pca": "^"}


def main():
    t1 = pd.read_csv(OUT / "summary_t1_clock.csv")
    t2 = pd.read_csv(OUT / "summary_t2_ewas_v3.csv")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for k, (clock, sc, title) in enumerate([("C1_hannum", "S2", "T1 Hannum clock, 50-90% of clock CpGs missing"),
                                           ("C1_hannum", "S1", "T1 Hannum clock, clock CpGs fully unobserved")]):
        d = t1[(t1.clock == clock) & (t1.scenario == sc)]
        for arm, g in d.groupby("arm"):
            g = g.sort_values("mask")
            if arm == "oracle":
                ax[k].axhline(g.mae.iloc[0], color="k", ls=":", lw=1.5, label="observed (oracle)")
                continue
            ax[k].errorbar(g["mask"], g.mae, yerr=[g.mae - g.mae_lo, g.mae_hi - g.mae], color=COL.get(arm, "#777"), marker=MK.get(arm, "o"),
                           lw=2 if arm != "prior_fill" else 1.5, ls="--" if arm == "prior_fill" else "-", capsize=2, label=arm)
        ax[k].set_title(title, fontsize=9)
        ax[k].set_xlabel("masked fraction")
        ax[k].set_ylabel("MAE vs chronological age (years)")
        ax[k].set_xticks([0.5, 0.7, 0.9])
    d = t2[(t2.task == "POOLED_13") & (t2.endpoint == "age_association_retained") & (~t2.arm.isin(["oracle", "prior_fill"]))]
    for arm, g in d.groupby("arm"):
        g = g.sort_values("mask")
        ax[2].errorbar(g["mask"], g.value, yerr=[g.value - g.lo, g.hi - g.value], color=COL.get(arm, "#777"), marker=MK.get(arm, "o"), lw=2,
                       capsize=2, label=arm)
    ax[2].axhline(1, color="k", ls=":", lw=1.5)
    ax[2].axhline(0, color=COL["prior_fill"], ls="--", lw=1.5)
    ax[2].set_title("T2 EWAS-v3 loci (13 sets pooled): age association retained", fontsize=9)
    ax[2].set_xlabel("context size (m=0.5/0.7/0.9)")
    ax[2].set_ylabel("corr. with observed age-association vector")
    ax[2].set_xticks([0.5, 0.7, 0.9])
    ax[0].legend(fontsize=7, frameon=False)
    fig.suptitle("B8 applied analysis (GSE40279 validation, n=66, frozen in-cohort best.pt; supplementary)", fontsize=10)
    fig.savefig(OUT / "b8_downstream.png", dpi=200)
    fig.savefig(OUT / "b8_downstream.pdf")


if __name__ == "__main__":
    main()
