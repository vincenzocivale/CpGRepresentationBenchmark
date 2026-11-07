#!/usr/bin/env python3
"""Draft main-text figures (4-figure story), read from frozen CSVs under outputs/. No experiment is run.

Fig1 construction + feature-family selection | Fig2 biology (FANTOM5/Micro-C/RT) | Fig3 EWAS, all 3 arms | Fig4 reconstruction
Writes paper/figures/figN_*.{pdf,png}. Early draft: styling is shared via the constants below.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyBboxPatch

O = Path("outputs")
HD, CP, DC = "regulatory_histone_dnase", "cpgpt_large_locus", "deepcpg_dna_locus"
# order and colours are shared by every figure (Okabe-Ito)
ARMS = {HD: ("Histone+DNase", "#0072B2"), CP: ("CpGPT-large", "#D55E00"), DC: ("DeepCpG-DNA", "#E69F00")}
# AlphaGenome is a POST-HOC arm (outside the frozen 3-arm protocols): drawn only when its own output files exist, never mixed into frozen CSVs.
AG = "alphagenome_locus"
AG_STYLE = ("AlphaGenome (post-hoc)", "#CC79A7")
# Post-hoc sequence-to-function LATENT arms (raw native embeddings, no SVD/PCA); drawn only where their own output files exist.
NEW = {"enformer_latent_native": ("Enformer latent (post-hoc)", "#117733"), "sei_latent_native": ("Sei latent (post-hoc)", "#AA4499"),
       "ntv3_post_latent_native": ("NTv3-post latent (post-hoc)", "#332288"), "ntv3_pre_latent_native": ("NTv3-pre latent (post-hoc)", "#888888")}
RAW = "regulatory_raw2492"
RAW_STYLE = ("Histone+DNase (raw 2,492)", "#0072B2")  # measured reference baseline (policy 2026-10-07)
SVD_STYLE = ("Histone+DNase SVD-256 (ablation)", "#56B4E9")  # frozen compact variant; drawn only with --svd-ablation
DIMCTRL = O / "biological_validation_v2/posthoc_dimcontrol"
SVD_ABLATION = False  # set from --svd-ablation
FDN = O / "bioval_v2_posthoc_foundation"
FEW = O / "ewas_v3_posthoc_foundation"
BV_PRIMARY = {"fantom5_membership": "auroc_oof_bg_enh5k", "microc_H1_intra10kb": "auroc_contact_vs_noncontact", "rt_consensus": "spearman_oof_consensus"}
PH = O / "posthoc_alphagenome_figures"  # per-figure post-hoc CSVs: fig2_primary.csv, fig4_tcga.csv, fig4_external.csv (+ ewas below)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "axes.titlesize": 9, "axes.titleweight": "bold"})


def _save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def _panel(ax, letter):
    ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- Fig 1
def fig1(out):
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.45, 1], hspace=0.5, wspace=0.9)
    # A: schematic
    ax = fig.add_subplot(gs[0, :]); ax.axis("off"); _panel(ax, "A")
    ax.set(xlim=(0, 100), ylim=(0, 30))
    boxes = ["CpG locus", "1,959 Histone +\n533 DNase tracks", "Binary\noverlap vector", "Global\nTruncatedSVD", "256-D\nembedding"]
    xs = np.linspace(1, 81, 5)
    for x, t in zip(xs, boxes):
        ax.add_patch(FancyBboxPatch((x, 13), 17, 12, boxstyle="round,pad=0.4", fc="#E8F1F8" if t != boxes[-1] else "#0072B2", ec="#0072B2"))
        ax.text(x + 8.5, 19, t, ha="center", va="center", fontsize=7.5, color="white" if t == boxes[-1] else "black")
    for x in xs[:-1]:
        ax.annotate("", (x + 19.2, 19), (x + 17.8, 19), arrowprops=dict(arrowstyle="->", color="0.3"))
    for x, t in zip((12, 40, 68), ("patient-independent", "no methylation input", "no phenotype labels")):
        ax.text(x + 8, 6, t, ha="center", fontsize=6.5, style="italic", color="0.35",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75"))
    # B: % MSE reduction vs context-only (50% masking, mean of 3 seeds)
    d = pd.read_csv(O / "encode_atlas_v1/reconstruction_metrics.csv")
    d = d[(d.stage == "confirm") & (d.view == "seen") & ~d.ood & ~d.pilot & (d.mask_fraction == 0.5)]
    mse = d.groupby(["arm", "seed"]).mse.mean().unstack()
    rows = [("add/target/H3K4me3", "+ H3K4me3"), ("add/assay/Histone ChIP-seq", "Histone"),
            ("full", "Full functional"), ("drop/assay/Histone ChIP-seq", "Full − Histone")]
    red = {a: 100 * (1 - mse.loc[a] / mse.loc["context_only"]) for a, _ in rows}
    ax = fig.add_subplot(gs[1, 0]); _panel(ax, "B")
    ax.barh(range(len(rows)), [red[a].mean() for a, _ in rows], color="#0072B2", height=.6)
    for i, (a, _) in enumerate(rows):
        ax.plot(red[a], [i] * len(red[a]), "o", ms=2.5, color="0.2")
        ax.text(red[a].max() + .9, i, f"{red[a].mean():.1f}%", va="center", fontsize=8)
    ax.axvline(0, color="0.3", lw=.8)
    ax.set(yticks=range(len(rows)), yticklabels=[r[1] for r in rows], xlim=(0, 27),
           xlabel="MSE reduction vs Context only (%)\n(50% masking; dots = seeds)", title="Which information matters?")
    ax.invert_yaxis()
    # C: paired relative dMSE
    p = pd.read_csv(O / "regulatory_confirm_v1/analysis/paired_contrasts.csv")
    p = p[p.metric == "mse"]
    steps = [("regulatory_histone", "regulatory_histone_dnase", "Histone →\nHistone+DNase", "+533 DNase tracks"),
             ("regulatory_histone_dnase", "regulatory_clean", "Histone+DNase →\n+ TF", "+1,673 TF tracks")]
    ax = fig.add_subplot(gs[1, 1]); _panel(ax, "C")
    for i, (a, b, lab, note) in enumerate(steps):
        v = -100 * p[(p.reference == a) & (p.alternative == b)].groupby("seed").relative.mean()
        ax.bar(i, v.mean(), color="#0072B2", width=.55)
        ax.plot([i] * len(v), v, "o", ms=2.5, color="0.2")
        ax.text(i, v.max() + .08, f"{v.mean():.2f}%", ha="center", fontsize=8)
        ax.text(i, -.28, note, ha="center", fontsize=7, style="italic", color="0.35")
    ax.set(xticks=range(2), xticklabels=[s[2] for s in steps], ylim=(-.4, 2.3), ylabel="MSE reduction (%)\n(dots = seeds)",
           title="Why Histone+DNase?")
    ax.axhline(0, color="0.3", lw=.8)
    _save(fig, out, "fig1_construction")


# ---------------------------------------------------------------- Fig 2
def _arms(ag, extra=None):
    return {**ARMS, **({AG: AG_STYLE} if ag else {}), **(extra or {})}


def _base_arms():
    """Raw 2,492-track Histone+DNase is the measured baseline; frozen SVD-256 only as optional ablation."""
    return {RAW: RAW_STYLE, **({HD: SVD_STYLE} if SVD_ABLATION else {}), CP: ARMS[CP], DC: ARMS[DC]}


def _raw_bioval():
    """Same primary stats as _foundation_bioval for the raw-2492 arm (identical frozen protocol, post-hoc run under dimcontrol)."""
    import json
    rows = []
    for ep, stat in BV_PRIMARY.items():
        v = json.loads((DIMCTRL / RAW / "endpoints" / f"{ep}.json").read_text())["stats"][stat]
        rows.append({"endpoint": ep, "arm": RAW, "value": v["value"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]})
    return pd.DataFrame(rows)


def _foundation_bioval():
    """Primary stat per (endpoint, new arm) from whatever bioval JSONs exist; missing endpoints are simply absent."""
    import json
    rows = []
    for arm in NEW:
        for ep, stat in BV_PRIMARY.items():
            f = FDN / arm / "endpoints" / f"{ep}.json"
            if f.exists():
                v = json.loads(f.read_text())["stats"][stat]
                rows.append({"endpoint": ep, "arm": arm, "value": v["value"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]})
    return pd.DataFrame(rows)


def _foundation_ewas():
    fs = {a: FEW / a / "posthoc_results.csv" for a in NEW}
    return pd.concat([pd.read_csv(f).assign(arm=a) for a, f in fs.items() if f.exists()], ignore_index=True) if any(f.exists() for f in fs.values()) else None


def _raw2492_tcga():
    """Post-hoc TCGA validation arms (raw Histone+DNase + new latent arms): per-run MSE at every mask fraction, taken from the
    phase-1 table (complete runs only, verify_* excluded). Regenerate it with scripts/analyze_reconstruction_phase1.py."""
    f = O / "reconstruction_phase1_analysis/metrics_all_masks_per_run.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d.arm.isin([RAW, *NEW])]
    d = d.sort_values("run").drop_duplicates(["arm", "seed", "mask"], keep="last")
    return d.rename(columns={"mask": "mask_fraction"})[["arm", "seed", "mask_fraction", "mse"]] if len(d) else None


def _extra(path):
    return pd.read_csv(path) if Path(path).exists() else None


def _legend(fig, arms=ARMS):
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in arms.values()], [n for n, _ in arms.values()],
               loc="lower center", ncol=min(len(arms), 4), frameon=False, bbox_to_anchor=(.5, -.06 - .07 * ((len(arms) - 1) // 4)), fontsize=8)


def fig2(out):
    d = pd.read_csv(O / "biological_validation_v2/bioval-v2-protocol-freeze-v1/report/summary_primary.csv")
    d["arm"] = d.arm.replace({"regulatory_histone_dnase_v1": HD})
    ag = _extra(PH / "fig2_primary.csv")  # columns as summary_primary.csv, arm == alphagenome_locus
    if ag is not None:
        d = pd.concat([d, ag], ignore_index=True)
    d = pd.concat([d, _raw_bioval()], ignore_index=True)
    nf = _foundation_bioval()
    if len(nf):
        d = pd.concat([d, nf], ignore_index=True)
    arms = {**_base_arms(), **({AG: AG_STYLE} if ag is not None else {}), **{a: v for a, v in NEW.items() if a in set(nf.arm)}}
    # (endpoint, title, ylabel, reference line, axis floor)
    panels = [("fantom5_membership", "Enhancer identity", "AUROC (dashed = chance)", 0.5, 0.5),
              ("microc_H1_intra10kb", "3D chromatin contacts", "AUROC (dashed = chance)", 0.5, 0.5),
              ("rt_consensus", "Replication timing", "Out-of-fold Spearman ρ", 0.0, 0.0)]
    fig, axes = plt.subplots(1, 3, figsize=(7.5 + 0.35 * (len(arms) - 4), 2.7))
    for ax, (ep, title, yl, ref, floor), L in zip(axes, panels, "ABC"):
        g = d[d.endpoint == ep].set_index("arm")
        for i, (arm, (_, c)) in enumerate(arms.items()):
            if arm not in g.index:  # endpoint not (yet) available for this post-hoc arm
                ax.text(i, floor, "n/a", ha="center", va="bottom", fontsize=6, color="0.4", rotation=90)
                continue
            r = g.loc[arm]
            ax.bar(i, r.value - floor, bottom=floor, color=c, width=.65, hatch="//" if arm == HD else None, yerr=[[r.value - r.ci_lo], [r.ci_hi - r.value]], capsize=2)
            ax.text(i, r.ci_hi, f"{r.value:.3f}", ha="center", va="bottom", fontsize=7)
        ax.axhline(ref, color="0.3", ls="--", lw=.8)
        ax.set(xticks=[], xlim=(-.6, len(arms) - .4), ylabel=yl, title=title, ylim=(floor, g.ci_hi.max() * 1.08))
        _panel(ax, L)
    _legend(fig, arms)
    _save(fig, out, "fig2_biology" + ("_svd_ablation" if SVD_ABLATION else ""))


# ---------------------------------------------------------------- Fig 3
# Exact prospective EWAS-v3 panel; no filtering/ordering by representation performance.
EWAS_LABELS = {
    "melanoma": "Melanoma vs nevi", "oral_pharyngeal_scc": "Oral/pharyngeal SCC",
    "breast_cancer": "Breast cancer (prevalent)",
    "colorectal_cancer": "Colorectal cancer (prevalent)",
    "lung_cancer": "Lung cancer (incident)", "ibd_family": "Crohn's disease",
    "rheumatoid_arthritis": "Rheumatoid arthritis", "psoriasis": "Psoriasis",
    "graves_disease": "Graves' disease", "adiposity_bmi": "BMI",
    "glycemic_t2d": "Type 2 diabetes (incident)", "lipid_hdl": "HDL cholesterol",
    "cardiovascular_ihd": "Ischemic heart disease (incident)",
}


def fig3(out):
    root = Path(__file__).resolve().parents[1]
    manifest = yaml.safe_load((root / "configs/ewas_v3/main_trait_panel.yaml").read_text())
    a = pd.read_csv(root / "data/registry/ewas_v3_results/main_results.csv")
    a["arm"] = a.representation.replace({"regulatory_histone_dnase_v1": HD})
    order = [t["task"] for t in manifest["main_tasks"]]
    assert set(a.task) == set(order) == set(EWAS_LABELS)
    assert len(a) == len(order) * len(ARMS) and set(a.arm) == set(ARMS)
    assert (a.status == "complete").all() and not a.duplicated(["task", "arm"]).any()
    ag = _extra(O / "ewas_v3_posthoc_alphagenome/posthoc_results.csv")  # frozen CSV stays untouched; post-hoc rows appended in memory
    nf = _foundation_ewas()
    arms = {**_base_arms(), **({AG: AG_STYLE} if ag is not None else {}), **{k: v for k, v in NEW.items() if nf is not None and k in set(nf.arm)}}
    raw = pd.read_csv(O / "ewas_v3_posthoc/regulatory_raw2492/posthoc_results.csv")  # same frozen pairs/probe/bootstrap draws
    assert set(raw.task) == set(order) and (raw.status == "complete").all() and set(raw.representation) == {RAW}
    a = pd.concat([a, raw.assign(arm=RAW)], ignore_index=True)
    if ag is not None:
        assert set(ag.task) == set(order) and (ag.status == "complete").all()
        a = pd.concat([a, ag.assign(arm=AG)], ignore_index=True)
    if nf is not None:
        assert (nf.status == "complete").all() and all(set(g.task) == set(order) for _, g in nf.groupby("arm"))
        a = pd.concat([a, nf], ignore_index=True)
    for task in manifest["main_tasks"]:
        assert set(a.loc[a.task == task["task"], "source_analysis_id"]) == {task["source_analysis_id"]}
    flags = pd.read_csv(root / "data/registry/ewas_v3/primary_overlap_flags.csv")
    correlated = set(flags.trait_a) | set(flags.trait_b)
    families = ["Cancer", "Immune/inflammatory", "Cardiometabolic"]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.2 * max(1, len(arms) / 4) ** .85), gridspec_kw={"height_ratios": [5, 4, 4]})
    n = len(arms)
    h = .78 / n
    for ax, family, letter in zip(axes, families, "ABC"):
        tasks = [t["task"] for t in manifest["main_tasks"] if t["category"] == family]
        for k, (arm, (lab, color)) in enumerate(arms.items()):
            g = a[(a.arm == arm) & (a.category == family)].set_index("task").loc[tasks]
            y = np.arange(len(tasks)) + (k - (n - 1) / 2) * h
            ax.barh(y, g.AUROC - .5, left=.5, height=h * .92, color=color, label=lab, hatch="//" if arm == HD else None,
                    xerr=[g.AUROC - g.ci_lo, g.ci_hi - g.AUROC], error_kw=dict(lw=.8, capsize=1.5))
        ax.axvline(.5, color="0.3", ls="--", lw=.8)
        ax.set(yticks=range(len(tasks)),
               yticklabels=[EWAS_LABELS[t] + ("†" if t in correlated else "") for t in tasks],
               xlim=(.4, 1), title=family)
        ax.text(.5, -.62, "chance", fontsize=6.5, ha="center", color="0.3")
        ax.invert_yaxis()
        _panel(ax, letter)
    axes[-1].set_xlabel("Pooled out-of-fold AUROC (95% CI)")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in arms.values()],
               [name for name, _ in arms.values()], loc="lower center", ncol=min(n, 4),
               frameon=False, fontsize=8, bbox_to_anchor=(.5, .062))
    fig.text(.02, .036, "EWAS Catalog-associated CpGs: p < 10⁻⁴; fixed 408,399-CpG universe.",
             fontsize=6.5, color="0.35")
    fig.text(.02, .016, "† >50% overlap with another selected task; shared cohorts are not independent replications.",
             fontsize=6.5, color="0.35")
    if ag is not None:
        fig.text(.02, -.004, "AlphaGenome: post-hoc comparator (posthoc_comparator: true), added after the original-arm results; same frozen pairs, "
                 "probe and bootstrap draws; outside the approved 3-arm panel and every inferential family.", fontsize=6.5, color="0.35")
        if nf is not None:
            fig.text(.02, -.024, "Enformer, Sei and NTv3 latent arms: post-hoc comparators on the same frozen pairs/probe/folds; raw native embeddings "
                     "(no SVD/PCA). Not inferential; no panel-level test.", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, .12, 1, .985), h_pad=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3_ewas{'_svd_ablation' if SVD_ABLATION else ''}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4
def fig4(out):
    """Two separate figures: fig4_reconstruction_tcga and fig4_reconstruction_gse40279 (each with its own legend)."""
    src = {"tcga": ("TCGA (held-out patients)", O / "regulatory_confirmation_v1/analysis/per_run_all_fractions.csv"),
           "gse40279": ("GSE40279 (independent cohort)", O / "external_reconstruction_v1/analysis/A_v1.2/test/per_run_metrics.csv")}
    ph = {"tcga": PH / "fig4_tcga.csv", "gse40279": PH / "fig4_external.csv"}  # per-run CSVs, same columns (arm, seed, mask_fraction, mse)
    raw = _raw2492_tcga()
    base = {k: v for k, v in _arms(any(p.exists() for p in ph.values())).items() if k != HD}  # no SVD/PCA Histone+DNase in Fig. 4
    base = {k: (n.replace(" (post-hoc)", ""), c) for k, (n, c) in base.items()}
    new_arms = {a: (n.replace(" (post-hoc)", ""), c) for a, (n, c) in NEW.items() if raw is not None and a in set(raw.arm)}
    hd = {RAW: ("Histone+DNase", ARMS[HD][1])}  # the raw 2,492-track variant; evaluated on TCGA only
    arms_of = {"tcga": {**hd, **base, **new_arms}, "gse40279": base}
    for key, (title, path) in src.items():
        d = pd.read_csv(path)
        e = _extra(ph[key])
        if e is not None:
            d = pd.concat([d, e], ignore_index=True)
        if key == "tcga" and raw is not None:
            d = pd.concat([d, raw], ignore_index=True)
        arms = {k: v for k, v in arms_of[key].items() if k in set(d.arm)}
        fig, ax = plt.subplots(figsize=(3.8, 3.0))
        for arm, (lab, c) in arms.items():
            g = d[d.arm == arm]
            m = g.groupby("mask_fraction").mse
            ag = arm == AG  # AlphaGenome ~ coincides with raw Histone+DNase on TCGA: dashed, open squares, on top
            ax.fill_between(m.min().index * 100, m.min(), m.max(), color=c, alpha=.2, lw=0)
            ax.plot(m.mean().index * 100, m.mean(), "--s" if ag else "-o", color=c, ms=4 if ag else 3, mfc="none" if ag else c,
                    zorder=5 if ag else 2, lw=1.4 if ag else 1.5)
            ax.plot(g.mask_fraction * 100, g.mse, ".", color=c, alpha=.4, ms=3)
        ax.set(xlabel="Masking fraction (%)", ylabel="Masked-CpG MSE", title=title)
        _legend(fig, arms)
        _save(fig, out, f"fig4_reconstruction_{key}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("paper/figures"))
    ap.add_argument("--figure", choices=["1", "2", "3", "4", "all"], default="all")
    ap.add_argument("--svd-ablation", action="store_true", help="also draw the frozen Histone+DNase SVD-256 arm (Figs 2-3); files get _svd_ablation suffix")
    args = ap.parse_args()
    SVD_ABLATION = args.svd_ablation
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    functions = {"1": fig1, "2": fig2, "3": fig3, "4": fig4}
    for f in (functions.values() if args.figure == "all" else [functions[args.figure]]):
        f(out)
    print(f"wrote figures to {out}")
