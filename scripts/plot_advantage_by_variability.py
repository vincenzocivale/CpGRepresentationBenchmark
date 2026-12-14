#!/usr/bin/env python3
"""Functional-vs-sequence advantage as a function of locus variability (train-patient beta variance, deciles).
Validation / seen / mask 0.50 / 3 seeds, saved predictions; patient bootstrap 95% CI. Output: outputs/locus_vs_individual/fig_advantage_by_variability.{png,pdf}"""
import glob, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r58_panel as _p58  # R58: same validation panel for every arm
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "outputs/locus_vs_individual"
FUNC = ["regulatory_raw2492", "alphagenome_locus", "enformer_latent_native", "sei_latent_native"]
SEQ = ["deepcpg_dna_locus", "cpgpt_large_locus", "ntv3_pre_latent_native"]
SEEDS, ND, NB = (17, 42, 97), 10, 300
NT26 = os.environ.get("R58_NTV3_2026") == "1"  # R58: NTv3 2026 readers (ntv3_v2_*, one seed: 17) in place of NTv3 2025; outputs go to outputs/r58_recon_gain (2025 files untouched)
_sw = lambda l: [{"ntv3_pre_latent_native": "ntv3_v2_pre", "ntv3_post_latent_native": "ntv3_v2_post"}.get(a, a) for a in l]
if NT26: SEQ, SEEDS, OUT = _sw(SEQ), _p58.SEEDS_MS or (17,), ROOT / ("outputs/r58_recon_gain_ms" if _p58.SEEDS_MS else "outputs/r58_recon_gain"); OUT.mkdir(exist_ok=True)
def find(a, s):
    h = glob.glob(str(ROOT / f"outputs/*/benchmark/masking/tcga_array_genomewide/{a}/native_frozen/seed_{s}/*/evaluation/validation/seen/mask_0.50/predictions.npz")) + glob.glob(str(ROOT / f"outputs/masking/tcga_array_genomewide/{a}/native_frozen/seed_{s}/*/evaluation/validation/seen/mask_0.50/predictions.npz")) + glob.glob(str(ROOT / f"outputs/*/masking/benchmark/masking/tcga_array_genomewide/{a}/native_frozen/seed_{s}/*/evaluation/validation/seen/mask_0.50/predictions.npz"))
    h = sorted(x for x in h if "verify_" not in x)
    return (_p58.pick(ROOT, h, s) if NT26 else h)[-1]
var = np.load(ROOT / "outputs/genomic_stratified/train_locus_var.npz")["var"]
dec = np.searchsorted(np.quantile(var, np.linspace(0, 1, ND + 1)[1:-1]), var)   # 0 = least variable decile
S, C, P = {}, {}, {}; pats = None
for s in SEEDS:
    for a in FUNC + SEQ:
        z = np.load(find(a, s)); col, sid = z["target_matrix_column"], z["sample_index"]
        pats = np.unique(sid) if pats is None else pats
        ok = np.isfinite(z["prediction"]) & np.isfinite(z["target"]); pi = np.broadcast_to(np.searchsorted(pats, sid)[:, None], col.shape)[ok]
        f = pi * ND + dec[col[ok]]; n = len(pats) * ND
        S[a, s] = np.bincount(f, ((z["prediction"] - z["target"]) ** 2)[ok], n).reshape(-1, ND)
        if a == FUNC[0]:
            C[s] = np.bincount(f, None, n).reshape(-1, ND); P[s] = np.bincount(f, ((z["prior_prediction"] - z["target"]) ** 2)[ok], n).reshape(-1, ND)
def stats(w):
    m = lambda grp: np.mean([sum(w @ S[a, s] for a in grp) / len(grp) / (w @ C[s]) for s in SEEDS], 0)
    pr = np.mean([(w @ P[s]) / (w @ C[s]) for s in SEEDS], 0); mf, ms = m(FUNC), m(SEQ)
    wt = np.mean([(w @ C[s]) / (w @ C[s]).sum() for s in SEEDS], 0)
    return dict(prior=pr, func=mf, seq=ms, adv=ms - mf, rel=(ms - mf) / ms, skill_f=1 - mf / pr, skill_s=1 - ms / pr, wt=wt)
rng = np.random.default_rng(17); P_ = len(pats); b0 = stats(np.ones(P_)); B = [stats(rng.multinomial(P_, np.ones(P_) / P_).astype(float)) for _ in range(NB)]
ci = lambda k: np.percentile([b[k] for b in B], [2.5, 97.5], 0)
pd.DataFrame({k: v for k, v in b0.items()} | {f"{k}_lo": ci(k)[0] for k in ("adv", "rel", "skill_f", "skill_s")} | {f"{k}_hi": ci(k)[1] for k in ("adv", "rel", "skill_f", "skill_s")}).assign(decile=range(1, ND + 1), var_lo=np.quantile(var, np.linspace(0, 1, ND + 1)[:-1])).to_csv(OUT / "advantage_by_variability.csv", index=False)
cum = np.cumsum((b0["adv"] * b0["wt"])[::-1]) / (b0["adv"] * b0["wt"]).sum(); top30_adv = cum[2]; top30_loci = b0["wt"][::-1][:3].sum()
cum_p = np.cumsum((b0["prior"] * b0["wt"])[::-1]) / (b0["prior"] * b0["wt"]).sum()
print("top30pct variable loci: share of entries %.2f, of advantage %.2f, of prior MSE %.2f" % (top30_loci, top30_adv, cum_p[2]))
BL, OR, GR, INK, MUT = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUT, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.8)); x = np.arange(1, ND + 1); xl = "locus variability decile (1 = least, 10 = most variable)"
a = ax[0]; a.plot(x, b0["skill_f"], color=BL, lw=2, marker="o", ms=6); a.plot(x, b0["skill_s"], color=OR, lw=2, marker="o", ms=6)
a.fill_between(x, *ci("skill_f"), color=BL, alpha=.15, lw=0); a.fill_between(x, *ci("skill_s"), color=OR, alpha=.15, lw=0); a.axhline(0, color=GR, lw=1)
a.text(10.15, b0["skill_f"][-1], "functional", color=INK, va="center"); a.text(10.15, b0["skill_s"][-1], "sequence", color=INK, va="center")
a.set(xlabel=xl, ylabel="skill vs locus prior  (1 − MSE / MSE$_{prior}$)", title="A  Gain over the prior"); a.set_xlim(.7, 11.6)
a = ax[1]; v = b0["adv"]; ec = ci("adv"); a.bar(x, v, color=BL, width=.7); a.errorbar(x, v, [v - ec[0], ec[1] - v], fmt="none", ecolor=INK, lw=1, capsize=2)
a.set(xlabel=xl, ylabel="advantage  MSE$_{seq}$ − MSE$_{func}$", title="B  Absolute advantage"); a.text(.03, .95, f"top 30% most variable loci:\n{top30_adv:.0%} of the advantage\n({top30_loci:.0%} of entries, {cum_p[2]:.0%} of prior MSE)", transform=a.transAxes, va="top", color=INK, fontsize=9)
a = ax[2]; r = b0["rel"]; er = ci("rel"); a.plot(x, r, color=BL, lw=2, marker="o", ms=6); a.fill_between(x, *er, color=BL, alpha=.15, lw=0)
a.axhline(0, color=GR, lw=1); a.set(xlabel=xl, ylabel="advantage / MSE$_{seq}$", title="C  Relative advantage"); a.set_ylim(min(-.05, er[0].min() - .02), er[1].max() + .05); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
for q in ax: q.set_xticks(x); q.grid(axis="y", color="#e5e4df", lw=.7); q.set_axisbelow(True)
fig.suptitle("Functional-vs-sequence advantage by locus variability — TCGA validation, mask 0.50, 3 seeds, 95% patient-bootstrap CI\nfunctional = raw2492, AlphaGenome, Enformer, Sei; sequence = DeepCpG, CpGPT, NTv3-pre", x=.01, ha="left", fontsize=11, color=INK)
fig.text(.5, .01, "variability = variance of β across train patients, per locus", ha="center", color=MUT, fontsize=9); fig.tight_layout(rect=(0, .03, 1, .88)); fig.savefig(OUT / "fig_advantage_by_variability.png", dpi=200); fig.savefig(OUT / "fig_advantage_by_variability.pdf")
print(pd.read_csv(OUT / "advantage_by_variability.csv")[["decile", "var_lo", "prior", "func", "seq", "adv", "rel", "skill_f", "skill_s"]].round(4).to_string())
