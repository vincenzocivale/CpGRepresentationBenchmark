#!/usr/bin/env python3
"""Phase-1 reconstruction analysis (TCGA masking, VALIDATION patients only; the TEST split is never read).

Collects every COMPLETE run available now (all mask fractions of its own resolved_config present) and can be re-run
whenever more arms/seeds finish. Writes only to outputs/reconstruction_phase1_analysis/.

  (a) per arm x seed table at mask 0.50 (+ mean/min/max over seeds; arms with <3 seeds flagged)
  (b) paired delta-MSE (crossed patient x 1 Mb block bootstrap, 2000 rep, seed 17; encode_atlas.statistics) of each arm vs
      Histone+DNase SVD-256, Histone+DNase raw2492, CpGPT-large, DeepCpG-DNA, same seed only, aligned on (patient, cpg column)
  (c) DESCRIPTIVE per-class statistics (no significance testing between models treated as replicates)
  (d) full mask sweep for the available arms

Run: PYTHONPATH=$PWD/src /data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python scripts/analyze_reconstruction_phase1.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/reconstruction_phase1_analysis"
REGISTRY = ROOT / "outputs/encode_atlas_v1/loci.parquet"  # same registry the existing confirmation analyses use for 1 Mb blocks
H5 = ROOT / "data/methylation/tcga_array_official_full.h5"
FRACS = [0.15, 0.30, 0.50, 0.70, 0.90]

# arm dir name -> (label, model, variant, class, colour)
SEQ, S2F, MEAS = "sequence-derived", "sequence-to-function", "measured functional"
ARMS = {
    "regulatory_histone_dnase": ("Histone+DNase SVD-256 (frozen)", "Histone+DNase", "svd256", MEAS, "#0072B2"),
    "regulatory_raw2492": ("Histone+DNase raw 2,492", "Histone+DNase", "raw", MEAS, "#56B4E9"),
    "cpgpt_large_locus": ("CpGPT-large", "CpGPT", "locus", SEQ, "#D55E00"),
    "deepcpg_dna_locus": ("DeepCpG-DNA", "DeepCpG", "locus", SEQ, "#E69F00"),
    "ntv3_pre_latent_native": ("NTv3-pre latent", "NTv3-pre", "latent", SEQ, "#888888"),
    "alphagenome_locus": ("AlphaGenome", "AlphaGenome", "locus", S2F, "#CC79A7"),
    "enformer_latent_native": ("Enformer latent", "Enformer", "latent", S2F, "#117733"),
    "enformer_functional_native": ("Enformer predicted tracks", "Enformer", "functional", S2F, "#117733"),
    "sei_latent_native": ("Sei latent", "Sei", "latent", S2F, "#AA4499"),
    "sei_functional_native": ("Sei predicted tracks", "Sei", "functional", S2F, "#AA4499"),
    "ntv3_post_latent_native": ("NTv3-post latent", "NTv3-post", "latent", S2F, "#332288"),
    "ntv3_post_functional_native": ("NTv3-post predicted tracks", "NTv3-post", "functional", S2F, "#332288"),
}
ORDER = list(ARMS)
REFS = {"regulatory_histone_dnase": "HD-SVD256", "regulatory_raw2492": "HD-raw2492",
        "cpgpt_large_locus": "CpGPT-large", "deepcpg_dna_locus": "DeepCpG-DNA"}
# one representative arm per model for class statistics (latent embedding = the paper's convention)
CLASS_REP = {"HD_raw": "regulatory_raw2492", "HD_svd": "regulatory_histone_dnase", "cpgpt": "cpgpt_large_locus",
             "deepcpg": "deepcpg_dna_locus", "ntv3pre": "ntv3_pre_latent_native", "alphagenome": "alphagenome_locus",
             "enformer": "enformer_latent_native", "sei": "sei_latent_native", "ntv3post": "ntv3_post_latent_native"}
# Config keys allowed to differ between arms (everything else must match for the comparison to be controlled)
IGNORE_CFG = ("representation", "experiment.name", "experiment.output_root")


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = json.dumps(v, sort_keys=True, default=str)
    return out


def discover():
    """Complete, validation-protocol runs. Returns (runs dict (arm,seed)->info, notes list)."""
    runs, notes = {}, []
    for d in sorted(ROOT.glob("outputs/*/benchmark/masking/tcga_array_genomewide/*/native_frozen/seed_*/*")):
        arm = d.parents[2].name
        if arm not in ARMS or not d.is_dir() or d.relative_to(ROOT).parts[1].startswith("verify_"):  # 2-epoch equivalence checks are not results
            continue
        seed = int(d.parent.name.split("_")[1])
        cfgp = d / "resolved_config.yaml"
        if not cfgp.exists():
            notes.append(f"SKIP {d}: no resolved_config.yaml")
            continue
        cfg = yaml.safe_load(cfgp.read_text())
        ev = cfg.get("evaluation", {})
        if ev.get("patient_view") != "validation" or ev.get("require_patient_view") != "validation":
            notes.append(f"SKIP {d}: not a validation-view run")
            continue
        want = [float(x) for x in ev.get("mask_fractions", FRACS)]
        have = [f for f in want if (d / f"evaluation/validation/seen/mask_{f:.2f}/metrics.json").exists()]
        if len(have) < len(want) or 0.5 not in have:
            notes.append(f"SKIP incomplete ({len(have)}/{len(want)} mask fractions): {d.relative_to(ROOT)}")
            continue
        info = dict(arm=arm, seed=seed, dir=d, cfg=cfg, fracs=have, ts=d.name)
        if (arm, seed) in runs:
            notes.append(f"DUPLICATE complete runs for {arm} seed {seed}: keeping latest {max(d.name, runs[(arm, seed)]['ts'])}")
            if d.name < runs[(arm, seed)]["ts"]:
                continue
        runs[(arm, seed)] = info
    return runs, notes


def metrics_tables(runs):
    rows = []
    for (arm, seed), r in runs.items():
        for f in r["fracs"]:
            m = json.loads((r["dir"] / f"evaluation/validation/seen/mask_{f:.2f}/metrics.json").read_text())
            rows.append(dict(arm=arm, label=ARMS[arm][0], model=ARMS[arm][1], cls=ARMS[arm][3], seed=seed, mask=f,
                             mse=m["mse"], mae=m["mae"], mas_pcc=m["mas_pcc"], mac_pcc=m["mac_pcc"], prior_mse=m["prior_mse"],
                             skill_vs_prior=m["skill_vs_prior"], n_pairs=m["n_pairs"], run=r["ts"]))
    return pd.DataFrame(rows)


def per_arm_summary(df50):
    g = df50.groupby("arm")
    rows = []
    for arm in ORDER:
        if arm not in g.groups:
            continue
        s = g.get_group(arm)
        row = dict(arm=arm, label=ARMS[arm][0], class_=ARMS[arm][3], n_seeds=len(s), seeds=",".join(map(str, sorted(s.seed))),
                   low_seed_flag="FEWER THAN 3 SEEDS" if len(s) < 3 else "")
        for k in ["mse", "mae", "mas_pcc", "mac_pcc", "skill_vs_prior"]:
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = s[k].mean(), s[k].min(), s[k].max()
        rows.append(row)
    t = pd.DataFrame(rows)
    t["rank_by_mean_mse"] = t.mse_mean.rank(method="min").astype(int)
    return t


def per_seed_rank(df50):
    d = df50.copy()
    d["rank_in_seed"] = d.groupby("seed").mse.rank(method="min").astype(int)
    d["n_arms_in_seed"] = d.groupby("seed").arm.transform("size")
    return d[["arm", "seed", "mse", "rank_in_seed", "n_arms_in_seed"]]


def class_stats(df50, hd_variant):
    """Descriptive only. Unit = model (representative variant), values averaged over that model's own seeds."""
    reps = {k: v for k, v in CLASS_REP.items() if not (k.startswith("HD") and k != f"HD_{hd_variant}")}
    rows = []
    for key, arm in reps.items():
        s = df50[df50.arm == arm]
        if s.empty:
            continue
        rows.append(dict(model_key=key, arm=arm, model=ARMS[arm][1], cls=ARMS[arm][3], n_seeds=len(s), mse=s.mse.mean(),
                         mse_seed17=s[s.seed == 17].mse.mean(), mac_pcc=s.mac_pcc.mean(), skill=s.skill_vs_prior.mean()))
    m = pd.DataFrame(rows)
    out = []
    for c in [SEQ, S2F, MEAS]:
        s = m[m.cls == c]
        if s.empty:
            continue
        out.append(dict(cls=c, hd_variant=hd_variant, n_models=len(s), models=", ".join(s.model),
                        mse_mean_of_models=s.mse.mean(), mse_min_model=s.mse.min(), mse_max_model=s.mse.max(),
                        mse_seed17_mean_of_models=s.mse_seed17.mean(), mac_pcc_mean=s.mac_pcc.mean(), skill_mean=s.skill.mean()))
    return m, pd.DataFrame(out)


def sweep_table(df):
    t = df.groupby(["arm", "label", "mask"]).agg(n_seeds=("seed", "nunique"), mse_mean=("mse", "mean"), mse_min=("mse", "min"),
                                                  mse_max=("mse", "max"), skill_mean=("skill_vs_prior", "mean"),
                                                  mac_pcc_mean=("mac_pcc", "mean"), mas_pcc_mean=("mas_pcc", "mean")).reset_index()
    t["_o"] = t.arm.map(ORDER.index)
    return t.sort_values(["_o", "mask"]).drop(columns="_o")


def paired(runs, reps, seed_boot):
    from cpg_repr_benchmark.data.methylation import read_axis
    from cpg_repr_benchmark.encode_atlas.statistics import paired_bootstrap, prediction_table
    registry = pd.read_parquet(REGISTRY)
    _, names = read_axis(H5)  # sample-name axis only
    cache = {}

    def table(arm, seed):
        if (arm, seed) not in cache:
            with np.load(runs[(arm, seed)]["dir"] / "evaluation/validation/seen/mask_0.50/predictions.npz") as h:
                cache[(arm, seed)] = prediction_table({k: h[k] for k in h.files}, registry, names)
        return cache[(arm, seed)]

    rows = []
    for ref in REFS:
        for (arm, seed) in sorted(runs, key=lambda k: (ORDER.index(k[0]), k[1])):
            if arm == ref or (ref, seed) not in runs:
                continue
            row = dict(reference=ref, ref_label=REFS[ref], arm=arm, label=ARMS[arm][0], seed=seed)
            try:
                r = paired_bootstrap(table(ref, seed), table(arm, seed), seed=seed_boot, replicates=args_reps)
                row.update(delta_mse=r["delta_mse"], ci_lo=r["ci95"][0], ci_hi=r["ci95"][1], rel_delta=r["relative_delta_mse"],
                           rel_lo=r["relative_ci95"][0], rel_hi=r["relative_ci95"][1], n_pairs=r["n_pairs"], n_obs=r["n_observations"],
                           n_patients=r["n_patients"], n_blocks=r["n_blocks"], status="ok",
                           ci_excludes_0=bool(r["ci95"][0] > 0 or r["ci95"][1] < 0))
            except Exception as e:  # not paired on identical units -> reported, not hidden
                row.update(status=f"NOT PAIRED: {str(e)[:120]}")
            rows.append(row)
    return pd.DataFrame(rows)


def cfg_audit(runs):
    """Flag any config difference between an arm and the HD-SVD reference of the same seed (beyond representation/name/output_root)."""
    rows = []
    for (arm, seed), r in runs.items():
        ref = runs.get(("regulatory_histone_dnase", seed))
        if ref is None or arm == "regulatory_histone_dnase":
            continue
        a, b = flat(r["cfg"]), flat(ref["cfg"])
        for k in sorted(set(a) | set(b)):
            if any(k == i or k.startswith(i + ".") for i in IGNORE_CFG):
                continue
            if a.get(k) != b.get(k):
                rows.append(dict(arm=arm, seed=seed, key=k, arm_value=a.get(k), reference_value=b.get(k)))
    return pd.DataFrame(rows)


def n_pairs_audit(df):
    t = df.groupby(["seed", "mask"]).n_pairs.agg(["min", "max", "nunique"]).reset_index()
    return t[t["nunique"] > 1]


def main():
    global args_reps
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    args_reps = a.replicates
    os.nice(10)
    a.out.mkdir(parents=True, exist_ok=True)
    runs, notes = discover()
    df = metrics_tables(runs)
    df.to_csv(a.out / "metrics_all_masks_per_run.csv", index=False)
    df50 = df[df["mask"] == 0.5]
    summ = per_arm_summary(df50)
    summ.to_csv(a.out / "table_mask050_per_arm_summary.csv", index=False)
    df50.drop(columns=["mask"]).to_csv(a.out / "table_mask050_per_arm_seed.csv", index=False)
    ranks = per_seed_rank(df50)
    ranks.to_csv(a.out / "rank_per_seed_mask050.csv", index=False)
    sweep = sweep_table(df)
    sweep.to_csv(a.out / "sweep_per_arm.csv", index=False)
    cls = {}
    for v in ("raw", "svd"):
        m, c = class_stats(df50, v)
        cls[v] = (m, c)
        c.to_csv(a.out / f"class_descriptive_hd_{v}.csv", index=False)
        m.to_csv(a.out / f"class_model_level_hd_{v}.csv", index=False)
    pr = paired(runs, REFS, a.seed)
    pr.to_csv(a.out / "paired_delta_mse_mask050.csv", index=False)
    cfgd = cfg_audit(runs)
    cfgd.to_csv(a.out / "config_differences_vs_hd_svd.csv", index=False)
    npa = n_pairs_audit(df)
    risks = []
    low = summ[summ.n_seeds < 3]
    if len(low):
        risks.append("Arms with <3 seeds: " + "; ".join(f"{r.label} ({r.n_seeds})" for r in low.itertuples()))
    seedsets = {r.arm: r.seeds for r in summ.itertuples()}
    if len(set(seedsets.values())) > 1:
        risks.append(f"Different seed sets across arms: {seedsets}. Means over seeds are not directly comparable; use seed-matched paired deltas.")
    if len(npa):
        risks.append(f"n_pairs differ across arms at the same seed/mask: {npa.to_dict('records')}")
    if len(cfgd):
        risks.append(f"{len(cfgd)} resolved-config differences vs HD-SVD at same seed (see config_differences_vs_hd_svd.csv): keys {sorted(set(cfgd.key))}")
    bad = pr[pr.status != "ok"] if len(pr) else pr
    if len(bad):
        risks.append(f"{len(bad)} paired comparisons not paired on identical units (see paired csv)")
    summary = dict(runs_used=[dict(arm=k[0], seed=k[1], dir=str(v["dir"].relative_to(ROOT)), fracs=v["fracs"]) for k, v in sorted(runs.items())],
                   discovery_notes=notes, risks=risks, replicates=a.replicates, bootstrap_seed=a.seed,
                   n_pairs_by_seed_mask=df.groupby(["seed", "mask"]).n_pairs.agg(lambda s: sorted(set(map(int, s)))).reset_index().to_dict("records"))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(a.out, summ, pr, cls, sweep, ranks, cfgd, summary)
    make_plots(a.out, df, summ, pr, pd.concat([cls["raw"][0], cls["svd"][0][cls["svd"][0].model_key == "HD_svd"]]))
    print(summ[["label", "n_seeds", "mse_mean", "mse_min", "mse_max", "skill_vs_prior_mean", "mac_pcc_mean"]].to_string())
    print("\n".join(risks))


def fmt(x, n=5):
    return "n/a" if pd.isna(x) else f"{x:.{n}f}"


def write_report(out, summ, pr, cls, sweep, ranks, cfgd, summary):
    L = ["# Ricostruzione TCGA, fase 1: analisi descrittiva e appaiata (VALIDAZIONE; test mai valutato)", "",
         "Generato da `scripts/analyze_reconstruction_phase1.py`. Rieseguibile quando arrivano altri run; usa solo run completi "
         "(tutte le mask fraction del proprio config). Metrica: MSE a mask 0.50 sui pazienti di validazione, split loci genome-wide (seen).", "",
         "Domanda: le rappresentazioni CpG apprese con supervisione funzionale sono piu' utili per modellare la metilazione di quelle solo-sequenza? "
         "Linguaggio prudente: i modelli addestrati a predire misure funzionali *tendono* a dare rappresentazioni piu' rilevanti per la metilazione; "
         "non si afferma che la supervisione funzionale sia necessaria. L'obiettivo non e' battere il candidato regolatorio.", "",
         "## 1. Mask 0.50: per arm (media/min/max sui seed)", "",
         "| Arm | Classe | n seed | MSE media [min, max] | MAE | MAS-PCC | MAC-PCC | skill vs prior | rank (MSE) | nota |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.sort_values("rank_by_mean_mse").itertuples():
        L.append(f"| {r.label} | {r.class_} | {r.n_seeds} ({r.seeds}) | {fmt(r.mse_mean)} [{fmt(r.mse_min)}, {fmt(r.mse_max)}] | {fmt(r.mae_mean)} | "
                 f"{fmt(r.mas_pcc_mean, 4)} | {fmt(r.mac_pcc_mean, 4)} | {fmt(r.skill_vs_prior_mean, 4)} | {r.rank_by_mean_mse} | {r.low_seed_flag} |")
    L += ["", "Il rank per medie su insiemi di seed diversi e' indicativo; il rank per seed e' in `rank_per_seed_mask050.csv`. Min/max con 1-2 seed non sono un intervallo di variabilita'.", "",
          "## 2. Delta MSE appaiato (arm - riferimento; negativo = arm migliore), mask 0.50", "",
          "Bootstrap incrociato paziente x blocco 1 Mb (2000 rep, seed 17), stesso seed di training per entrambi gli arm, allineamento per (paziente, colonna CpG). "
          "Un IC per seed riguarda la variabilita' di campionamento di pazienti/loci, NON la variabilita' tra seed di training. I seed non sono repliche biologiche e non vengono combinati in un unico p-value.", ""]
    if len(pr):
        for ref, lab in REFS.items():
            s = pr[(pr.reference == ref)]
            if s.empty:
                continue
            L += [f"### vs {lab}", "", "| Arm | seed | delta MSE [IC95] | relativo | IC esclude 0 |", "|---|---|---|---|---|"]
            for r in s.itertuples():
                if r.status != "ok":
                    L.append(f"| {r.label} | {r.seed} | {r.status} | | |")
                else:
                    L.append(f"| {r.label} | {r.seed} | {r.delta_mse:+.5f} [{r.ci_lo:+.5f}, {r.ci_hi:+.5f}] | {r.rel_delta:+.1%} | {'si' if r.ci_excludes_0 else 'no'} |")
            L.append("")
    L += ["## 3. Statistiche descrittive per classe (nessun test)", "",
          "Unita' = modello (variante rappresentativa: embedding latente; per Histone+DNase raw o SVD come indicato), valore = media sui seed del modello. "
          "Le classi hanno 1-4 modelli: nessun test di significativita' tra modelli trattati come repliche indipendenti (i modelli non sono campionati da una popolazione, differiscono per architettura, dati, dimensione). "
          "Le colonne seed-17 usano lo stesso seed per tutti.", ""]
    for v in ("raw", "svd"):
        L += [f"Histone+DNase = **{v}**", "", "| Classe | n modelli | modelli | MSE media dei modelli | min-max modelli | MSE seed 17 (media) | MAC-PCC | skill |", "|---|---|---|---|---|---|---|---|"]
        for r in cls[v][1].itertuples():
            L.append(f"| {r.cls} | {r.n_models} | {r.models} | {fmt(r.mse_mean_of_models)} | {fmt(r.mse_min_model)}-{fmt(r.mse_max_model)} | {fmt(r.mse_seed17_mean_of_models)} | {fmt(r.mac_pcc_mean, 4)} | {fmt(r.skill_mean, 4)} |")
        L.append("")
    L += ["## 4. Sweep delle mask fraction (media sui seed disponibili)", "", "| Arm | n seed | " + " | ".join(f"MSE @{f}" for f in FRACS) + " |", "|---|---|" + "---|" * len(FRACS)]
    for arm in ORDER:
        s = sweep[sweep.arm == arm]
        if s.empty:
            continue
        L.append(f"| {ARMS[arm][0]} | {int(s.n_seeds.min())} | " + " | ".join(fmt(s[s["mask"] == f].mse_mean.iloc[0]) if (s["mask"] == f).any() else "n/d" for f in FRACS) + " |")
    L += ["", "## 5. Verifiche statistiche e limiti", ""]
    L += [f"- {x}" for x in summary["risks"]] or ["- nessuna"]
    L += ["- **Doppio conteggio**: Histone+DNase compare come SVD-256 congelato e come raw2492 (stessi dati sorgente, due codifiche): e' UN modello nella classe 'misurata'; per Sei, Enformer, NTv3-post le varianti 'latent' e 'predicted tracks' sono lo stesso modello e non vanno contate come repliche indipendenti (nelle statistiche di classe e' usata solo la variante latente). I tre seed sono lo stesso dataset e lo stesso split pazienti (patient_split_seed 20260925): seed = inizializzazione/maschera, non campioni indipendenti.",
          "- **Confronti appaiati**: validi solo dentro seed; se un arm ha solo il seed 17, il confronto e' su una sola esecuzione. Nessun p-value e' stato corretto per molteplicita'; i p-value di `paired_bootstrap` non sono riportati qui, solo gli IC.",
          "- **Confound di capacita'/dimensionalita'**: le dimensioni native differiscono (vedi docs/CONFIRMATORY_FREEZE_DRAFT.md); l'adapter appreso le porta a una larghezza comune, ma raw2492 (2.492 binari) vs SVD-256 vs embedding densi non sono matched per capacita'.",
          "- **Dati di sequenza condivisi**: la differenza di classe e' confusa con architettura, scala del pretraining e dati di addestramento dei modelli; non isola 'supervisione funzionale'.",
          "- Solo validazione: nessun test split TCGA ne' split esterno e' stato letto.", "",
          "## 6. Run usati", ""]
    L += [f"- {r['arm']} seed {r['seed']}: `{r['dir']}`" for r in summary["runs_used"]]
    L += ["", "Run scartati/segnalati:", ""] + [f"- {n}" for n in summary["discovery_notes"]]
    (out / "REPORT_it.md").write_text("\n".join(L) + "\n")


def make_plots(out, df, summ, pr, clsm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
                         "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5})
    present = [a for a in ORDER if a in set(summ.arm)]
    low = set(summ[summ.n_seeds < 3].arm)
    lab = lambda a: ARMS[a][0] + (" †" if a in low else "")
    hollow = lambda a: ARMS[a][2] == "functional"
    foot = "† fewer than 3 seeds. Validation patients, seen loci; test split not evaluated."
    save = lambda fig, n: [fig.savefig(out / f"{n}.{e}", dpi=300, bbox_inches="tight") for e in ("png", "pdf")] and plt.close(fig)
    d50 = df[df["mask"] == 0.5]

    # 1 MSE @0.50 with seed points
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(present) + 1.2))
    for i, a in enumerate(present[::-1]):
        s = d50[d50.arm == a]
        c = ARMS[a][4]
        ax.scatter(s.mse, [i] * len(s), s=34, facecolor="white" if hollow(a) else c, edgecolor=c, linewidth=1.4, zorder=3)
        ax.hlines(i, s.mse.min(), s.mse.max(), color=c, lw=1, alpha=.6)
        ax.plot(s.mse.mean(), i, "|", color="k", ms=11, zorder=4)
    ax.set_yticks(range(len(present)), [lab(a) for a in present[::-1]])
    ax.set_xlabel("MSE at mask 0.50 (lower is better); points = seeds, bar = mean")
    ax.set_title("Reconstruction error by representation")
    fig.text(0.01, -0.02, foot + "  Hollow = predicted-track variant.", fontsize=7)
    save(fig, "fig1_mse_mask050")

    # 2 delta MSE vs baselines, seed 17 and others
    refs = [r for r in REFS if len(pr) and (pr.reference == r).any()]
    if refs:
        fig, axes = plt.subplots(1, len(refs), figsize=(3.6 * len(refs), 0.42 * len(present) + 1.4), sharey=True, squeeze=False)
        for ax, ref in zip(axes[0], refs):
            s = pr[(pr.reference == ref) & (pr.status == "ok")]
            for i, a in enumerate(present[::-1]):
                t = s[s.arm == a]
                for j, r in enumerate(t.itertuples()):
                    y = i + (j - (len(t) - 1) / 2) * 0.18
                    c = ARMS[a][4]
                    ax.errorbar(r.delta_mse, y, xerr=[[r.delta_mse - r.ci_lo], [r.ci_hi - r.delta_mse]], fmt="o", color=c, ms=4.5,
                                mfc="white" if hollow(a) else c, lw=1, capsize=2)
            ax.axvline(0, color="k", lw=.8)
            ax.set_title(f"vs {REFS[ref]}")
            ax.set_xlabel("paired ΔMSE (arm − ref); <0 = arm better")
        axes[0][0].set_yticks(range(len(present)), [lab(a) for a in present[::-1]])
        fig.text(0.01, -0.09, "One point per training seed, 95% CI = patient x 1 Mb-block bootstrap (not seed variability). " + foot, fontsize=7)
        save(fig, "fig2_delta_mse_paired")

    # 3 sweep
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for a in present:
        s = df[df.arm == a].groupby("mask").mse.agg(["mean", "min", "max"])
        c = ARMS[a][4]
        ax.plot(s.index, s["mean"], "o", color=c, ms=4, lw=1.6 if not hollow(a) else 1.1, ls="--" if hollow(a) else "-", label=lab(a))
        if a not in low:
            ax.fill_between(s.index, s["min"], s["max"], color=c, alpha=.15, lw=0)
    ax.set_xlabel("mask fraction")
    ax.set_ylabel("MSE")
    ax.set_xticks(FRACS)
    ax.set_title("Masking sweep (mean over seeds; band = min-max if 3 seeds)")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.text(0.01, -0.03, foot, fontsize=7)
    save(fig, "fig3_mask_sweep")

    # 4 skill vs prior / MAC-PCC
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.38 * len(present) + 1.3), sharey=True)
    for ax, col, ttl in zip(axes, ["skill_vs_prior", "mac_pcc"], ["Skill vs prior (1 − MSE/MSE_prior)", "MAC-PCC (per-CpG correlation across patients)"]):
        for i, a in enumerate(present[::-1]):
            s = d50[d50.arm == a]
            c = ARMS[a][4]
            ax.scatter(s[col], [i] * len(s), s=34, facecolor="white" if hollow(a) else c, edgecolor=c, linewidth=1.4, zorder=3)
            ax.plot(s[col].mean(), i, "|", color="k", ms=11, zorder=4)
        ax.set_title(ttl)
        ax.set_xlabel("higher is better")
    axes[0].set_yticks(range(len(present)), [lab(a) for a in present[::-1]])
    fig.text(0.01, -0.03, "Mask 0.50. " + foot, fontsize=7)
    save(fig, "fig4_skill_maccpcc")

    # 5 class panel (qualitative x axis)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cl = [SEQ, S2F, MEAS]
    xs = {c: i for i, c in enumerate(cl)}
    for r in clsm.itertuples():
        c = ARMS[r.arm][4]
        x = xs[r.cls] + {"deepcpg": -.18, "cpgpt": 0, "ntv3pre": .18, "alphagenome": -.27, "enformer": -.09, "sei": .09, "ntv3post": .27,
                          "HD_raw": -.1, "HD_svd": .1}[r.model_key]
        ax.scatter(x, r.mse, s=60, color=c, zorder=3, marker="o" if r.n_seeds >= 3 else "D", edgecolor="white")
        ax.annotate(r.model + ("†" if r.n_seeds < 3 else ""), (x, r.mse), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(3), ["sequence-derived\n(sequence only)", "sequence-to-function\n(trained on\nfunctional tracks)", "measured functional\n(experimental\nannotations)"], fontsize=8)
    ax.set_ylabel("MSE at mask 0.50 (mean over the model's seeds)")
    ax.set_xlim(-.6, 2.6)
    ax.set_title("Qualitative supervision spectrum")
    ax.annotate("", xy=(2.5, ax.get_ylim()[0]), xytext=(-.5, ax.get_ylim()[0]), arrowprops=dict(arrowstyle="->", color="#555"))
    fig.text(0.01, -0.05, "x axis is a QUALITATIVE ordering, not a quantitative scale; no test between models. † / diamond: fewer than 3 seeds.\n"
             "Histone+DNase shown as raw2492 and SVD-256 (same source data, one model).", fontsize=7)
    save(fig, "fig5_class_spectrum")


if __name__ == "__main__":
    main()
