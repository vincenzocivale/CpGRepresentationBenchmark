"""Bounded literature review of frozen post-hoc results; no model fitting."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FLAGS = dict(analysis_status="exploratory_posthoc", can_change_primary_claim=False,
             can_change_representation=False, can_change_ewas_panel=False)
REL = Path("outputs/regulatory_mechanistic_attribution_v1/disease_context_review_v1")
CFG = Path("configs/regulatory_mechanistic_attribution_v1/disease_context_review_v1")
GRADES = {"strong", "moderate", "indirect", "not_found", "not_contextualizable",
          "contradictory_or_mixed", "unverified"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_top3(joined: pd.DataFrame, tasks: list[str]) -> pd.DataFrame:
    if set(joined.task) != set(tasks) or len(tasks) != 13 or len(set(tasks)) != 13:
        raise ValueError("Exactly the frozen 13 tasks are required")
    eligible = joined[(joined.feature_level == "mark_tissue") &
                      (joined.classification == "enriched_and_used")]
    if set(eligible.stratum) != {"all"}:
        raise ValueError("Selection source must contain the primary all-biosample stratum only")
    if joined.duplicated(["task", "feature_level", "mark", "tissue_group"]).any():
        raise ValueError("Duplicate regulatory groups")
    result = []
    for task in tasks:
        rows = joined[(joined.task == task) & (joined.feature_level == "mark_tissue") &
                      (joined.classification == "enriched_and_used")].copy()
        rows["ranking_absolute_contribution"] = rows.mean_signed_contribution_difference.abs()
        if not np.isfinite(rows.ranking_absolute_contribution).all():
            raise ValueError("Nonfinite contribution in eligible group")
        rows = rows.sort_values(["ranking_absolute_contribution", "mark", "tissue_group"],
                                ascending=[False, True, True], kind="stable").head(3)
        rows["rank"] = range(1, len(rows) + 1)
        result.append(rows)
    return pd.concat(result, ignore_index=True)


def validate_evidence(selected: pd.DataFrame, evidence: dict, excluded_pmids: set[str]) -> None:
    sources = {s["source_id"]: s for s in evidence["sources"]}
    if len(sources) != len(evidence["sources"]):
        raise ValueError("Duplicate literature source")
    for source in sources.values():
        if str(source["PMID"]) in excluded_pmids:
            raise ValueError("Original frozen EWAS publication cannot serve as independent support")
        if not source["source_type"].startswith("primary_"):
            raise ValueError("Primary research is required for support")
    reviews = {(r["task"], r["rank"]): r for r in evidence["group_reviews"]}
    if len(reviews) != len(evidence["group_reviews"]):
        raise ValueError("Duplicate group review")
    expected = {(r.task, int(r.rank)) for r in selected.itertuples()
                if r.tissue_group != "other_unresolved"}
    if set(reviews) != expected:
        raise ValueError("Every resolved fixed-top3 group must be reviewed; no substitution")
    for key, review in reviews.items():
        if review["literature_support"] not in GRADES:
            raise ValueError("Unknown evidence grade")
        if not set(review["source_ids"]) <= sources.keys():
            raise ValueError("Unverified source identifier")
        if review["literature_support"] in {"strong", "moderate", "indirect", "contradictory_or_mixed"} and not review["source_ids"]:
            raise ValueError("Support grade requires a verified primary source")
        if review["literature_support"] == "strong" and not all(
                review[k] for k in ["disease_or_endpoint_matches", "selected_family_matches", "exact_mark_verified"]):
            raise ValueError("Strong support requires exact disease, family, and mark")


def main_text_eligible(grades: list[str]) -> bool:
    return "strong" in grades and "contradictory_or_mixed" not in grades


def _table(frame: pd.DataFrame) -> str:
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    rows = ["| " + " | ".join(map(cell, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    rows.extend("| " + " | ".join(map(cell, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def _check_protected(root: Path, snapshot: dict) -> int:
    for name, before in snapshot["records"].items():
        p = root / name
        stat = p.stat()
        if (stat.st_size, stat.st_mtime_ns) != (before["size"], before["mtime_ns"]):
            raise ValueError(f"Existing benchmark/campaign file changed: {name}")
        if "sha256" in before and sha(p) != before["sha256"]:
            raise ValueError(f"Existing benchmark/campaign hash changed: {name}")
    return len(snapshot["records"])


def run(root: Path) -> dict:
    root = root.resolve(); out = root / REL
    test_result = json.loads((out / "test_results.json").read_text())
    if test_result["exit_code"] != 0:
        raise ValueError("Review finalization requires successful validation; rerun run_validation.py")
    frozen = json.loads((out / "selection.manifest.json").read_text())
    source = root / "outputs/regulatory_mechanistic_attribution_v1/ewas_enrichment_attribution_concordance.parquet"
    for path, key in [(out / "selected_top3_frozen.tsv", "selected_top3_hash"),
                      (out / "protocol_frozen.yaml", "protocol_hash"),
                      (root / CFG / "protocol.yaml", "protocol_hash"),
                      (source, "concordance_source_hash")]:
        if sha(path) != frozen[key]:
            raise ValueError(f"Frozen review input changed: {path}")
    panel_path = root / "configs/ewas_v3/main_trait_panel.yaml"
    panel = yaml.safe_load(panel_path.read_text())
    tasks = [t["task"] for t in panel["main_tasks"]]
    joined = pd.read_parquet(source)
    computed = select_top3(joined, tasks)
    selected = pd.read_csv(out / "selected_top3_frozen.tsv", sep="\t", keep_default_na=False)
    keys = ["task", "rank", "mark", "tissue_group"]
    if computed[keys].to_dict("records") != selected[keys].to_dict("records"):
        raise ValueError("Frozen selection does not reproduce from complete source")
    evidence = yaml.safe_load((root / CFG / "evidence_review.yaml").read_text())
    excluded_pmids = {str(t["PMID"]).removesuffix(".0") for t in panel["main_tasks"]}
    validate_evidence(selected, evidence, excluded_pmids)
    search = json.loads((out / "search_log.json").read_text())
    counts = {}
    for entry in search["entries"]:
        for key in entry["groups"]:
            counts[key] = counts.get(key, 0) + 1
    expected = {f"{r.task}:{r.rank}" for r in selected.itertuples() if r.tissue_group != "other_unresolved"}
    if set(counts) != expected or any(n != 2 for n in counts.values()):
        raise ValueError("Exactly two bounded searches are required per resolved selected group")
    reviews = {(r["task"], r["rank"]): r for r in evidence["group_reviews"]}
    sources = {s["source_id"]: s for s in evidence["sources"]}
    rows = []
    for r in selected.to_dict("records"):
        if r["tissue_group"] == "other_unresolved":
            review = dict(literature_support="not_contextualizable", source_ids=[],
                          review_note_it="Famiglia non risolta nella mappatura congelata: nessuna attribuzione disease-specific di tessuto e nessuna sostituzione del gruppo.",
                          disease_or_endpoint_matches=False, selected_family_matches=False, exact_mark_verified=False)
        else:
            review = reviews[(r["task"], r["rank"])]
        r.update(review)
        r["source_ids"] = ";".join(review["source_ids"])
        r["literature_URLs"] = ";".join(sources[s]["url"] for s in review["source_ids"])
        r["targeted_search_count"] = counts.get(f"{r['task']}:{r['rank']}", 0)
        r["search_scope"] = "bounded_review_not_exhaustive"
        r["unresolved_group_replaced"] = False
        r.update(FLAGS); rows.append(r)
    groups = pd.DataFrame(rows)
    auroc = pd.read_parquet(root / "outputs/regulatory_mechanistic_attribution_v1/ewas_task_interpretation_audit.parquet").set_index("task").main_AUROC
    summaries = []
    for task in tasks:
        g = groups[groups.task == task]
        grades = g.literature_support.tolist()
        programs = "; ".join(f"{r.rank}. {r.mark} × {r.tissue_group} [ΔC={r.mean_signed_contribution_difference:.6f}; {r.literature_support}]" for r in g.itertuples())
        summaries.append(dict(task=task,EWAS=g.trait.iloc[0],source_EWAS_sample_tissue=g.source_EWAS_sample_tissue.iloc[0],
            top_concordant_regulatory_programs=programs,
            literature_support="mixed: " + "; ".join(f"{i+1}={x}" for i,x in enumerate(grades)) if len(set(grades)) > 1 else grades[0],
            literature_support_sources="; ".join(f"rank {r.rank}: [{s}]({sources[s]['url']})"
                for r in g.itertuples() for s in r.source_ids.split(";") if s),
            interpretation=" ".join(f"[{r.rank}] {r.review_note_it}" for r in g.itertuples()),
            n_selected=len(g),n_strong=grades.count("strong"),n_unresolved=grades.count("not_contextualizable"),
            main_AUROC=float(auroc[task]),main_text_candidate=main_text_eligible(grades),
            main_text_status="editorial_suggestion_only_matching_limitation_must_be_disclosed",
            **FLAGS))
    summary = pd.DataFrame(summaries)
    for name, frame in [("group_literature_review", groups), ("supplementary_disease_context_table", summary),
                        ("literature_sources", pd.DataFrame(evidence["sources"]))]:
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False)
        frame.to_parquet(out / f"{name}.parquet", index=False)
    (out / "supplementary_disease_context_table.md").write_text(
        "# Supplementary disease-context review — 13 frozen EWAS tasks\n\n" +
        "`analysis_status: exploratory_posthoc`; `can_change_primary_claim: false`; " +
        "`can_change_representation: false`; `can_change_ewas_panel: false`.\n\n" +
        "Fixed top 3 by |summed signed OOF contribution| among enriched_and_used mark×family groups. " +
        "Unresolved groups retain their rank. Grades refer to each group, not the whole task. " +
        "Primary pairs match chromosome × Infinium type; equal core breadth is not established.\n\n" +
        _table(summary[["EWAS", "top_concordant_regulatory_programs", "literature_support", "literature_support_sources", "interpretation"]]) + "\n")
    report = ["# Disease-context review dei 13 task EWAS\n",
        "`analysis_status: exploratory_posthoc` · `can_change_primary_claim: false` · "
        "`can_change_representation: false` · `can_change_ewas_panel: false`.\n",
        "## Risultato e limiti dell’interpretazione\n",
        "Sono stati revisionati tutti i 13 task e tutti i 39 gruppi selezionati. Il supporto più specifico riguarda "
        "i programmi immunitari H3K4me1/H3K27ac di RA e il programma mieloide H3K4me1 di IHD. "
        "Queste sono interpretazioni compatibili con letteratura indipendente, non validazioni degli stessi CpG né del classificatore. "
        "I 12 gruppi other_unresolved restano nella selezione e non ricevono interpretazioni di tessuto. "
        "Non tutti i top 3 di un task ricevono il medesimo supporto.\n",
        "**Correzione della premessa sul matching.** Il manifesto congelato realmente usato (`configs/ewas_v3/main_trait_panel.yaml`, "
        "`matching.main`) specifica `Exact chromosome x Infinium type; 1:1 without replacement`; "
        "`Campaign.pairs()` legge le coppie `primary/main`. Non documenta matching su core-breadth decile, gene region o CpG context. "
        "La formulazione sul controllo di core breadth nel precedente REPORT.md è quindi non supportata dal manifesto effettivo. "
        "Nessun file precedente è stato riscritto: questa revisione conserva le coppie e riporta la correzione. "
        "Gli effetti sono differenze sui controlli congelati; non dimostrano una composizione differente a uguale breadth globale o un meccanismo indipendente da essa.\n",
        "## Regola congelata prima delle nuove ricerche\n",
        "Per task: feature_level=mark_tissue, classification=enriched_and_used, al massimo tre gruppi, ordine decrescente "
        "di |mean_signed_contribution_difference|, pareggi per mark e family alfabetici. La concordanza originaria richiede "
        "limite inferiore del CI >0 sia per occurrence sia per contributo. Nessuna selezione per q, AUROC o plausibilità. "
        "La fonte completa contiene 3.484 righe, incluse quelle non valutabili; tutti i gruppi selezionati sono stratum=all. La regola è congelata prima della ricerca "
        "bibliografica di questa revisione, dopo che i risultati numerici erano già disponibili: non è una preregistrazione prospettica.\n",
        "La revisione usa due ricerche mirate per ognuno dei 27 gruppi risolti: 51 query, alcune condivise fra mark. "
        "Le ricerche successive servono a recuperare/verificare le pubblicazioni già individuate. Non è una systematic review esaustiva. "
        "Le pubblicazioni EWAS originali del pannello sono escluse dal supporto indipendente. Per i gruppi non risolti non si inventa una family da ricercare.\n",
        "Strong richiede malattia/endpoint, famiglia e mark precisi con supporto al programma. Moderate manca del mark preciso "
        "o della direzione; indirect riguarda contesti/endpoint collegati ma diversi. Not_found significa non trovato nel percorso documentato, "
        "non assenza di letteratura. Not_contextualizable conserva l’incertezza della mappatura. Contradictory_or_mixed "
        "segnala evidenza che non sostiene una direzione biologica uniforme; non dichiara una contraddizione statistica fra endpoint diversi.\n",
        "## Tabella supplementare completa\n",
        _table(summary[["EWAS", "top_concordant_regulatory_programs", "literature_support"]]) + "\n",
        "## Effect size, copertura e giudizio per ciascun task\n",
        "ΔO è la differenza media di occurrence normalizzata per i biosample effettivamente assayed nel gruppo. "
        "ΔC è la differenza media del contributo logit OOF sommato sulle tracce del gruppo. CI 95% dal bootstrap cromosomico già congelato. "
        "La copertura conta termini biosample, non donatori indipendenti. I valori di ΔC non sono confrontabili come importanza assoluta fra task. "
        "Il ranking non usa la normalizzazione per numero di contesti. Tutti gli effetti/CIs/q originali restano nel parquet dettagliato.\n"]
    for task in tasks:
        g = groups[groups.task == task]
        report.extend([f"### {g.trait.iloc[0]} (`{task}`)\n",
                       f"Tessuto EWAS: {g.source_EWAS_sample_tissue.iloc[0]}; AUROC H+D principale: {auroc[task]:.3f} "
                       "(solo descrittiva; non usata per la revisione).\n"])
        table = []
        for r in g.itertuples():
            table.append(dict(rank=r.rank,programma=f"{r.mark} × {r.tissue_group}",
                copertura=int(r.assay_coverage),tracce=int(r.group_size),contesti=int(r.n_biological_contexts),
                delta_O=f"{r.paired_delta:.6f} [{r.ci_lo_occurrence:.6f}, {r.ci_hi_occurrence:.6f}]",
                delta_C=f"{r.mean_signed_contribution_difference:.6f} [{r.ci_lo_contribution:.6f}, {r.ci_hi_contribution:.6f}]",
                supporto=r.literature_support))
        report.append(_table(pd.DataFrame(table)) + "\n")
        for r in g.itertuples():
            citations = ", ".join(f"[{sources[s]['source_id']}]({sources[s]['url']})" for s in r.source_ids.split(";") if s)
            report.append(f"{r.rank}. {r.review_note_it}" + (f" Fonte/i: {citations}." if citations else "") + "\n")
    report.extend(["## Esempi candidati per il testo principale\n",
        "RA rimane l’esempio più articolato: rank 1 immune H3K4me1 e rank 3 immune H3K27ac hanno supporto strong, "
        "mentre rank 2 è other_unresolved. Non descrivere l’intero top 3 come immunitario. Come ulteriore esempio proponibile "
        "solo sul piano editoriale: **IHD, H3K4me1 immune/mieloide**. I suoi rank 2 e 3 restano non risolti. "
        "Nessun secondo esempio aggiuntivo supera la regola prespecificata; non è stato sostituito alcun gruppo per ottenerlo. "
        "Il limite sul matching deve comparire in qualsiasi formulazione proposta. Nessun main text o claim principale è modificato.\n",
        "Possibile formulazione prudente: «Le tracce enhancer immunitarie H3K4me1/H3K27ac sono più frequenti nei CpG associati "
        "a RA rispetto ai controlli congelati e contribuiscono positivamente alla separazione OOF. Questo è compatibile con "
        "evidenza indipendente sui programmi enhancer immunitari nella RA.» Per IHD la compatibilità riguarda enhancer "
        "mieloid-specific, con supporto genetico/funzionale al locus LIPA; non si afferma che LIPA sia il locus responsabile dei nostri effetti.\n",
        "Per Crohn, mantenere separati il supporto alla regolazione immunitaria e l’evidenza di H3K27me3 ridotto nei macrofagi "
        "dei pazienti. L’arricchimento di overlap in epigenomi di riferimento non misura un aumento del mark nel paziente. "
        "Per i task oncologici con EWAS nel sangue, un segnale immune può riflettere cellule circolanti, risposta sistemica o composizione cellulare: "
        "questa revisione non discrimina tali spiegazioni. Prestazioni predittive e concordanza numerica non obbligano a una spiegazione specifica della malattia.\n",
        "## Bibliografia verificata e indipendenza\n"])
    for s in evidence["sources"]:
        report.append(f"- **{s['source_id']}** — [{s['title']}]({s['url']}). PMID {s['PMID']}; DOI {s['DOI']}. "
                      f"Modello: {s['species']}. {s['verified_finding']} {s['independence']}\n")
    report.extend(["## Provenienza e verifiche\n",
        "Validazione finale: test unitari e integrazione reale completati con successo. "
        "Esecuzione limitata a due CPU tramite affinità, thread numerici limitati e priorità nice=10.\n",
        "16 pubblicazioni primarie verificate usando il full text dell’API ufficiale NCBI BioC; il log documenta "
        "anche CAPTCHA/errori del browser e i tentativi di recupero. Nessun articolo completo è redistribuito negli output. "
        "Il manifesto registra gli hash di protocollo, selezione, tabella congiunta e fonti curate, oltre alla provenienza "
        "originale (candidate, CSR, catalogo, mapping, coppie, SVD, seed e commit). Zero modelli addizionali; zero nuovi esperimenti GPU. "
        "Nessun nuovo bootstrap o test di associazione. `supplementary_disease_context_table.tsv/parquet` conserva tutti i task, "
        "`group_literature_review.tsv/parquet` tutti i 39 gruppi e i valori originali completi.\n"])
    (out / "REPORT.md").write_text("\n".join(report))
    snapshot = json.loads((out / "protected_inputs_snapshot.json").read_text())
    n_protected = _check_protected(root, snapshot)
    status = dict(**FLAGS, n_tasks=13, n_selected_groups=len(groups), n_unresolved=int((groups.tissue_group == "other_unresolved").sum()),
                  support_counts=groups.literature_support.value_counts().to_dict(),
                  main_text_candidates=summary.loc[summary.main_text_candidate, "task"].tolist(),
                  n_verified_primary_sources=len(sources),n_targeted_search_queries=len(search["entries"]),
                  n_protected_existing_files_unchanged=n_protected, models_fitted=0,
                  test_exit_code=test_result["exit_code"],
                  execution_cpu_affinity=sorted(os.sched_getaffinity(0)),
                  numerical_thread_limits={name: os.environ.get(name) for name in
                      ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ARROW_NUM_THREADS"]},
                  matching_limitation="Frozen main matching is chromosome x Infinium type; no documented core-breadth matching")
    (out / "review_validation.json").write_text(json.dumps(status, indent=2) + "\n")
    provenance = {**frozen, **FLAGS, "evidence_review_hash": sha(root / CFG / "evidence_review.yaml"),
                  "panel_manifest_hash": sha(panel_path), "review_module_hash": sha(Path(__file__)),
                  "validation_launcher_hash": sha(root / "scripts/regulatory_mechanistic_attribution_v1/disease_context_review_v1/run_validation.py"),
                  "resource_limits_hash": sha(root / "scripts/regulatory_mechanistic_attribution_v1/disease_context_review_v1/resource_limits.py"),
                  "review_validation": status, "review_date_utc": "2026-10-06"}
    # Each review artifact has its own flags and inherited mechanistic provenance.
    for artifact in sorted(out.iterdir()):
        if artifact.is_file() and not artifact.name.endswith(".manifest.json"):
            manifest = {**provenance, "artifact": str(artifact.relative_to(root)), "artifact_sha256": sha(artifact)}
            (out / (artifact.name + ".manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "complete.manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return status
