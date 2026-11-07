"""Checks that literature plausibility cannot alter frozen program selection."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cpg_repr_benchmark.regulatory_disease_context_review import (
    CFG, REL, main_text_eligible, select_top3, validate_evidence,
)


def fixture():
    tasks = [f"task_{i}" for i in range(13)]
    rows = []
    for task in tasks:
        for mark, family, delta, classification, level in [
            ("H3K4me1", "other_unresolved", 0.5, "enriched_and_used", "mark_tissue"),
            ("H3K27ac", "immune", 0.4, "enriched_and_used", "mark_tissue"),
            ("H3K36me3", "brain", 0.4, "enriched_and_used", "mark_tissue"),
            ("DNase", "disease_plausible", 0.1, "enriched_and_used", "mark_tissue"),
            ("H3K9me3", "immune", 9.0, "neither", "mark_tissue"),
            ("H3K4me3", "", 8.0, "enriched_and_used", "mark"),
        ]:
            rows.append(dict(task=task, stratum="all", mark=mark, tissue_group=family,
                mean_signed_contribution_difference=delta, classification=classification, feature_level=level))
    return pd.DataFrame(rows), tasks


def test_selection_keeps_unresolved_does_not_replace_with_plausible_group():
    joined, tasks = fixture()
    selected = select_top3(joined, tasks)
    assert len(selected) == 39
    assert (selected.groupby("task").first().tissue_group == "other_unresolved").all()
    assert "disease_plausible" not in set(selected.tissue_group)
    assert "H3K9me3" not in set(selected.mark)
    assert "H3K4me3" not in set(selected.mark)


def test_ties_and_order_are_deterministic_under_shuffling():
    joined, tasks = fixture()
    a = select_top3(joined, tasks)
    b = select_top3(joined.sample(frac=1, random_state=17), tasks)
    pd.testing.assert_frame_equal(a, b)
    assert a[a.task == tasks[0]].mark.tolist() == ["H3K4me1", "H3K27ac", "H3K36me3"]


def test_no_task_removal_or_sensitivity_stratum_selection():
    joined, tasks = fixture()
    with pytest.raises(ValueError, match="13"):
        select_top3(joined[joined.task != tasks[-1]], tasks)
    joined.loc[0, "stratum"] = "cell_line"
    with pytest.raises(ValueError, match="stratum"):
        select_top3(joined, tasks)


def test_duplicate_groups_fail():
    joined, tasks = fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        select_top3(pd.concat([joined, joined.iloc[:1]]), tasks)


def test_strong_grade_requires_exact_disease_family_and_mark():
    selected = pd.DataFrame([dict(task="ra", rank=1, tissue_group="immune")])
    evidence = dict(sources=[dict(source_id="paper", PMID="123", source_type="primary_patient")],
        group_reviews=[dict(task="ra", rank=1, literature_support="strong", source_ids=["paper"],
            disease_or_endpoint_matches=True, selected_family_matches=True, exact_mark_verified=False)])
    with pytest.raises(ValueError, match="exact disease"):
        validate_evidence(selected, evidence, set())
    evidence["group_reviews"][0]["exact_mark_verified"] = True
    validate_evidence(selected, evidence, set())
    with pytest.raises(ValueError, match="Original frozen EWAS"):
        validate_evidence(selected, evidence, {"123"})


def test_unknown_family_cannot_be_promoted_by_literature():
    selected = pd.DataFrame([dict(task="ra", rank=1, tissue_group="other_unresolved")])
    evidence = dict(sources=[], group_reviews=[dict(task="ra", rank=1, literature_support="strong", source_ids=[])])
    with pytest.raises(ValueError, match="no substitution"):
        validate_evidence(selected, evidence, set())


def test_contradictory_group_prevents_main_text_promotion():
    assert main_text_eligible(["strong", "not_contextualizable", "moderate"])
    assert not main_text_eligible(["moderate", "moderate", "not_found"])
    assert not main_text_eligible(["strong", "contradictory_or_mixed", "not_contextualizable"])


def test_real_frozen_selection_and_source_exclusions():
    root = Path(__file__).resolve().parents[1]
    panel = yaml.safe_load((root / "configs/ewas_v3/main_trait_panel.yaml").read_text())
    tasks = [t["task"] for t in panel["main_tasks"]]
    source = root / "outputs/regulatory_mechanistic_attribution_v1/ewas_enrichment_attribution_concordance.parquet"
    if not source.exists():
        pytest.skip("Real campaign source not present")
    selected = select_top3(pd.read_parquet(source), tasks)
    frozen = pd.read_csv(root / REL / "selected_top3_frozen.tsv", sep="\t")
    keys = ["task", "rank", "mark", "tissue_group"]
    assert selected[keys].to_dict("records") == frozen[keys].to_dict("records")
    assert len(selected) == 39
    assert (selected.tissue_group == "other_unresolved").sum() == 12
    evidence = yaml.safe_load((root / CFG / "evidence_review.yaml").read_text())
    excluded = {str(t["PMID"]).removesuffix(".0") for t in panel["main_tasks"]}
    validate_evidence(frozen, evidence, excluded)
    assert len(evidence["sources"]) == 16
