#!/usr/bin/env python3
"""Run isolated post-hoc stages with explicit audit gates."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cpg_repr_benchmark.regulatory_mechanistic_attribution import Campaign

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['metadata','profiles','enrichment','attribution','concordance','figures','reconstruction-audit','reconstruction'])
    a=p.parse_args()
    c=Campaign(ROOT)
    if a.stage=='metadata':
        audit=c.metadata()
        for k in ['n_unique_histone_marks','n_unique_biosamples','n_contexts','biosample_type_tracks','tissue_group_biosamples','marks_passing_all_biosample_gate','marks_failing_all_biosample_gate']:
            print(k,audit[k],flush=True)
    elif a.stage=='profiles':c.profiles()
    elif a.stage=='enrichment':c.enrichment()
    elif a.stage=='attribution':c.attribution()
    elif a.stage=='concordance':c.concordance()
    elif a.stage=='figures':
        from cpg_repr_benchmark.regulatory_mechanistic_reporting import figures
        figures(c)
    elif a.stage=='reconstruction':
        from cpg_repr_benchmark.regulatory_mechanistic_reporting import reconstruction_association
        reconstruction_association(c)
    elif a.stage=='reconstruction-audit':
        from cpg_repr_benchmark.regulatory_mechanistic_reporting import reconstruction_audit
        reconstruction_audit(c)
if __name__=='__main__':main()
