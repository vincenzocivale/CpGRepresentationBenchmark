#!/usr/bin/env python
"""Build the bounded review tables and report; does not run any models."""
import json
from pathlib import Path
import sys

from resource_limits import limit_cpu
limit_cpu()

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from cpg_repr_benchmark.regulatory_disease_context_review import run

if __name__ == '__main__':
    print(json.dumps(run(ROOT), indent=2))
