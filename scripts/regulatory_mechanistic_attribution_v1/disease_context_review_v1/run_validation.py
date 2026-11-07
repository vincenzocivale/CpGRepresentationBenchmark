#!/usr/bin/env python
"""Validate and finalize this review using at most two CPU cores."""
import json
import os
from pathlib import Path
import subprocess
import sys

from resource_limits import limit_cpu

cpus = limit_cpu()
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/regulatory_mechanistic_attribution_v1/disease_context_review_v1'
PYTHON = sys.executable
env = dict(os.environ, RUN_MECHANISTIC_INTEGRATION='1')
command = [PYTHON, '-m', 'pytest', '-q', 'tests/test_regulatory_disease_context_review.py',
           'tests/test_regulatory_mechanistic_attribution.py']
if __name__ == '__main__':
    print(json.dumps(dict(cpu_affinity=cpus, numerical_threads=len(cpus),
                          nice=os.getpriority(os.PRIO_PROCESS, 0))), flush=True)
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    print(f'pytest PID: {process.pid}', flush=True)
    stdout, stderr = process.communicate()
    result = dict(analysis_status='exploratory_posthoc', can_change_primary_claim=False,
                  can_change_representation=False, can_change_ewas_panel=False,
                  command=command, cpu_affinity=cpus, numerical_threads=len(cpus),
                  exit_code=process.returncode, stdout=stdout, stderr=stderr)
    (OUT / 'test_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(stdout, flush=True)
    if stderr:
        print(stderr, file=sys.stderr, flush=True)
    if process.returncode:
        raise SystemExit(process.returncode)
    subprocess.run([PYTHON, str(Path(__file__).with_name('make_report.py'))],
                   cwd=ROOT, env=env, check=True)
