#!/usr/bin/env bash
# Re-run the dune queue until every job has a done marker (max 6 passes); runs killed on the shared host restart from scratch.
cd /data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark
for i in 1 2 3 4 5 6; do
  nice -n 10 ~/miniconda3/envs/cpg-repr-benchmark/bin/python scripts/run_remote_queue_host.py scripts/remote_queue_jobs_dune.txt dune 1 >> outputs/logs/remote_queue_dune.log 2>&1
  missing=0
  while read n c; do case "$n" in \#*|"") continue;; esac; [ -e outputs/logs/remote_queue_done/$n ] || missing=1; done < scripts/remote_queue_jobs_dune.txt
  [ $missing = 0 ] && break
  echo "$(date) retry pass $i incomplete, sleeping 120s" >> outputs/logs/remote_queue_dune.log; sleep 120
done
