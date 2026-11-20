#!/bin/bash
# R46 launcher (CPU only): prep once, then 6 parallel streams (3 arm streams of part a, direct probes, part b for 2 stores), then the summary.
cd /data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark || exit 1
PY="nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=scripts/hal /data2/home/vcivale/miniconda3/envs/cpg-repr-benchmark/bin/python -u scripts/hal/r46_group_alignment.py"
O=outputs/paper_state_info_v1/r46; mkdir -p $O/logs
$PY prep > $O/logs/prep.log 2>&1 || exit 1
$PY a --arms enformer_latent_native alphagenome_locus > $O/logs/a1.log 2>&1 &
$PY a --arms ntv3_post_latent_native sei_latent_native > $O/logs/a2.log 2>&1 &
$PY a --arms cpgpt_large_locus ntv3_pre_latent_native > $O/logs/a3.log 2>&1 &
$PY direct > $O/logs/direct.log 2>&1 &
$PY b --store enformer_functional_native > $O/logs/b_enformer.log 2>&1 &
$PY b --store alphagenome_functional_native > $O/logs/b_alphagenome.log 2>&1 &
wait
$PY summarise > $O/logs/summarise.log 2>&1
