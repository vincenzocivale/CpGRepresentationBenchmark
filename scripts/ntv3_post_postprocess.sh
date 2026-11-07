#!/bin/bash
# Waits for the NTv3 extraction chain, then runs audits and fills sha256 into configs. Log: outputs/representation_audit/ntv3_post_final_audit.log
cd /data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark; export PYTHONPATH=src HF_HUB_OFFLINE=1
P=.venv-cpgpt/bin/python; R=data/cache/representations; A=outputs/representation_audit; LOG=$A/ntv3_post_final_audit.log
until [ -f $R/ntv3_post_functional_native.h5.json ] || grep -q FAILED_POST $A/ntv3_post_extract.log; do sleep 60; done
grep -q FAILED_POST $A/ntv3_post_extract.log && { echo "POST EXTRACTION FAILED" > $LOG; exit 1; }
{
for k in latent functional; do $P scripts/audit_representation_store.py --store $R/ntv3_post_${k}_native.h5 --n 600 --hash > $A/ntv3_post_${k}_store_audit.txt 2>&1; echo "store audit $k exit=$?"; done
$P scripts/build_ntv3_post_embedding.py --effective-dims $R/ntv3_post_latent_native.h5 $R/ntv3_post_functional_native.h5 > $A/ntv3_post_effective_dims.json
flock /data2/home/vcivale/.gpu_extract.lock $P scripts/audit_ntv3_post_coordinates.py --n 600 --store $R/ntv3_post_latent_native.h5 --functional-store $R/ntv3_post_functional_native.h5 --compare-centered 40 --out $A/ntv3_post_coord_audit.json; echo "coord audit exit=$?"
} > $LOG 2>&1
until [ -f $R/ntv3_pre_latent_native.h5.json ] || grep -q FAILED_PRE $A/ntv3_pre_extract.log; do sleep 60; done
{
$P scripts/audit_representation_store.py --store $R/ntv3_pre_latent_native.h5 --n 600 --hash > $A/ntv3_pre_latent_store_audit.txt 2>&1; echo "pre store audit exit=$?"
$P scripts/build_ntv3_post_embedding.py --effective-dims $R/ntv3_pre_latent_native.h5 > $A/ntv3_pre_effective_dims.json
$P - <<'PY'
import json
R="data/cache/representations/"
sha={n: json.load(open(f"{R}{n}.h5.json"))["sha256"] for n in ("ntv3_post_latent_native","ntv3_post_functional_native","ntv3_pre_latent_native")}
json.dump(sha, open("outputs/representation_audit/ntv3_post_sha256.json","w"), indent=1); print(sha)
PY
$P scripts/_gen_ntv3_configs.py --fill-sha outputs/representation_audit/ntv3_post_sha256.json
rm -f $R/ntv3_post_smoke*.h5* $R/ntv3_pre_smoke*.h5*
echo POSTPROCESS_DONE
} >> $LOG 2>&1
