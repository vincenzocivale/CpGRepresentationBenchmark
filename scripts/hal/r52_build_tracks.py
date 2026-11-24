"""R52: <store>.tracks.tsv (column, name, group + source columns) for sei_functional_native and ntv3_post_functional_native.
Sei: data/external/sei/model/target.names ("cell | assay | source | id", row order = h5 column order).
NTv3: config.json of InstaDeepAI/NTv3_650M_post (bigwigs_per_species.human = column order; names are bare accessions), joined to the public
Borzoi targets_human.txt (data/external/borzoi/, from github.com/calico/borzoi/data/targets_human.txt.gz) by accession taken from the file path.
usage: python scripts/hal/r52_build_tracks.py"""
import glob
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; REP = ROOT / "data/cache/representations"
HIST = r"^(H[1-4]|Histone)"


def sei():
    rows = [l.rstrip("\n").split(" | ") for l in open(ROOT / "data/external/sei/model/target.names")]
    t = pd.DataFrame({"column": range(len(rows)), "name": [" | ".join(r) for r in rows], "cell": [r[0] for r in rows], "assay": [r[1] for r in rows], "source": [r[-2] if len(r) == 4 else "" for r in rows]})
    t["group"] = "tf"  # every ChIP-seq assay that is not a histone/open-chromatin one (includes Pol2, CTCF, chromatin regulators)
    t.loc[t.assay.str.match(HIST), "group"] = "histone"
    t.loc[t.assay.str.startswith(("DNase", "ATAC")), "group"] = "dnase_atac"
    t.loc[t.assay.str.startswith("FAIRE"), "group"] = "other"
    assert len(t) == 21907
    return t


def ntv3():
    cfg = json.load(open(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--InstaDeepAI--NTv3_650M_post/snapshots/*/config.json"))[0]))
    names = cfg["bigwigs_per_species"]["human"]; assert len(names) == len(set(names)) == 7362
    b = pd.read_csv(ROOT / "data/external/borzoi/targets_human.txt", sep="\t", index_col=0)
    acc = b.file.str.extract(r"/([^/]+)/summary/")[0].fillna(b.identifier)  # recount3 (GTEx, K-562) files have no summary/ dir: identifier is the id
    st = b.file.str.extract(r"coverage([+-])\.w5")[0].map({"+": "_P", "-": "_M"}).fillna("")
    b = b.assign(key=acc + st, assay=b.description.str.split(":").str[0], desc=b.description.str.split(":", n=1).str[1], src=b.file.str.extract(r"human/([^/]+/[^/]+)/")[0])
    assert not b.key.duplicated().any()
    t = pd.DataFrame({"column": range(len(names)), "name": names}).merge(b[["key", "assay", "desc", "src", "identifier"]], left_on="name", right_on="key", how="left")
    assert t.assay.notna().all(), t[t.assay.isna()].name.tolist()[:10]
    t["group"] = t.assay.map({"CHIP": "tf", "DNASE": "dnase_atac", "ATAC": "dnase_atac", "CAGE": "cage", "RNA": "rna_seq"})
    t.loc[(t.assay == "CHIP") & t.desc.str.match(HIST), "group"] = "histone"  # description "CHIP:<target>:<biosample>" -> desc starts with the target
    assert t.group.notna().all()
    return t.drop(columns="key").rename(columns={"desc": "description", "src": "data_source", "identifier": "borzoi_identifier"})


if __name__ == "__main__":
    for store, t in (("sei_functional_native", sei()), ("ntv3_post_functional_native", ntv3())):
        assert (t.column.to_numpy() == range(len(t))).all()
        t.to_csv(REP / f"{store}.tracks.tsv", sep="\t", index=False); print(store, len(t), t.group.value_counts().to_dict())
