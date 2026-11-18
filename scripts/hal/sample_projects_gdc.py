"""Project of every atlas sample from the GDC API (barcode -> project_id); keeps the old file, writes sample_metadata_gdc.csv.
Usage: python sample_projects_gdc.py [in.csv] [out.csv]. Needs network access to api.gdc.cancer.gov."""
import json, sys, urllib.request
import pandas as pd

ROOT = "/data2/home/vcivale/projects/methylation/CpGRepresentationBenchmark/outputs/encode_atlas_v1/"
src = sys.argv[1] if len(sys.argv) > 1 else ROOT + "sample_metadata.csv"
dst = sys.argv[2] if len(sys.argv) > 2 else ROOT + "sample_metadata_gdc.csv"
s = pd.read_csv(src, keep_default_na=False)  # "NA" is a label here
names = sorted(set(s.sample_name))
proj = {}
for i in range(0, len(names), 500):
    body = json.dumps({"filters": {"op": "in", "content": {"field": "submitter_id", "value": names[i:i + 500]}},
                       "fields": "submitter_id,project.project_id", "size": 1000}).encode()
    req = urllib.request.Request("https://api.gdc.cancer.gov/cases", body, {"Content-Type": "application/json"})
    for h in json.load(urllib.request.urlopen(req, timeout=120))["data"]["hits"]:
        assert proj.setdefault(h["submitter_id"], h["project"]["project_id"]) == h["project"]["project_id"], h  # one project per barcode
s["project_gdc"] = s.sample_name.map(proj).fillna("NA")
s["source"] = ["gdc" if n in proj else "not_in_gdc" for n in s.sample_name]
assert (s.sample_index.to_numpy() == range(len(s))).all()
s.to_csv(dst, index=False)
print(s.source.value_counts().to_dict(), "->", dst)
