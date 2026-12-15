"""Recount the five-recipient causal centroid experiment from item-level hit arrays."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def verified(path, sha):
    b=path.read_bytes()
    check(hashlib.sha256(b).hexdigest()==sha,path.name)
    return json.loads(b)

study=Path(os.environ["CENTROID"])
sha="a74b14841c9d21b16f0abfe9d0cda80330ee62a5e577784342b9f98425bda5ec"
r=verified(study/"results/platonic_centroid_causal_results.json",sha)
ds=verified(study/"results/clean_dataset.json",r["provenance"]["dataset_sha256"])
items={row["id"]:row for row in ds["items"]}
check(hashlib.sha256((study/"run_platonic_centroid_causal.py").read_bytes()).hexdigest()
      ==r["provenance"]["script_sha256"],"driver")
def summary(rows):
    results={k:sum(x[k] for x in rows) for k in rows[0]}
    comparisons={}
    for arm in ("uniform","weighted"):
        for control in ("best","best_pair","recipient_mean"):
            comparisons[arm+"_vs_"+control]={
                "gain":sum(x[arm]>x[control] for x in rows),
                "loss":sum(x[arm]<x[control] for x in rows)}
    return {"n":len(rows),"hits":results,"switches":comparisons}

all_rows=[]
dm=[]
by_recipient={}
pairs=None
groups=collections.defaultdict(list)
for name,rec in r["per_recipient"].items():
    e=rec["E1"]
    if pairs is None:
        pairs=rec["test_pairs"]
        check(len(pairs)==358 and all(len(set(col))==358 for col in zip(*pairs)),"pairing")
    check(rec["test_pairs"]==pairs,"recipients")
    donors=e["donors_matched_hits"]
    check(len(donors)==4 and name not in donors,"leave-out")
    best=max(sorted(donors), key=lambda d:rec["selected_layers"]["best_pair_layer"][d]["val_acc"])
    rows=[]
    for i,(base,source) in enumerate(pairs):
        a,b=items[base],items[source]
        check(a["split"]==b["split"]=="test" and a["relation_id"]==b["relation_id"] and
              a["subject"]!=b["subject"] and a["object"]!=b["object"],"derangement")
        n=sum(d[i] for d in donors.values())
        x=dict(uniform=e["centroid_unif_hits"][i],weighted=e["centroid_wtd_hits"][i],
               best=donors[best][i], best_pair=e["donors_opt_hits"][best][i],
               recipient_mean=e["bspace_ens_hits"][i],self_swap=e["self_hits"][i],
               shuffle=e["centroid_shuf_hits"][i],donor_mean=n/4)
        rows.append(x)
        groups[n].append(x)
    by_recipient[name]={"selected":best,**summary(rows)}
    all_rows.extend(rows)
    q=e["dark_memories"]
    dm.extend(zip(q["centroid_hits"],q["mean_recalling_donor_hits"],q["bspace_ens_hits"],strict=True))
s=summary(all_rows)
for arm,key in [("donor_mean","H1_centroid_vs_mean_donor"),("best","H1b_centroid_vs_val_best_donor"),
                ("recipient_mean","H1_vs_bspace_ensemble"),("shuffle","H1_vs_shuffled_null")]:
    reported=r["confirmatory_stats"][key]
    for metric,side in (("uniform","a"),(arm,"b")):
        check(math.isclose(s["hits"][metric]/s["n"],reported["mean_"+side]),key)
c,d,e=map(mean,zip(*dm))
prior=r["confirmatory_stats"]
check(math.isclose(prior["H2_dm_centroid_vs_mean_donor"]["mean_a"],c) and
      math.isclose(prior["H2_dm_centroid_vs_mean_donor"]["mean_b"],d) and
      math.isclose(prior["H2_dm_vs_bspace_ensemble"]["mean_b"],e),"DM")
ladder_sha="9c5bb8b48b279ee0513a39354c0baf1ef6e21b46eab4f16dc0bf58be43cf3a91"
ladder=verified(Path(os.environ["PM"])/"results/results_model_size_ladder_gpu.json",ladder_sha)
live=ladder["live_steering_qwen25"]
model_summary={}
for k,v in ladder["static_e6_d192"].items():
    z=v["donors"]
    sm={"static_top10_pct":{n:z[n]["top10"] for n in ("ZeroNN_1B_D768_red","ZeroNN_1B_D768_unred",
                                                     "ZeroNN_200M_0pctWiki_D768_unred","CTRL_Haar_Random")}}
    if k in live["by_model"]:
        swaps=live["by_model"][k]["unanimous_all"]
        sm["swap_pct"]={n:swaps[n]["acc"] for n in ("ORACLE_donor_hidden","ORACLE_object_centroid",
                         "ZeroNN_1B_D768_red","ZeroNN_1B_D768_unred","ZeroNN_200M_0pctWiki_D768_unred")}
    model_summary[k]=sm
print(json.dumps({"tier":"PRELIMINARY / EXPLORATORY","study_sha256":sha,"ladder_sha256":ladder_sha,
    "total":s,"by_recipient":by_recipient,"by_matched_donor_hit_count":dict(map(
        lambda kv:(kv[0],summary(kv[1])),groups.items())),
    "verified_miss_subset":{"n":len(dm),"uniform":c,"recalling_donor_mean":d,"recipient_mean":e},
    "ladder_reported":model_summary,"unanimous_pairs":live["n_unanimous_all_pairs"]},
    sort_keys=True,indent=2,allow_nan=False))
