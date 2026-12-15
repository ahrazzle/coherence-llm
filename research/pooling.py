"""Offline GIT reanalysis. Pinned code, historical local cache inputs, no writes there."""
import hashlib
import json
import os
from pathlib import Path
import sys

for k in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.dont_write_bytecode = True
pm = Path(os.environ["PM"])
pin = Path(os.environ["PINNED"])
E15 = "experiments/exp_next_15_multimodel_harvesting"
E16 = "experiments/exp_next_16_stage_s3_living_mind_confirmatory"
sys.path.insert(0, str(pin / E15))
import numpy as np
import bench_exp_next_15_multimodel_harvesting as bench
from zero_nn.living_mind_organ_transplant import harvest_soft_gated_multimodel_bundle as fuse

def check(ok, why):
    if not ok:
        raise ValueError(why)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p, expected):
    check(digest(p) == expected, p.name)
    return json.loads(p.read_bytes())

def same(left, right):
    return np.allclose(left, right, rtol=0, atol=1e-12)

def examine(num, folder, ref, refsha, seed, embed):
    cache = pm / folder / "cache"
    reference = read(pm / "results" / ref, refsha)
    f = cache / f"exp_next_{num}_traces_manifest.json"
    man = json.loads(f.read_bytes())
    check(man["mode"]=="real_mlx_single_draw" and man["seed"]==num*1000, "manifest")
    inputs = {f.name:digest(f)}
    f = cache / f"exp_next_{num}_problems.json"
    probs = read(f,man["sha256_locks"]["problems_json"])
    inputs[f.name] = digest(f)
    train,test = ([p for p in probs if p["split"]==s] for s in ("train","test"))
    ids = lambda rows: {p["problem_id"] for p in rows}
    check(len(ids(train))==len(train)==270 and len(ids(test))==len(test)==180 and
          not ids(train).intersection(ids(test)), "split")
    check(not ({(x["domain"],tuple(x["ops"])) for x in train} &
               {(x["domain"],tuple(x["ops"])) for x in test}), "overlap")
    route = bench.build_unsupervised_routing(train,test,embed)
    sec,moves = route["pid_to_sec"],route["pid_to_moves"]
    obs = {}
    for name, record in man["donors"].items():
        f=cache/record["trace_file"]
        check(digest(f)==record["trace_sha256"], f.name)
        inputs[f.name]=digest(f)
        tr={}
        for row in map(json.loads,f.read_text().splitlines()):
            if row["split"]=="train":
                # Original helper also collects truth flags, unused by any model.
                # Replace them with constants before calling it.
                row["step_transition_correct"]=[False]*len(row["parsed_step_states"])
                tr[row["problem_id"]]=row
        check(set(tr)==ids(train), "train traces")
        obs[name]=bench.extract_donor_observables(train,tr,sec,moves)
    names=list(obs)
    shared={s:sorted(set().union(*(obs[d]["init_symbols"][s] for d in names)), key=repr)
            for s in range(3)}
    def args(selected):
        return dict(donor_transitions={d:obs[d]["transitions"] for d in selected},
                    donor_paths_2step={d:obs[d]["paths_2step"] for d in selected},
                    donor_closed_loops={d:obs[d]["closed_loops"] for d in selected},
                    expected_steps_by_sector=obs[names[0]]["expected_steps"],
                    sector_init_symbols=shared,centroids=route["sector_centroids"],
                    n_sectors=3,n_moves=4,fiber_dim=24,cc_steps=80,shrink_lambda=0.0,
                    prior_strength=2.,seed=seed)
    def score(bundle,shuffle=None):
        ev=bench.evaluate_bundle_on_test(bundle,test,route["X_test"],sec,moves,shuffle_steps_seed=shuffle)
        check(ev["test_cand_oov"]==0 and len(ev["fold_accs"])==20, "coverage")
        check(same(sum(ev["fold_accs"])/20,ev["overall_acc"]), "mean")
        return ev

    arms={}
    include={}
    weights={}
    for label,selected,screen in [("all",names,False),("screen",names,True),
                                   *(([("omit_small",names[:-1],False)]) if num==16 else [])]:
        if label=="omit_small":
            check(names[-1]=="qwen3_06b","donor order")
        for tag,power in [("equal",0.),("sqrt",0.5)]:
            r=fuse(**args(selected),power=power,abs_coherence_floor=.30 if screen else 0.,
                   rel_coherence_floor=.45 if screen else 0.,min_tau=.01)
            eligible=r["gated_in_by_sector"]
            if not screen:
                check(all(set(x)==set(selected) for x in eligible.values()), "ineligible donor")
            if tag=="equal":
                include[label]=eligible
                coords=r["bundle"]["sector_fibers"]
            else:
                check(eligible==include[label], "gate changed")
                for s,old in coords.items():
                    new=r["bundle"]["sector_fibers"][s]
                    check(old["state_to_idx"]==new["state_to_idx"] and
                          np.array_equal(old["Z_fiber"],new["Z_fiber"]), "geometry changed")
                weights[label]=r["weights_by_sector"]
            arms[label+"_"+tag]=score(r["bundle"])
    if num==15:
        prior=reference["family3_multimodel_geometric_harvesting"]["models"]
        historic=bench.harvest_multimodel_geometric_bundle(**args(names),power=0.,min_tau=1.)
        original=score(historic["fused_bundle"])
        anchor="unweighted_pooled_multidonor"
    else:
        prior=reference["family1_soft_gated_pooling_and_byzantine"]["models"]
        original=arms["screen_sqrt"]
        anchor="soft_gated_4model"
    check(same(original["fold_accs"],prior[anchor]["fold_accs"]), "published folds")
    for a in prior.values():
        check(same(sum(a["fold_accs"])/20,a["overall_acc"]), "historic mean")
    comparisons={}
    for a,b in [("screen_sqrt","screen_equal"),("screen_equal","all_equal"),
                ("all_sqrt","all_equal"),("screen_sqrt","all_sqrt")]+(
                    [("omit_small_equal","all_equal"),("screen_equal","omit_small_equal")] if num==16 else []):
        delta=np.subtract(arms[a]["fold_accs"],arms[b]["fold_accs"])
        comparisons[a+" minus "+b]=dict(delta_pp=float(delta.mean()*100),
             wins=int(sum(delta>1e-12)),ties=int(sum(abs(delta)<=1e-12)),losses=int(sum(delta< -1e-12)))
    if "--symbols" in sys.argv:
        from symbols import discrete
        return discrete(obs,shared,route,weights["screen"],score)
    if "--cross" in sys.argv:
        from cross import crossed
        return crossed(num,obs,shared,route,weights["screen"],score,seed)
    return dict(inputs=inputs,seed=seed,reference_sha256=refsha,replayed=anchor,reference=original,
                reported_arms={k:v["overall_acc"] for k,v in prior.items()},included=include,
                soft_weights=weights,arms=arms,contrasts=comparisons)

bench.CC_ATLAS_PATH=pm/E15/"cache"/"cc_dirjw_p05_80st_s911.npz"
bench.GPT2_TOK_PATH=pm/E15/"cache"/"gpt2_tokenizer.json"
embed=bench.load_cc_embedder()
out={"tier":"PRELIMINARY / EXPLORATORY","code":"2eb1ee929c336c71ac6866d9e9bfd290ff956e86",
     "atlas":digest(bench.CC_ATLAS_PATH),"tokenizer":digest(bench.GPT2_TOK_PATH)}
out["harvest15"]=examine(15,E15,"exp_next_15_multimodel_harvesting_results.json",
    "59446d4c7ebadde16868926ec9856399d1ddb18cecc89bc33c94227d6ed96f2b",15301,embed)
out["harvest16"]=examine(16,E16,"exp_next_16_stage_s3_living_mind_results.json",
    "a36a06ad198d8f8884d5d1a4350b2a8eea8414c3adf62828760ab673ea4f7a82",16101,embed)
check(not set(sys.modules).intersection(["torch","mlx","tensorflow","sklearn","transformers","jax"]),"ML import")
print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))
