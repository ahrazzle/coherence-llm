"""Receive a donor vault without text or questions. Fit only on public calibration data."""
from pathlib import Path
import numpy as np
import torch

from coherence_llm.foldcore_archive import (FoldCoreArchive, FoldCoreArchiveConfig,
                                            PathBoundary, PathSpan, PathManifest)
from coherence_llm.memory.quant import pack_kivi_groupwise, unpack_kivi_groupwise
from coherence_llm.portable import CrossModelAligner, fit_ridge_affine, fit_procrustes_o
from zero_nn.living_mind_organ_transplant import (embed_o_to_so_ambient,
                                                 harvest_soft_gated_multimodel_bundle)
from common import VOCAB, check, sha, tok, name_tokens
from worlds import GATES, WORDS, ROOMS, START, EVENT, RULE, ANSWER

FIELDS = []
for j in range(6):
    FIELDS += [(9*j+1,GATES), (9*j+4,ROOMS), (9*j+6,ROOMS)]
for j in range(3):
    FIELDS += [(54+8*j+2,WORDS), (54+8*j+5,ROOMS)]
FIELDS += [(78+3,GATES),(85+3,GATES)]


class Bridge:
    def __init__(self, folder):
        with np.load(folder/"donor_cal.npz") as src, np.load(folder/"target_cal.npz") as dst:
            self.chart = CrossModelAligner.fit(src["vocab"],dst["vocab"],dim=96,
                         allow_reflection=True,src_name="360",dst_name="135")
            self.dst = self.chart.project_dst(dst["vocab"])
            self.chart.save(folder/"chart.npz")
            x = src["rows"].transpose(1,0,2,3).reshape(30,-1,640)
            y = dst["rows"].transpose(1,0,2,3).reshape(30,-1,384)
        # Each receiver layer gets an independent affine fit on joint content K/V rows.
        # Regularization is scaled by mean feature energy, independent of test scores.
        maps = [fit_ridge_affine(y[i],x[i],alpha=.02) for i in range(30)]
        self.weights = np.stack([m[0] for m in maps]).astype("f")
        self.bias = np.stack([m[1] for m in maps]).astype("f")
        np.savez(folder/"linear.npz",weights=self.weights,bias=self.bias)

    def translate(self, raw):
        return raw @ self.weights + self.bias[:,None,:]

    def symbols(self, raw):
        check(raw.shape==(30,92,640), "layout")
        z = self.chart.project_src_to_dst(raw[0,[j for j,_ in FIELDS]])
        sims = z @ self.dst.T
        labels = []
        for scores,(_,bank) in zip(sims,FIELDS):
            support = [VOCAB.index(w) for w in bank]
            labels.append(bank[int(np.argmax(scores[support]))])
        rules = [labels[j:j+3] for j in range(0,18,3)]
        actors = [labels[j:j+2] for j in range(18,24,2)]
        moves = labels[-2:]
        rooms = sorted(set(x for _,x,_ in rules))
        gates = sorted(set(g for g,_,_ in rules))
        # Fail closed on a malformed semantic archive. No fallback to the source story.
        check(len(rooms)==3 and len(gates)==2 and sorted(moves)==gates and
              sorted(x for _,x in actors)==rooms and set(y for _,_,y in rules)==set(rooms)
              and len(set((g,x) for g,x,_ in rules))==6, "invalid chart decoding")
        body = ("".join(RULE.format(*t) for t in rules) + "".join(START.format(*t) for t in actors)
                + "".join(EVENT.format(m) for m in moves))
        index = {(g,x):y for g,x,y in rules}
        return dict(body=body, names=[n for n,_ in actors], rooms=rooms,
                    starts=[rooms.index(x) for _,x in actors], order=[gates.index(g) for g in moves],
                    table=[[rooms.index(index[g,x]) for x in rooms] for g in gates])


def cold(raw):
    # KIVI on pre-rotation coordinates. Quantization round trip, not a 3-bit file claim.
    n,t,_ = raw.shape
    k,v = torch.from_numpy(raw).reshape(n,t,2,5,64).permute(2,0,3,1,4)
    packed = pack_kivi_groupwise(k,v,n_bits=3,group_size=16)
    result = torch.stack(unpack_kivi_groupwise(packed),dim=2).permute(0,3,2,1,4)
    return result.reshape(n,t,640).numpy(), packed.resident_tensor_bytes


def fit_bank(witness, git):
    # Each prompt view supplies one candidate successor for every symbol and gate.
    # No true successor, query, route or final label enters either fit.
    if not git:
        z = np.eye(3)
        rotations = []
        for move in range(2):
            moment = sum(z[trial[move]] for trial in witness)
            # Identity tie preference fixes unconstrained directions of singular moments.
            rotations.append(fit_procrustes_o(moment+1.e-6*np.eye(3),z))
        return z, np.stack(rotations), [1.,1.]
    traces = {f"view{i}":[(0,g,j,int(trial[g,j])) for g in range(2) for j in range(3)]
              for i,trial in enumerate(witness)}
    result = harvest_soft_gated_multimodel_bundle(
        traces,1,n_moves=2,expected_steps_by_sector=[6],sector_init_symbols={0:[0,1,2]},
        fiber_dim=8, cc_steps=80, seed=16101, prior_strength=2., power=.5)
    bundle = result["bundle"]
    f = bundle["sector_fibers"][0]
    z = f["Z_fiber"][[f["state_to_idx"][i] for i in range(3)]]
    return z, bundle["bank"]["R_sectors"][0], list(result["weights_by_sector"][0].values())


def compose(folder, tag, fit, schema):
    z, ops, weights = fit
    # The GIT bank uses row action. FoldCore accepts proper column actions.
    # Add one parity coordinate plus zero padding. Identity anchors name the shared fiber.
    dim = 10
    points = np.pad(z, ((0,0),(0,dim-z.shape[1])))
    archive = FoldCoreArchive(FoldCoreArchiveConfig(dim=dim))
    pages = []
    for op in schema["order"]:
        r = embed_o_to_so_ambient(ops[op].T,dim)
        d = archive.fold_episode_page(points,points @ r.T,gauge_fold_op=r,
                                      gauge_fold_offset=np.zeros(dim))
        pages.append(d.page_id)
    _, blob = archive.export_portable_vault(np.eye(dim))
    out = folder/(tag+".vault")
    with out.open("xb") as f:
        f.write(blob)
    reader = FoldCoreArchive(FoldCoreArchiveConfig(dim=dim))
    reader.import_portable_vault(out.read_bytes(), np.eye(dim))
    edges = [PathBoundary(tag,1,i,float(i),"shared",str(i)) for i in range(3)]
    spans = tuple(PathSpan(p,edges[i],edges[i+1],1,1.,
                  reader.get_page_descriptor(p).folded_state_sha256) for i,p in enumerate(pages))
    action = reader.certify_path(PathManifest(edges[0],edges[-1],tuple(pages),spans))
    reverse = reader.compose_page_packets(pages[::-1])
    current = points[schema["starts"]]
    scores = (current @ action.R.T) @ points.T
    check(np.allclose(scores,z[schema["starts"]] @ ops[schema["order"][0]]
                      @ ops[schema["order"][1]] @ z.T,atol=1e-10,rtol=0), "page action")
    return dict(pred=scores.argmax(1).tolist(), scores=scores.tolist(),
                reversed=((current @ reverse.R.T) @ points.T).argmax(1).tolist(),
                weights=weights, digest=sha(blob), bytes=len(blob))


def notes(schema, states):
    return "".join(ANSWER.format(w,schema["rooms"][i])
                   for w,i in zip(schema["names"],states,strict=True))


def prepare(folder, idx, schema, scores):
    witness = np.asarray(scores).argmax(-1)
    plain = compose(folder,f"polar-{idx:03d}",fit_bank(witness,False),schema)
    git = compose(folder,f"git-{idx:03d}",fit_bank(witness,True),schema)
    # Deliberately cheap alternative with the exact same donor witnesses.
    direct = np.asarray(scores).mean(0).argmax(-1)
    roll = lambda transitions: [int(transitions[schema["order"][1]][transitions[schema["order"][0]][x]])
                                for x in schema["starts"]]
    observed = compose(folder,f"obs-{idx:03d}",
                       fit_bank(np.asarray([schema["table"]]),True),schema)
    summaries = dict(observed_git=observed["pred"],path=plain["pred"],git=git["pred"],reverse=git["reversed"],
                     lookup=roll(direct),literal=roll(schema["table"]))
    return {k:notes(schema,v) for k,v in summaries.items()},dict(
        path=plain, git=git, observed=observed, witness=witness.tolist(), schema=schema, summaries=summaries)
