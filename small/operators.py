"""A transferred action acts on state evidence, without access to a person's location."""
import math
import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from zero_nn.living_mind_organ_transplant import (
    embed_o_to_so_ambient, harvest_soft_gated_multimodel_bundle)
from cases import PERMS, require


def assignment(matrix):
    # One-to-one prior for each GATE. People themselves can share rooms.
    return max(PERMS, key=lambda p:math.fsum(matrix[j][k] for j,k in enumerate(p)))


def fit(scores):
    guesses = [[assignment(m) for m in view] for view in scores]
    traces={str(v):[(0,g,j,int(k)) for g,p in enumerate(view) for j,k in enumerate(p)]
            for v,view in enumerate(guesses)}
    result=harvest_soft_gated_multimodel_bundle(
        traces,1,n_moves=3,expected_steps_by_sector=[12],sector_init_symbols={0:list(range(4))},
        fiber_dim=8,cc_steps=80,seed=41173,prior_strength=2.,power=.5)
    fiber=result["bundle"]["sector_fibers"][0]
    z=fiber["Z_fiber"][[fiber["state_to_idx"][j] for j in range(4)]]
    rotations=result["bundle"]["bank"]["R_sectors"][0]
    # GIT uses right multiplication. FoldCore stores the transpose in a proper ambient chart.
    points=np.pad(z,((0,0),(0,2)))
    a=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
    pids=[]
    for r in rotations:
        op=embed_o_to_so_ambient(r.T,10)
        pids.append(a.fold_episode_page(points,points@op.T,gauge_fold_op=op,
                                       gauge_fold_offset=np.zeros(10)).page_id)
    _,blob=a.export_portable_vault(np.eye(10))
    reference=[assignment(m) for m in np.mean(scores,axis=0)]
    return dict(vault=blob.hex(), pids=pids, weights=list(result["weights_by_sector"][0].values()),
                witnesses=guesses,table=reference)


def transport(bank, route):
    """Induce a linear action on the four continuous evidence coordinates."""
    a=FoldCoreArchive(FoldCoreArchiveConfig(dim=10))
    a.import_portable_vault(bytes.fromhex(bank["vault"]),np.eye(10))
    pages=[bank["pids"][g] for g in route]
    z,_=a.unfold_pages_exact([pages[0]])
    a.refold_pages([pages[0]])
    packet=a.compose_page_packets(pages)
    moved=z@packet.R.T
    serial=z.copy()
    for p in pages:
        serial=serial@a.get_page_descriptor(p).gauge_fold_op.T
    require(np.max(np.abs(serial-moved))<1.e-10 and not np.any(packet.z),"composition")
    return moved@z.T


def discrete(table, route):
    out=np.eye(4)
    for g in route:
        out=out[:,np.argsort(table[g])]
    return out
