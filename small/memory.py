"""Query actual archive pages using only the name, then recover a single starting fact."""
import numpy as np
from coherence_llm.foldcore_archive import FoldCoreArchive, FoldCoreArchiveConfig
from cases import require
from common import tok, torch, name_tokens

DIM=24


def address_features(model):
    # Fixed basis reduction of the first-layer content keys, independent of the test stories.
    layer=model.model.layers[0]
    width=layer.self_attn.k_proj.out_features
    proj=torch.from_numpy(np.random.default_rng(41221).standard_normal((width,DIM)).astype("f"))
    def address(names):
        x=model.model.embed_tokens(torch.tensor(name_tokens(tok,names)))
        return (layer.self_attn.k_proj(layer.input_layernorm(x))@proj).double().numpy()
    return address


def retrieve(address, game, seed):
    archive=FoldCoreArchive(FoldCoreArchiveConfig(dim=DIM,seed=seed))
    records=game["facts"]
    keys=address([line.split()[1] for line in records])
    for cue,line in zip(keys,records,strict=True):
        values=tok.encode(line).ids
        require(len(values)+1<=DIM,"page width")
        record=np.zeros((1,DIM))
        record[0,:len(values)+1]=[len(values)]+values
        archive.fold_episode_page(cue[None,:],record)
    _,blob=archive.export_portable_vault(np.eye(DIM))
    recalled=[]
    for cue in address(game["names"]):
        page=archive.radar_select_pages(cue,top_k=1)
        if not page:
            recalled.append("")
            continue
        pids=[page[0].page_id]
        _,v=archive.unfold_pages_exact(pids)
        archive.refold_pages(pids)
        text=tok.decode(v[0,1:1+int(v[0,0])].astype(int).tolist())
        require(text in records, "unfold mismatch")
        recalled.append(text)
    require(not archive._active_unfolded_ids and archive.export_portable_vault(np.eye(DIM))[1]==blob,
            "page state changed")
    return dict(recalled=recalled,archive_bytes=len(blob))
