"""Small, CPU-only instrumentation of the pinned M7+M8 attention implementation."""
import copy
from contextlib import contextmanager

from common import ids, torch
from coherence_llm.memory import FoldKVCache, FoldKVConfig, attach_fold_memory
from scenes import K, SINK, WINDOW, BLOCK, LAYER, READ_LAYER, require


def allocate(model,mode):
    cfg=FoldKVConfig(block_size=BLOCK,sink_tokens=SINK,window_size=4096 if mode=="dense" else WINDOW,
                     k_unfold=K,cold_bits=3,kivi_group_size=16,radar_mode="ir_centroid_clean",
                     rebase_positions=(mode=="rebase"),index_mode="flat")
    return FoldKVCache(num_layers=len(model.model.layers),head_dim=model.config.head_dim,
                       config=cfg,inv_freq=model.model.rotary_emb.inv_freq)


def branch(cache,indices=None):
    """Fork a cache before a query. Old tensors are immutable, appends replace the hot tensors."""
    # DynamicCache is a plain Python container in the pinned Transformers version.
    child=copy.copy(cache)
    child.layers=[]
    idx=None if indices is None else torch.tensor(indices,dtype=torch.long)
    def choose(t):
        if idx is None:
            return t
        if t.shape[0]==1:
            return t.expand(len(idx),*t.shape[1:])
        return t.index_select(0,idx)

    def block(b):
        if idx is None:
            return b
        moved=copy.copy(b)
        for k,t in vars(b).items():
            if torch.is_tensor(t):
                setattr(moved,k,choose(t))
        return moved

    for old in cache.layers:
        new=copy.copy(old)
        for key in ("k_sink","v_sink","k_sink_pre","k_window","v_window","k_window_pre"):
            t=getattr(old,key)
            if t is not None:
                setattr(new,key,choose(t))
        for key in ("cold_blocks","cold_blocks_pre"):
            setattr(new,key,[block(b) for b in getattr(old,key)])
        for key in ("radar_centroids_pre","radar_centroids_lab","radar_box_min","radar_box_max"):
            setattr(new,key,[choose(t) for t in getattr(old,key)])
        new.block_mean_pos=list(old.block_mean_pos)
        child.layers.append(new)
    return child


def size(cache):
    """Count backing storage once, including tensor views, radar and both key frames."""
    stores={}
    def count(t):
        if torch.is_tensor(t):
            buf=t.untyped_storage()
            stores[buf.data_ptr()]=buf.nbytes()
    for t in vars(cache).values():
        count(t)
    for layer in cache.layers:
        for value in vars(layer).values():
            if isinstance(value,list):
                for obj in value:
                    if torch.is_tensor(obj):
                        count(obj)
                    elif hasattr(obj,"__dict__"):
                        for tensor in vars(obj).values():
                            count(tensor)
            else:
                count(value)
    return sum(stores.values())


def run(model,cache,texts,insert=None):
    """An edit can occur only at the declared state token of a move, before the layer writes KV."""
    x=ids(texts)
    total=cache.layers[0].total_tokens
    calls=[]
    def replace(module,inputs):
        h=inputs[0].clone()
        require(h.shape[0]==len(insert) and h.shape[1] in (9,15),"marker layout")
        calls.append(1)
        h[:,-3]=torch.where(torch.isfinite(insert),insert,h[:,-3])
        return (h,)+inputs[1:]
    hook=None
    try:
        if insert is not None:
            hook=model.model.layers[LAYER].register_forward_pre_hook(replace)
        with attach_fold_memory(model,cache=cache):
            result=model.model(x,cache=cache,use_cache=True,
                               position_ids=torch.arange(total,total+x.shape[1])[None,:])
    finally:
        if hook is not None:
            hook.remove()
    require(len(calls)==int(insert is not None),"hook execution")
    for layer in cache.layers:
        require(layer.total_tokens==total+x.shape[1]==layer.get_hot_length()+layer.archived_tokens,
                "mass conservation")
    return result.last_hidden_state[:,-1]


def read_slot(cache,pos):
    """Read a known event position, never its text or token ID, from native V."""
    layer=cache.layers[READ_LAYER]
    rel=pos-SINK
    require(rel>=0 and pos<layer.total_tokens,"slot index")
    if rel<layer.archived_tokens:
        shape=layer.v_window.shape[:2]
        ids_=torch.full((*shape,1,1),rel//BLOCK,dtype=torch.long)
        _,values=layer.unfold_blocks(ids_,device=torch.device("cpu"),dtype=torch.float32,
                                     content_frame=cache.fold_config.rebase_positions)
        return values[:,:,0,rel%BLOCK,:].flatten(1),"cold"
    return layer.v_window[:,:,rel-layer.archived_tokens,:].flatten(1),"hot"


@contextmanager
def observe(cache,slot,n,variant="radar"):
    """Measure true model attention restores separately from the addressed operation input."""
    marker=(slot-SINK)//BLOCK
    stats={"slots":0,"calls":0,"hits":torch.zeros(n,dtype=torch.long),
           "at_last":torch.zeros(n,dtype=torch.long),"per_sample":0}
    def record(original):
        def wrapped(indices,**kw):
            require(kw["content_frame"]==cache.fold_config.rebase_positions,"wrong frame")
            if variant=="pinned":
                # Keep k fixed. Fill one slot with the most recent marker on misses only.
                indices=indices.clone()
                miss=~(indices==marker).any(-1)
                indices[...,0][miss]=marker
                indices=indices.sort(-1).values
            found=(indices==marker).any(-1)
            stats["calls"]+=1
            stats["slots"]+=indices.numel()
            stats["hits"]+=found.sum((1,2))
            stats["at_last"]+=found[:,:,-1].sum(1)
            stats["per_sample"]+=found[0].numel()
            k,v=original(indices,**kw)
            if variant=="muted":
                # Remove only the value of the edited slot. Keys and the first selection are identical.
                mask=(indices==marker).unsqueeze(-1)&(torch.arange(BLOCK)==(slot-SINK)%BLOCK)
                v=v.masked_fill(mask.flatten(-2).unsqueeze(-1),0.)
            return k,v
        return wrapped
    for layer in cache.layers:
        require(layer.archived_tokens>slot-SINK and layer.num_archived_blocks>K,"marker still hot")
        layer.unfold_blocks=record(layer.unfold_blocks)
    try:
        yield stats
    finally:
        for layer in cache.layers:
            del layer.unfold_blocks
