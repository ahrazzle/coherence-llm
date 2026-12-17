"""All question tokens compete for two label positions on each current folded record."""
import torch
from torch.nn.functional import normalize
from scenes import BLOCK, SINK, require


def cold_rows(layer, positions):
    """Recover the requested pre-RoPE rows from the actual packed cache."""
    offsets=torch.as_tensor(positions)-SINK
    require(((0<=offsets)&(offsets<layer.archived_tokens)).all().item(),"requested row not cold")
    batch,heads=layer.v_window.shape[:2]
    indices=(offsets//BLOCK)[None,None,:,None].expand(batch,heads,-1,-1)
    k,v=layer.unfold_blocks(indices,device=torch.device("cpu"),dtype=torch.float32,content_frame=True)
    def gather(x):
        y=x.permute(2,3,0,1,4)[torch.arange(len(offsets)),offsets%BLOCK]
        return y.transpose(0,1).flatten(2)
    return gather(k),gather(v)


def index_keys(cache,slots):
    # Each event is "Traveler {name} the {occupation} is now inside."
    # Only offsets survive in this index. No string, answer or query-specific row.
    positions=[slot-d for slot in slots for d in (5,3)]
    def tags(x):
        require(torch.equal(x[0:1].expand_as(x),x),"first layer changed under later edits")
        return x[0].reshape(len(slots),2,-1)
    return tuple(tags(t) for t in cold_rows(cache.layers[0],positions))


def affinities(q,tags):
    return torch.einsum("qtd,iad->qtia",normalize(q.double(),dim=-1),
                        normalize(tags.double(),dim=-1))


def rank(scores):
    # Center separately across the people for each feature and each question token.
    centered=scores-scores.mean(2,keepdim=True)
    return centered.amax(dim=(1,3))


def route(model, question_ids, keys):
    """No target index, person name, phrase offsets, or color state are passed in."""
    x=model.model.embed_tokens(question_ids)
    first=model.model.layers[0]
    h=first.input_layernorm(x)
    k=affinities(first.self_attn.k_proj(h),keys[0])
    v=affinities(first.self_attn.v_proj(h),keys[1])
    scores={"key":rank(k),"value":rank(v),"joint":rank((k+v)/2)}
    require(all(torch.isfinite(y).all().item() for y in scores.values()),"nonfinite cues")
    return scores


def baselines(model, question_ids, tag_ids):
    # These controls have access to the literal directory entries.
    emb=model.model.embed_tokens
    literal=(question_ids[:,:,None,None]==tag_ids[None,None]).any(dim=1).any(dim=-1)
    hits=literal.long().argmax(-1)
    recent=torch.full_like(hits,len(tag_ids)-1)
    return torch.where(literal.any(-1),hits,recent),rank(affinities(emb(question_ids),emb(tag_ids)))


def inverse_projection(model):
    """Regularized minimum-norm preimage of layer-zero content K,V, up to RMS scale."""
    layer=model.model.layers[0]
    w=torch.cat((layer.self_attn.k_proj.weight,layer.self_attn.v_proj.weight)).double()
    w=w*layer.input_layernorm.weight.double()
    gram=w@w.T
    lam=0.01*gram.diagonal().mean()
    return torch.linalg.solve(gram+lam*torch.eye(len(gram),dtype=w.dtype),w)


def focus(question_ids, boilerplate):
    """Remove only fixed prompt tokens. Decide which tag to compare from the wording."""
    prefix,descriptor,suffix=boilerplate
    require((question_ids[:,:len(prefix)]==prefix).all().item() and
            (question_ids[:,-len(suffix):]==suffix).all().item(),"unexpected question format")
    middle=question_ids[:,len(prefix):-len(suffix)]
    if middle.shape[1]==1:
        return middle,0
    require((middle[:,:len(descriptor)]==descriptor).all().item(),"unexpected description")
    return middle[:,len(descriptor):],1


def lifted(model,question_ids,keys,projection,boilerplate):
    tokens,field=focus(question_ids,boilerplate)
    cues=model.model.embed_tokens(tokens)
    tags=torch.cat(keys,dim=-1).double()@projection
    scores=affinities(cues,tags[:,field:field+1]).mean(1).squeeze(-1)
    layer=model.model.layers[0]
    h=layer.input_layernorm(cues)
    raw=sum(affinities(proj(h),t[:,field:field+1]) for proj,t in zip(
        (layer.self_attn.k_proj,layer.self_attn.v_proj),keys))/2
    require(torch.isfinite(scores).all().item(),"bad projection")
    return scores,raw.mean(1).squeeze(-1)


def vocabulary(model):
    """Form a label-free inverse codebook from all input embeddings, without a task shortlist."""
    layer=model.model.layers[0]
    h=layer.input_layernorm(model.model.embed_tokens.weight)
    return torch.cat([normalize(proj(h),dim=-1)
                      for proj in (layer.self_attn.k_proj,layer.self_attn.v_proj)],dim=-1)


def recover(keys,codebook):
    joined=torch.cat([normalize(x,dim=-1) for x in keys],dim=-1)
    cosine=(joined@codebook.T)/2
    require(torch.isfinite(cosine).all().item(),"codebook")
    return cosine.max(-1)


def match(model,question_ids,boilerplate,decoded):
    tokens,field=focus(question_ids,boilerplate)
    embed=model.model.embed_tokens
    return affinities(embed(tokens),embed(decoded[:,field:field+1])).mean(1).squeeze(-1)
