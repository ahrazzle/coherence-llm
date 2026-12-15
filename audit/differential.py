"""Compare the runtime host header with the actual Python monoid cache."""
from io import BytesIO
import hashlib
import json
import subprocess

import numpy as np
import torch
from coherence_llm.memory.monoid_fold import MonoidFoldLayer, MonoidFoldConfig


def check(p):
    if not p:
        raise ValueError("host differential mismatch")


def case(n, rung, retain):
    x = np.random.default_rng(917113+n).standard_normal((n,2,2,8),dtype=np.float32)
    payload = subprocess.check_output([".local/differential",str(int(rung=="c3l")),str(int(retain))],
                                      input=x.tobytes())
    fp=BytesIO(payload)
    def read(m, dtype="<f8"):
        return np.frombuffer(fp.read(np.dtype(dtype).itemsize*m),dtype=dtype)
    cfg=MonoidFoldConfig(exact_window=256,sink_tokens=0,rung=rung,retain_evicted=retain)
    l=MonoidFoldLayer(layer_idx=0,head_dim=8,config=cfg)
    t=torch.from_numpy(x).permute(1,2,0,3)
    for start in range(0,n,37):
        l.append_tokens(t[0:1,:,start:start+37],t[1:2,:,start:start+37])
    m=max(n-256,0)
    check(l.total_tokens==l.conserved_mass==n and l.n_live_bins==m.bit_count())
    check(list(read(6))==[n,m,l.n_window,l.n_live_bins,l.n_retained,68*m*int(retain)])
    for b in l.bins:
        check(list(read(5))==[b.level,b.mass,b.sum_pos,b.pos_lo,b.pos_hi])
        for a in (b.sum_k,b.sum_v,b.sum_k2):
            if a is not None:
                check(read(16,"<f4").tobytes()==a.numpy().tobytes())
    for i in range(l.n_window):
        check(read(1)[0]==l.pos_win[i].item())
        for a in (l.k_win_pre,l.v_win):
            check(read(16,"<f4").tobytes()==a[:,:,i].numpy().tobytes())
    err=0.0
    if retain and m:
        k,v,p=l.retained_rows()
        check(np.array_equal(p.numpy().reshape(-1),read(m,"<f4")))
        for a in (k,v):
            aa=a[0].transpose(0,1).numpy().reshape(-1)
            err=max(err,float(np.max(np.abs(aa-read(16*m)))))
    check(not fp.read())
    return dict(tokens=n,rung=rung,retain=retain,host_state_sha256=hashlib.sha256(payload).hexdigest(),
                common_fields_bit_exact=True,retained_max_abs=err,bins=l.n_live_bins)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[case(n,r,keep) for n in (1,255,256,257,259,320,511,512,513,1025,4097)
          for r in ("floor","c3l") for keep in (False,True)]
    print(json.dumps(dict(seed_base=917113,rows=rows),sort_keys=True))
