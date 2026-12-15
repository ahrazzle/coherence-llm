"""Exploratory paired geometric repair of a frozen quantized GGUF, in llama.cpp."""
from pathlib import Path
from hashlib import sha256
from sys import argv
import json
import struct
import subprocess
import numpy as np

D, N = 288, 64
OUT = Path(argv[1])
OUT.mkdir()
PINS = {
    "../ptb.valid.txt": "c9fe6985fe0d4ccb578183407d7668fc6066c20700cb4cf87d8ff1cc34df1bf2",
    "../ptb.test.txt": "dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0",
}
def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def blocks(split, count):
    p = f"../ptb.{split}.txt"
    require(sha(p) == PINS[p], "PTB pin")
    lines = Path(p).read_text().splitlines()
    # 16 lines per new history. Skip the first group used to test the hook.
    return [" ".join(x.strip() for x in lines[16*i:16*i+16]) for i in range(1,count+1)]


def run(name, weights, text, mode, source="-"):
    file = OUT / (name+".rows")
    with file.open("xb") as dst, (OUT/(name+".log")).open("xb") as log:
        subprocess.run(["./repair-probe", f"stories-{weights}.gguf", mode, source],
                       input=("\n".join(text)+"\n").encode(), stdout=dst, stderr=log, check=True)
    rows = np.loadtxt(file)
    require(rows.shape==(len(text)*N,5) and np.isfinite(rows).all(), name)
    require(np.array_equal(N*rows[:,0]+rows[:,1], np.arange(len(rows))), "row order")
    return rows


def record(name, weights, text):
    data = OUT/(name+".f32")
    rows = run(name,weights,text,"record",data)
    values = np.fromfile(data,"<f4").reshape(len(rows),D).astype(np.float64)
    require(np.isfinite(values).all(),"nonfinite activations")
    return rows,values


def encode(name, b, l=None, r=None):
    rank = 0 if l is None else l.shape[1]
    with (OUT/(name+".map")).open("xb") as f:
        f.write(struct.pack("<i",rank))
        for a in (b,l,r):
            if a is not None:
                require(np.isfinite(a).all(), "bad coefficients")
                a.astype("<f4").tofile(f)


def learn(x,y):
    # Row convention. Minimize ||X Q - Y|| over O(d) after centering.
    mx,my=x.mean(0),y.mean(0)
    a,b=x-mx,y-my
    gain = np.linalg.norm(b)/np.linalg.norm(a)
    encode("identity",np.zeros(D))
    encode("shift",my-mx)
    encode("scale",my-gain*mx,(gain-1)*np.eye(D),np.eye(D))
    for name, target in (("rotation",b),("shuffled",np.random.default_rng(12791).permutation(b))):
        u,_,vt=np.linalg.svd(a.T@target)
        rotation=gain*(u@vt)
        delta=rotation-np.eye(D)
        require(np.linalg.norm(rotation.T@rotation-gain**2*np.eye(D))<1e-8,"O(d)")
        encode(name,my-mx@rotation,delta,np.eye(D))
        if name=="rotation":
            # Project the delta onto the leading directions of its action.
            _,_,v=np.linalg.svd(a@delta,full_matrices=False)
            r=v[:16]
            l=delta@r.T
            encode("rank16",my-mx-(mx@l)@r,l,r)
    return float(gain)


def history_ids(rows):
    return [sha256(x.astype("<i4").tobytes()).hexdigest()
            for x in rows[:,2].reshape(-1,N)]


train=blocks("valid",32)
test=blocks("test",16)
fit_q,x=record("fit-q4","q4",train)
fit_f,y=record("fit-f32","f32",train)
require(np.array_equal(fit_q[:,:3],fit_f[:,:3]),"calibration mismatch")
gain=learn(x,y)
# All maps have been serialized before test activation collection.
q4,test_x=record("q4","q4",test)
teacher,test_y=record("f32","f32",test)
ids=history_ids(fit_q)+history_ids(q4)
require(len(set(ids))==len(ids),"duplicate histories")
results={"q4":q4,"f32":teacher,"q5":run("q5","q5",test,"native"),
         "native":run("native","q4",test,"native")}
maps=("identity","shift","scale","rotation","rank16","shuffled")
for name in maps:
    results[name]=run(name,"q4",test,"map",OUT/(name+".map"))
results["swap"]=run("swap","q4",test,"swap",OUT/"f32.f32")
require(np.array_equal(results["native"],q4) and np.array_equal(results["identity"],q4),
        "identity or hook mismatch")
require(not np.array_equal(results["swap"],q4),"swap ineffective")
summary={}
ok0=q4[:,2]==q4[:,3]
for name,rows in results.items():
    require(np.array_equal(rows[:,:3],q4[:,:3]),"unmatched input")
    ok=rows[:,2]==rows[:,3]
    delta=(rows[:,4]-q4[:,4]).reshape(-1,N).mean(1)
    metrics=dict(nll=float(rows[:,4].mean()),delta=float(delta.mean()),
                 correct=int(ok.sum()),fixed=int((~ok0&ok).sum()),lost=int((ok0&~ok).sum()),
                 wins=int((delta<0).sum()),rows_sha256=sha(OUT/(name+".rows")))
    if name in maps:
        p=OUT/(name+".map")
        buf=p.read_bytes()
        rank=struct.unpack("<i",buf[:4])[0]
        w=np.frombuffer(buf[4:],dtype="<f4")
        z=test_x+w[:D]+(test_x@w[D:D*(rank+1)].reshape(D,rank))@w[D*(rank+1):].reshape(rank,D)
        metrics.update(map_bytes=len(buf),map_sha256=sha(p),
                       relative_hidden_error=float(np.linalg.norm(z-test_y)/np.linalg.norm(test_x-test_y)))
    summary[name]=metrics
out={"tier":"PRELIMINARY / EXPLORATORY","gain":gain,"maps_fit_tokens":len(x),"test_tokens":len(q4),
     "histories":ids,"arms":summary,"models":{p.name:[p.stat().st_size,sha(p)]
         for p in map(Path,["stories-f32.gguf","stories-q4.gguf","stories-q5.gguf"])}}
(OUT/"summary.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n")
for k,v in summary.items():
    print(k,round(v["delta"],6),v["correct"],v["fixed"],v["lost"],v["wins"],v.get("relative_hidden_error"))
