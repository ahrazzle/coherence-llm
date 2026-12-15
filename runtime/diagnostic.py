"""Post hoc controls. No changes to the fitted Q4 correction."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

pilot, out = map(Path, sys.argv[1:])
out.mkdir()
temps = [1.0,0.8,1.2,1.4,1.6,1.8,2.0,2.5,3.0]
def ptb(split,start):
    lines = Path(f"../ptb.{split}.txt").read_text().splitlines()
    return [" ".join(s.strip() for s in lines[i*16:i*16+16]) for i in range(start,start+16)]

sets = {"valid":ptb("valid",33), "test":ptb("test",1),
        "stories":Path(__file__).with_name("stories.txt").read_text().splitlines()}
report = {"tier":"PRELIMINARY / EXPLORATORY","grid":temps,"sets":{}}
seen = set(json.loads((pilot/"summary.json").read_text())["histories"][:32])
best = {}
for split,text in sets.items():
    results = {}
    source = None
    for arm in ["q4","rank16","f32"]:
        args = ["stories-f32.gguf" if arm=="f32" else "stories-q4.gguf"]
        args.extend(["map",pilot/"rank16.map"] if arm=="rank16" else ["native","-"])
        p = out / f"{split}-{arm}.rows"
        with p.open("xb") as rows, p.with_suffix(".log").open("xb") as log:
            subprocess.run(["./repair-probe",*args,"--grid"],input=("\n".join(text)+"\n").encode(),
                           stdout=rows,stderr=log,check=True)
        a = np.loadtxt(p)
        if a.shape!=(len(text)*64,4+len(temps)) or not np.isfinite(a).all():
            raise ValueError("grid")
        if source is None:
            source = a
            for row in a[:,2].reshape(-1,64):
                h = hashlib.sha256(row.astype("<i4").tobytes()).hexdigest()
                if h in seen:
                    raise ValueError("duplicate")
                seen.add(h)
        elif not np.array_equal(source[:,:3],a[:,:3]):
            raise ValueError("inputs changed")
        if split=="test" and not np.array_equal(a[:,:5],np.loadtxt(pilot/f"{arm}.rows")):
            raise ValueError("replay")
        means=a[:,4:].mean(0)
        if split=="valid":
            best[arm]=int(np.argmin(means))
        k=best[arm]
        results[arm]={"temperature":temps[k],"nll":float(means[0]),"calibrated":float(means[k]),
                      "correct":int((a[:,2]==a[:,3]).sum()),"targets":len(a),
                      "sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
        print(split,arm,temps[k],means[0],means[k],results[arm]["correct"],flush=True)
    report["sets"][split]=results
(out/"summary.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
