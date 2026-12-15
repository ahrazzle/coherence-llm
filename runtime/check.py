"""Verify that the runtime compared both paths, including key direction."""
import re
from pathlib import Path
import sys

report = Path(sys.argv[1]).read_text()
log = Path(sys.argv[2]).read_text()
for fmt in ("F32","Q4_0"):
    for scale,base in (("1","0"),("0.5","0"),("0.5","25000")):
        tag=f"PASS weights={fmt} scale={scale} base={base} "
        if report.count(tag)!=1:
            raise RuntimeError(tag)
for kind in "KV":
    hits = [s for s in log.splitlines() if f"pipeline check ({kind} =" in s]
    if len(hits)!=18:
        raise RuntimeError(f"missing {kind} comparisons")
    for line in hits:
        match=re.search(r"graph\| = ([^,]+),.*cos = (\S+)",line)
        if not match or not (float(match[1])<=1e-5 and float(match[2])>=0.99999):
            raise RuntimeError(line)
print("PASS six cases and 36 host/graph checks")
