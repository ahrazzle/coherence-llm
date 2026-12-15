"""Independent, standard-library check for the evidence commit."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean


def require(p, name):
    if not p:
        raise ValueError(name)


def receipt(name):
    raw = Path("results", name+".json").read_bytes()
    timing = json.loads(Path("results", name+".stats").read_bytes())
    require(sha256(raw).hexdigest() == timing["raw_sha256"], "timing hash")
    return json.loads(raw)


def verify():
    for line in Path("SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(sha256(Path(name).read_bytes()).hexdigest() == expected, name)
    dev, pilot, main = map(receipt, ("development", "pilot", "main"))
    require(dev["bundle"]["dirty"], "development label")
    histories = set()
    for split, data, n in (("pilot", pilot, 2), ("main", main, 24)):
        bundle = data["bundle"]
        require(bundle["split"] == split and len(data["rows"]) == n, "split size")
        require(not bundle["dirty"] and bundle["head"] == "c777ed55950dd50a5954dd6c8e718c2bdbce5052", "lock")
        for f, h in bundle["files"].items():
            require(sha256(Path(f).read_bytes()).hexdigest() == h, "source hash")
        for r in data["rows"]:
            histories.update(r["hashes"].values())
    require(len(histories)==78, "split overlap")
    digest = json.loads(Path("results/replay.stats").read_bytes())["raw_sha256"]
    require(sha256(Path("results/main.json").read_bytes()).hexdigest() == digest, "optimized replay")
    means = {}
    ref = main["summary"]
    for a in ("unfurled", "fold", "rope", "combined"):
        scores = [r["arms"][a] for r in main["rows"]]
        require(all(len(s["natural"]["loss"]) == 256 for s in scores), "prediction count")
        means[a] = [math.fsum(s["natural"]["loss"])/256 for s in scores]
        row = ref["arms"][a]
        require(fmean(means[a]) == row["nll"], "primary NLL")
        require(sum(sum(s["natural"]["correct"]) for s in scores)/6144 == row["accuracy"], "hits")
        require(all(s["cache"]["tensor_bytes"] == row["final_tensor_bytes"] for s in scores), "cache")
    p = {}
    for a in ("unfurled", "fold", "rope"):
        gains = [x-y for x,y in zip(means[a],means["combined"])]
        wins = sum(x > 0 for x in gains)
        losses = sum(x < 0 for x in gains)
        pair = ref["control_minus_combined"][a]
        require((wins,losses,fmean(gains)) == (pair["wins"],pair["losses"],pair["mean"]), "contrast")
        n = wins + losses
        p[a] = 1 - sum(math.comb(n,j) for j in range(wins))/2**n
        require(p[a] == pair["p"], "sign tail")
    adjusted = 0
    for a, factor in zip(sorted(p,key=p.get), (3,2,1)):
        adjusted = min(1, max(adjusted, factor*p[a]))
        require(adjusted == ref["control_minus_combined"][a]["holm"], "Holm")
    require(not ref["passes"] and fmean(means["rope"]) < fmean(means["combined"]), "verdict")
    rows = json.loads(Path("audit/parity.json").read_bytes())["rows"]
    require(len(rows) == 44 and all(r["common_fields_bit_exact"] for r in rows), "parity")
    print("Verified hashes, splits, primary scores, paired tests, replay and host differential.")


if __name__ == "__main__":
    verify()
