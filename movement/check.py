"""Verify source locks, receipt digests, vocabulary splits, and all paired summaries."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys

from inference import asset, check

base = Path("movement")
evidence = base / "evidence"
for name, script in [("paired","tally"), ("read","retrieve"), ("placement","placement"),
                     ("stock","native_check"), ("wording","wording")]:
    path = evidence / (name + ".json")
    receipt = json.loads(path.read_bytes())
    source = receipt["source"]
    bundle = subprocess.check_output(["git","archive",source,"movement","inference.py"])
    lock = (evidence / (name+".source.sha256")).read_text().split()[0]
    check(sha256(bundle).hexdigest() == lock, "source mismatch: "+name)
    sys.argv = [script, str(path)]
    try:
        runpy.run_path(str(base/(script+".py")),run_name="__main__")
    except SystemExit as err:
        if err.code != 0:
            raise

# Require exactly the pinned offline model and vocabulary.
asset("tokenizer.bin")
asset("stories15M.bin")
print("Verified all source bundles, summaries and local assets.")
