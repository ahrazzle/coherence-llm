# Replaying the bridge checks

The scored rows, archived pages and their digests live alongside this guide. You can check the comparisons offline without downloading a model. To rerun inference, keep the larger model's writing step and the smaller model's answering step in separate processes. Both should reproduce the records on the same platform.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Run from the audit repository root with the full local Git history. The summary programs use Python 3.11 and the standard library. They rebuild the source archive hash, split and labels, pre-question notes, restricted and unrestricted decisions, paired outcomes, world tests, Holm correction, and the separate addressing results. They check digests for the files present in the evidence directory. The primary summaries use every scored decision. Evidence does not contain network weights or the full pre-rotation arrays.

```bash
python3 -B bridge/score.py
python3 -B -O bridge/score.py
python3 -B bridge/score_address.py
python3 -B -O bridge/score_address.py
```

### Inference inputs

Use a fresh, isolated copy of this audit repository. Preserve the original run directories. The commands below assume the current directory is the isolated copy and that `LLM_REPO` and `MANIFOLD_REPO` point to local read-only sources. The code exports only the required modules. The run used CPU, Python 3.11.7, NumPy 2.4.6, PyTorch 2.15.0, Transformers 5.26.0 and tokenizers 0.23.3, with local SafeTensors. Reproducibility across other hardware, library versions or Git archive encodings is untested.

```bash
set -eu
mkdir -p .local/pinned .local/bridge/models .local/tmp
git -C "$LLM_REPO" archive c365f413f1e893261999912e7b8c5b48920c840e coherence_llm >.local/llm.tar
git -C "$MANIFOLD_REPO" archive 2eb1ee929c336c71ac6866d9e9bfd290ff956e86 zero_nn >.local/zero.tar
shasum -a 256 .local/llm.tar .local/zero.tar
tar -xf .local/llm.tar -C .local/pinned
tar -xf .local/zero.tar -C .local/pinned
export PYTHONPATH="$PWD/.local/pinned:$PWD/bridge:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export HF_HOME="$PWD/.local/hf" TMPDIR="$PWD/.local/tmp"
```

The two module archive SHA-256 values, in order, were `ec2d905869cc14b13cebfcb229e3fc5b572de7fe010cdd9ff175e31b16ff474f` and `62078c95e8c845eb0451eb93f24b626dab1eb98e56c7e2a55cf25366090ee052`.

Place the files in [MODELS.sha256](MODELS.sha256) under `.local/bridge/models`. The public Hugging Face repositories and immutable revisions used are below. Fetches are optional if already available. Inference runs offline.

```bash
for size in 135 360
do
    case "$size" in
        135) revision=12fd25f77366fa6b3b4b768ec3050bf629380bac ;;
        360) revision=a10cc1512eabd3dde888204e902eca88bddb4951 ;;
    esac
    dir=".local/bridge/models/$size"
    mkdir -p "$dir"
    for filename in config.json tokenizer.json tokenizer_config.json model.safetensors
    do
        if [ ! -f "$dir/$filename" ]; then
            curl --fail --location --retry 3 -o "$dir/$filename" \
                "https://huggingface.co/HuggingFaceTB/SmolLM2-${size}M-Instruct/resolve/$revision/$filename"
        fi
    done
done
(cd .local/bridge/models && shasum -a 256 -c ../../../bridge/MODELS.sha256)
```

### Separate, clean runs

The following sequence changes revisions **inside the new isolated audit copy only**. Run once in a new copy so existing data are never overwritten. The detector requires a clean tracked and untracked tree outside the ignored local directory. The prefix files are retained to replay the subsequent readout experiment. The scorer does not require the weights once inference finishes.

```bash
release=$(git rev-parse HEAD)
git switch --detach ea4fc769bae2fcc7c635e23e443f9240670b8d06
python3 -B bridge/donor.py main01 test
python3 -B bridge/reader.py main01
python3 -B -O bridge/donor.py replay01 test
python3 -B -O bridge/reader.py replay01
git switch --detach b3dcf7e41de9d2f3000f89b6436453eab97ad995
python3 -B bridge/address.py main01 .local/bridge/address01.json
python3 -B -O bridge/address.py replay01 .local/bridge/address02.json
git switch --detach "$release"
for run in main01 replay01
do
    (cd ".local/bridge/$run" && shasum -a 256 -c ../../../bridge/evidence/{answers,donor,lock,unasked}.json.sha256)
done
python3 -B bridge/score.py --replay .local/bridge/main01
python3 -B bridge/score.py --replay .local/bridge/replay01
python3 -B bridge/score_address.py --compare .local/bridge/address01.json
python3 -B bridge/score_address.py --compare .local/bridge/address02.json
```

The complete replay inventory covers all primary arrays, including the 36 raw vaults, two calibration banks, fitted chart, linear maps and 108 FoldCore page files. Each `.vault` file contains two serialized pages. Filenames use consecutive history indices with even and odd indices representing opposite orders. The `polar`, `git` and `obs` files correspond to the ordinary fit, gated donor fit and observed rule fit. Model assets, full banks, intermediate logs, pilot data and both invocation outputs remain local. Only the manifest records the large binary files in version control.
