# Reproduction

This standalone local audit has no remotes. Use an empty working directory
containing an export of the **lock** revision
`c777ed55950dd50a5954dd6c8e718c2bdbce5052` in a clean local Git checkout
at that revision. The gate binds that exact HEAD. The final evidence commit
adds results, documentation and C++ instrumentation. Those are not inputs
to the experiment. Keep all generated files under ignored `.local/`.
The commands assume Bash and read-only environment variables CPP and LLM
pointing at the two local source repositories, and PTB pointing at the
prepared word-level Penn Treebank directory. No changes are made to those
repositories. Use a separate fresh directory for each replay.

## Inputs

In a Python 3.11.7 environment use NumPy 2.4.6, Torch 2.15.0,
Transformers 5.26.0 and pytest. The recorded system was Darwin arm64.
Set the thread limits for every process.

```bash
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
mkdir -p .local/{llm,cpp,tmp}
export TMPDIR="$PWD/.local/tmp" HF_HOME="$PWD/.local/hf" PYTHONPATH="$PWD/.local/llm"
git -C "$LLM" archive c365f413f1e893261999912e7b8c5b48920c840e coherence_llm tests | tar -x -C .local/llm
git -C "$CPP" archive df149494900e079290f35e21cbe4f35c902a9ebb | tar -x -C .local/cpp
cp "$PTB/ptb.test.txt" "$PTB/ptb.valid.txt" .local/
```

Use the public [Stories15M binary](https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin)
and [llama2.c tokenizer](https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin).
Place these as `.local/stories15M.bin` and `.local/tokenizer.bin`.
[inference.py](inference.py) checks SHA-256s for the assets, including
the exact two preprocessed PTB files. [modules.json](modules.json)
binds the full pinned Python source package. All inference runs locally,
without downloaded Python model code.

## Paired experiment

```bash
python -B controls.py > .local/controls.json
python -B -O controls.py > .local/controls-opt.json
cmp .local/controls.json .local/controls-opt.json
python -B experiment.py --split pilot --workers 1 > .local/pilot.json 2> .local/pilot.stats
python -B experiment.py --split main --workers 1 > .local/main.json 2> .local/main.stats
python -B -O experiment.py --split main --workers 1 > .local/replay.json 2> .local/replay.stats
cmp .local/main.json .local/replay.json
python -B experiment.py --verify .local/pilot.json .local/main.json
```

From the evidence revision, verify the stored results without model
weights or corpus using the pinned library on PYTHONPATH. The science
JSON excludes clocks and RSS. The paired timing records each contain a
digest of the corresponding raw JSON. On Darwin ru_maxrss is in bytes.

```bash
shasum -a 256 -c SHA256SUMS
python -B experiment.py --verify results/pilot.json results/main.json
```

## Runtime checks

Use the evidence revision for the following separate audit checks.
The initial OpenSSL-enabled build encountered the error recorded in
[audit/build.log](audit/build.log). The successful configuration below
turns off HTTPS support. The build uses only the archived fork. The
C++ probe includes its test helper. It supplies explicit one-thread
parameters to the runtime because fold-bench has no thread-count flag.

```bash
cmake -S .local/cpp -B .local/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_NUMBER=8705 -DLLAMA_BUILD_COMMIT=df1494949
cmake --build .local/build --parallel 2 --target test-fold-state llama-fold-bench test-sampling test-llama-archs
ctest --test-dir .local/build -R '^test-(fold-state|sampling)$' --output-on-failure --parallel 1
clang++ -std=c++17 -O2 .local/cpp/tests/test-fold-state.cpp -o .local/state
.local/state
clang++ -std=c++17 -O2 -I.local/cpp/src audit/differential.cpp -o .local/differential
python -B audit/differential.py > .local/parity.json
python -B -O audit/differential.py > .local/parity-opt.json
cmp .local/parity.json .local/parity-opt.json
cp audit/probe.cpp .local/
(
  cd .local
  sh ../audit/build-probe.sh
  ./probe --native > native.txt 2> native.log
  ./probe --linear > linear.txt 2> linear.log
  LLAMA_FOLD_UNFOLD_SELFTEST=1 LLAMA_FOLD_DEBUG=1 ./probe --native > debug.txt 2> debug.log
)
for mode in '' '-O'; do
  python -B $mode -m pytest -p no:cacheprovider -q .local/llm/tests/{test_memory_fold_kv,test_monoid_fold,test_path_llm}.py
done
```

The probe reports observations. Its zero exit means the fixture ran,
including the accepted rollback and missing-capture reproductions.
Read the [runtime findings](audit/README.md) before interpreting the
numbers. Bitwise identity across different toolchains is untested.
