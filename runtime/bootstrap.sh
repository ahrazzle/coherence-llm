#!/bin/sh
# Build only from a private export in a NEW directory. Set CPP to the upstream checkout.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
dest=${FOLD_DEMO_DIR:-$here/../.local/runtime}
pin=df149494900e079290f35e21cbe4f35c902a9ebb
: "${CPP:?point CPP at the pinned fork}"
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
git -C "$CPP" archive "$pin" > "$dest/source.tar"
cd "$dest"
mkdir cpp
tar -xf source.tar -C cpp
(cd cpp && patch -f -p1 < "$here/guardrails.patch")
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
cmake -S cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_NUMBER=8705 -DLLAMA_BUILD_COMMIT=df1494949
cmake --build build --parallel 2 --target test-fold-state test-sampling test-llama-archs llama-quantize
ctest --test-dir build -R '^test-(fold-state|sampling)$' --output-on-failure --parallel 1
sh "$here/compile.sh"
./regression fixture-f32.gguf fixture-q4.gguf > regression.out 2> regression.log
python3 "$here/check.py" regression.out regression.log
if [ -f ../stories15M.bin ] && [ -f ../tokenizer.bin ]; then
    ./convert --llama2c-model ../stories15M.bin --copy-vocab-from-model ../tokenizer.bin --llama2c-output-model stories-f32.gguf
    ./build/bin/llama-quantize stories-f32.gguf stories-q4.gguf Q4_0 1
    ./build/bin/llama-quantize stories-f32.gguf stories-q5.gguf Q5_0 1
else
    echo "Built the runner. Supply your own GGUF. See README.md for optional Stories15M inputs."
fi
