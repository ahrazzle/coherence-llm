#!/bin/sh
# Run in the isolated directory containing cpp/ and build/.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
compile_demo() {
    "${CXX:-c++}" -std=c++17 -O1 -DNDEBUG -Icpp/tests -Icpp/common -Icpp/ggml/include \
        -Icpp/include -Icpp/src -Icpp/vendor "$1" build/common/libcommon.a \
        build/vendor/cpp-httplib/libcpp-httplib.a -Lbuild/bin \
        "-Wl,-rpath,$PWD/build/bin" -lllama -lggml -lggml-base -lggml-cpu -lggml-blas -o "$2"
}
compile_demo "$here/run-local.cpp" run-local
compile_demo "$here/regression.cpp" regression
compile_demo "$here/repair-probe.cpp" repair-probe
compile_demo cpp/examples/convert-llama2c-to-ggml/convert-llama2c-to-ggml.cpp convert
