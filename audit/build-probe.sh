set -eu
clang++ -std=c++17 -O1 -DNDEBUG -Icpp/tests -Icpp/common -Icpp/ggml/include -Icpp/include -Icpp/src -Icpp/vendor \
 probe.cpp build/common/libcommon.a build/vendor/cpp-httplib/libcpp-httplib.a \
 -Lbuild/bin -Wl,-rpath,@executable_path/build/bin -lllama -lggml -lggml-base -lggml-cpu -lggml-blas -o probe
