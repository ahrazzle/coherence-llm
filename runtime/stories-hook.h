#pragma once
// Stories15M only. One CPU graph callback after the third residual block.
#include "common.h"
#include "llama-cpp.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int D = 288, N = 64;
static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}
struct Hook {
    std::string mode;
    std::ifstream input;
    std::ofstream capture;
    std::vector<float> left, right, bias;
    int fired = 0, rank = 0;

    std::vector<float> read(int n) {
        std::vector<float> values(n);
        input.read(reinterpret_cast<char *>(values.data()),n*sizeof(float));
        check(bool(input),"short input");
        return values;
    }

    void setup(const char * arg) {
        if (mode=="native") return;
        if (mode=="record") {
            capture.open(arg,std::ios::binary);
            check(bool(capture),"capture");
            return;
        }
        input.open(arg,std::ios::binary);
        check(bool(input),"open map");
        if (mode=="swap") return;
        check(mode=="map","bad mode");
        int32_t r = 0;
        input.read(reinterpret_cast<char *>(&r),sizeof(r));
        check(r>=0 && r<=D,"invalid rank");
        rank=r;
        bias=read(D);
        left=read(D*rank);
        right=read(rank*D);
        check(input.peek()==EOF,"trailing coefficients");
    }

    static bool eval(ggml_tensor * t, bool ask, void * opaque) {
        if (strcmp(t->name,"l_out-2")!=0) return false;
        if (ask) return true;
        auto & h = *static_cast<Hook *>(opaque);
        if (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[0]!=D || t->ne[1]<1 || t->ne[1]>128 || ggml_nelements(t)!=t->ne[1]*D) return false;
        ++h.fired;
        const int rows = int(t->ne[1]);
        std::vector<float> x(rows*D);
        ggml_backend_tensor_get(t,x.data(),0,ggml_nbytes(t));
        if (h.mode=="record") {
            h.capture.write(reinterpret_cast<const char *>(x.data()),ggml_nbytes(t));
            return bool(h.capture);
        }
        if (h.mode=="swap") {
            h.input.read(reinterpret_cast<char *>(x.data()),ggml_nbytes(t));
            if (!h.input) return false;
        } else {
            // h' = h + (h L) R + b. No cross-token operation.
            std::vector<double> z(h.rank);
            for (int i=0;i<rows;++i) {
                std::fill(z.begin(),z.end(),0.0);
                for (int j=0;j<D;++j)
                    for (int k=0;k<h.rank;++k)
                        z[k] += double(x[i*D+j])*h.left[j*h.rank+k];
                for (int j=0;j<D;++j) {
                    double v=double(x[i*D+j])+h.bias[j];
                    for (int k=0;k<h.rank;++k) v+=z[k]*h.right[k*D+j];
                    x[i*D+j]=float(v);
                }
            }
        }
        ggml_backend_tensor_set(t,x.data(),0,ggml_nbytes(t));
        return true;
    }
};
