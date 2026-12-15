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
            t->ne[0]!=D || t->ne[1]!=N || ggml_nelements(t)!=N*D) return false;
        ++h.fired;
        std::vector<float> x(N*D);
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
            for (int i=0;i<N;++i) {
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

static void run(char ** argv) {
    Hook h;
    h.mode=argv[2];
    h.setup(argv[3]);
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    llama_model_ptr model(llama_model_load_from_file(argv[1],mp));
    check(model && llama_model_n_embd(model.get())==D && llama_model_n_layer(model.get())==6,
          "expected Stories15M");
    const auto * vocab=llama_model_get_vocab(model.get());
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=1;
    cp.n_ctx=128;
    cp.n_batch=cp.n_ubatch=N;
    if (h.mode!="native") {
        cp.cb_eval=Hook::eval;
        cp.cb_eval_user_data=&h;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(),cp));
    check(bool(ctx),"context");
    std::string line;
    int block=0;
    std::cout << std::setprecision(15);
    while (std::getline(std::cin,line)) {
        auto tokens=common_tokenize(vocab,line,true,false);
        check(tokens.size()>=N+1 && tokens[0]==llama_vocab_bos(vocab),"need BOS + 64 tokens");
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        std::vector<int8_t> all(N,1);
        auto batch=llama_batch_get_one(tokens.data(),N);
        batch.logits=all.data();
        check(llama_decode(ctx.get(),batch)==0,"decode");
        for (int i=0;i<N;++i) {
            const float * logits=llama_get_logits_ith(ctx.get(),i);
            check(logits,"logits");
            const int n=llama_vocab_n_tokens(vocab);
            const int top=int(std::max_element(logits,logits+n)-logits);
            double sum=0;
            for (int j=0;j<n;++j) sum+=std::exp(double(logits[j])-logits[top]);
            double nll=std::log(sum)+double(logits[top])-logits[tokens[i+1]];
            check(std::isfinite(nll),"nonfinite");
            std::cout << block << ' ' << i << ' ' << tokens[i+1] << ' ' << top << ' ' << nll << '\n';
        }
        ++block;
    }
    check(block>0 && (h.mode=="native" || h.fired==block),"hook count");
    if (h.mode=="swap") check(h.input.peek()==EOF,"unconsumed donor");
}
int main(int argc,char ** argv) {
    if (argc!=4) return 2;
    llama_backend_init();
    try { run(argv); } catch(const std::exception & e) {
        fprintf(stderr,"probe error: %s\n",e.what());
        return 1;
    }
    llama_backend_free();
}
