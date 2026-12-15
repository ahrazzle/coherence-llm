#include "stories-hook.h"

static void run(char ** argv, bool grid) {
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
            std::cout << block << ' ' << i << ' ' << tokens[i+1] << ' ' << top << ' ' << nll;
            if (grid) {
                for (double t : {0.8,1.2,1.4,1.6,1.8,2.0,2.5,3.0}) {
                    double s=0.0;
                    for (int j=0;j<n;++j) s+=std::exp((double(logits[j])-logits[top])/t);
                    std::cout << ' ' << std::log(s)+(double(logits[top])-logits[tokens[i+1]])/t;
                }
            }
            std::cout << '\n';
        }
        ++block;
    }
    check(block>0 && (h.mode=="native" || h.fired==block),"hook count");
    if (h.mode=="swap") check(h.input.peek()==EOF,"unconsumed donor");
}
int main(int argc,char ** argv) {
    if (argc!=4 && !(argc==5 && !strcmp(argv[4],"--grid"))) return 2;
    llama_backend_init();
    try { run(argv, argc==5); } catch(const std::exception & e) {
        fprintf(stderr,"probe error: %s\n",e.what());
        return 1;
    }
    llama_backend_free();
}
