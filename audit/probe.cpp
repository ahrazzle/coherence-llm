// Deterministic model construction uses the pinned tree's own test helper.
#define main original_arch_test_main
#include "test-llama-archs.cpp"
#undef main
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-fold.h"
#include <cmath>

static void check(bool pass, const char *what) {
    if (!pass) throw std::runtime_error(what);
}
static bool interpolate = false;
static void fixture_weights(ggml_tensor *t, void *seed) {
    if (strstr(t->name, "rope_freqs")) {
        std::vector<float> ones(ggml_nelements(t),1.f);
        check(t->type==GGML_TYPE_F32,"frequency dtype");
        ggml_backend_tensor_set(t,ones.data(),0,ggml_nbytes(t));
    } else set_tensor_data(t,seed);
}
static llama_model_ptr fixture(llm_arch arch) {
    auto gg = get_gguf_ctx(arch, false);
    if (arch == LLM_ARCH_GEMMA4) {
        const uint32_t mask[] = {1,0};
        gguf_set_val_u32(gg.get(), "gemma4.context_length", 1024);
        gguf_set_arr_data(gg.get(), "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, mask, 2);
        gguf_set_val_u32(gg.get(), "gemma4.embedding_length_per_layer_input", 0);
        gguf_set_val_u32(gg.get(), "gemma4.attention.key_length_swa", 128);
        gguf_set_val_u32(gg.get(), "gemma4.attention.value_length_swa", 128);
    }
    auto p = llama_model_default_params();
    p.progress_callback = silent_model_load_progress;
    p.n_gpu_layers = 0;
    size_t seed = 918031;
    llama_model_ptr m(llama_model_init_from_user(gg.get(), fixture_weights, &seed, p));
    check(bool(m), "model init");
    return m;
}
static llama_context_ptr make_ctx(llama_model *m, bool fold, bool unfold=false, int seq=1, int window=256) {
    auto p = llama_context_default_params();
    p.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
    p.rope_freq_scale = interpolate ? 0.5f : 1.0f;
    p.n_threads = p.n_threads_batch = 1;
    p.n_ctx = 1024; p.n_batch = 512; p.n_ubatch = 512; p.swa_full = false;
    p.n_seq_max = seq; p.fold_kv = fold; p.fold_exact_window = window;
    p.fold_unfold = unfold; p.fold_unfold_span = 2; p.fold_unfold_tau = 0.0;
    return llama_context_ptr(llama_init_from_model(m,p));
}
static llama_kv_cache_fold *bank(llama_context *c) {
    auto iswa = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(c));
    check(iswa, "missing iswa");
    auto b = dynamic_cast<llama_kv_cache_fold *>(iswa->get_base());
    check(b, "missing Fold base");
    return b;
}
static std::vector<float> step(llama_context *ctx, llama_token *t, int n) {
    check(llama_decode(ctx,llama_batch_get_one(t,n))==0, "decode");
    auto p = llama_get_logits_ith(ctx,-1);
    check(p, "no logits");
    for (int i=0;i<128;i++) check(std::isfinite(p[i]), "nonfinite");
    return {p,p+128};
}
static double error(const std::vector<float>& a, const std::vector<float>& b) {
    double e=0;
    for(size_t i=0;i<a.size();++i) e=std::max(e,std::fabs(double(a[i]-b[i])));
    return e;
}
int main(int argc, char **argv) {
    interpolate = (argc==2 && !strcmp(argv[1],"--linear"));
    llama_backend_init();
    try {
        auto model = fixture(LLM_ARCH_GEMMA4);
        auto stock = make_ctx(model.get(),false);
        auto fold = make_ctx(model.get(),true,false,1,64);
        check(stock && fold, "context");
        auto b=bank(fold.get());
        check(!b->get_can_shift() && b->get_fold_exact_window()==256, "shift or clamp");
        auto tokens = get_tokens(400,128,91552);
        auto base=step(stock.get(),tokens.data(),320);
        auto cold=step(fold.get(),tokens.data(),320);
        auto st=b->get_fold_state(1);
        check(st && st->n_folded==64 && st->ring.size()==256 && st->bins.size()==1, "harvest");
        double dec_err=0;
        for(int i=320;i<337;++i) {
            auto y=step(fold.get(),&tokens[i],1);
            dec_err=std::max(dec_err,error(y,step(stock.get(),&tokens[i],1)));
            int mass=0;
            for(auto &bin: st->bins) mass += bin.mass;
            check(st->ring.size()==256 && mass==i+1-256 && st->total_tokens==uint64_t(i+1), "decode mass");
        }
        printf("prefill_max_abs=%.9g decode_max_abs=%.9g mass=%llu bins=%zu window=%zu\n",
               error(base,cold),dec_err,(unsigned long long)st->n_folded,st->bins.size(),st->ring.size());
        auto mem=llama_get_memory(fold.get());
        bool rm=llama_memory_seq_rm(mem,0,329,-1);
        st=b->get_fold_state(1);
        printf("remove_suffix_329 accepted=%d public_max=%d host_total=%llu host_last=%.0f\n",
               rm,llama_memory_seq_pos_max(mem,0),st?(unsigned long long)st->total_tokens:0,
               st && !st->ring.empty()?st->ring.back().pos:-1.);
        auto clean = make_ctx(model.get(),true);
        step(clean.get(),tokens.data(),320);
        for(int i=320;i<329;++i) step(clean.get(),&tokens[i],1);
        llama_token replacement = (tokens[329]+37)%128;
        auto clean_y = step(clean.get(),&replacement,1);
        auto resumed_y = step(fold.get(),&replacement,1);
        int copies=0, stale=0;
        for(const auto &t: b->get_fold_state(1)->ring) {
            copies += t.pos == 329;
            stale += t.pos > 329;
        }
        printf("resume_delta=%.9g copies_at_329=%d stale_after_329=%d public_max=%d host_total=%llu\n",
               error(resumed_y,clean_y), copies, stale, llama_memory_seq_pos_max(mem,0),
               (unsigned long long)b->get_fold_state(1)->total_tokens);
        llama_memory_clear(mem,true);
        check(!b->get_fold_state(1), "clear retained state");
        auto replay=step(fold.get(),tokens.data(),320);
        printf("clear_replay_max_abs=%.9g\n",error(cold,replay));
        auto unfold=make_ctx(model.get(),true,true);
        check(bool(unfold),"unfold ctx");
        auto u=bank(unfold.get());
        step(unfold.get(),tokens.data(),320);
        for(int i=320;i<325;++i) step(unfold.get(),&tokens[i],1);
        printf("unfold_retained=%zu retained_bytes=%zu\n",u->unfold_retained_rows(),u->unfold_retained_bytes());
        check(u->unfold_retained_rows()==69,"unfold retention");
        llama_memory_clear(llama_get_memory(unfold.get()),true);
        check(!u->unfold_retained_rows(),"unfold reset");
        check(!make_ctx(model.get(),true,false,2),"multi-seq admitted");
        auto plain=fixture(LLM_ARCH_LLAMA);
        check(!make_ctx(plain.get(),true),"non-iswa admitted");
        auto g3=fixture(LLM_ARCH_GEMMA3);
        auto c3=make_ctx(g3.get(),true);
        if(c3) {
            auto g3b=bank(c3.get());
            step(c3.get(),tokens.data(),320);
            printf("gemma3_fold_admitted=1 layer0_capture=%d layer1_capture=%d pending_compaction=%d\n",
                   int(g3b->get_fold_state(0)!=nullptr),int(g3b->get_fold_state(1)!=nullptr),
                   int(g3b->fold_needs_compact()));
        } else printf("gemma3_fold_admitted=0\n");
        printf("guards=pass\n");
    } catch (const std::exception &e) {
        fprintf(stderr,"fixture: %s\n",e.what()); return 1;
    }
    llama_backend_free();
}
