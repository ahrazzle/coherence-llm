// Deterministic model construction uses the pinned tree's own test helper.
#define main original_arch_test_main
#include "test-llama-archs.cpp"
#undef main
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"
#include "llama-kv-cache-fold.h"
#include <cmath>

static void check(bool pass, const char *what) {
    if (!pass) throw std::runtime_error(what);
}
static float scale = 1.0f, base = 0.0f;
static void fixture_weights(ggml_tensor *t, void *seed) {
    if (strstr(t->name, "rope_freqs")) {
        std::vector<float> ones(ggml_nelements(t),1.f);
        check(t->type==GGML_TYPE_F32,"frequency dtype");
        ggml_backend_tensor_set(t,ones.data(),0,ggml_nbytes(t));
    } else set_tensor_data(t,seed);
}
static llama_model_ptr fixture(llm_arch arch, const char * output = nullptr, bool swa_only = false) {
    auto gg = get_gguf_ctx(arch, false);
    if (arch == LLM_ARCH_GEMMA4) {
        const uint32_t mask[] = {1, swa_only ? 1u : 0u};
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
    if (output) {
        gguf_context_ptr out(gguf_init_empty());
        gguf_set_kv(out.get(),gg.get());
        for (const auto & item : m->tensors_by_name) {
            if (gguf_find_tensor(out.get(),item.first.c_str()) < 0)
                gguf_add_tensor(out.get(),item.second);
        }
        check(gguf_write_to_file(out.get(),output,false), "write GGUF");
    }
    return m;
}
static llama_context_ptr make_ctx(llama_model *m, bool fold, bool unfold=false, int seq=1, int window=256, float ext=0, int draft=0) {
    auto p = llama_context_default_params();
    p.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
    p.rope_freq_scale = scale;
    p.rope_freq_base = base;
    p.yarn_ext_factor = ext;
    p.clr_n_layer_draft = draft;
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
static void exercise(llama_model * model, const char * name) {
    auto stock = make_ctx(model,false);
    auto fold = make_ctx(model,true,false,1,64);
    auto control = make_ctx(model,true);
    check(stock && fold && control, "context");
    auto b = bank(fold.get());
    check(!b->get_can_shift() && b->get_fold_exact_window()==256, "shift or clamp");
    auto tokens = get_tokens(400,128,91552);
    auto dense = step(stock.get(),tokens.data(),320);
    auto cold = step(fold.get(),tokens.data(),320);
    check(error(cold,dense) < 1e-7, "prefill changed");
    check(error(cold,step(control.get(),tokens.data(),320))==0,"prefill nondeterminism");
    auto st = b->get_fold_state(1);
    check(st && st->n_folded==64 && st->ring.size()==256 && st->bins.size()==1, "harvest");
    for(int i=320;i<337;++i) {
        auto y=step(fold.get(),&tokens[i],1);
        check(error(y,step(control.get(),&tokens[i],1))==0, "control drift");
        int mass=0;
        for(auto &bin: st->bins) mass += bin.mass;
        check(st->ring.size()==256 && mass==i+1-256 && st->total_tokens==uint64_t(i+1), "mass");
    }
    auto mem = llama_get_memory(fold.get());
    check(!llama_memory_seq_rm(mem,0,329,-1), "stale suffix removal");
    check(!llama_memory_seq_rm(mem,-1,0,10), "partial prefix removal");
    check(llama_memory_seq_rm(mem,0,100,100) && llama_memory_seq_rm(mem,0,337,-1),"empty remove");
    st = b->get_fold_state(1);
    check(st && st->total_tokens==337 && st->ring.back().pos==336 &&
          llama_memory_seq_pos_max(mem,0)==336,"removal mutated memory");
    auto y = step(fold.get(),&tokens[337],1);
    auto ref = step(control.get(),&tokens[337],1);
    check(error(y,ref)==0 && st->total_tokens==338,"partial deletion affected decode");
    check(llama_memory_seq_rm(mem,-1,0,-1),"clear");
    check(!b->get_fold_state(1) && llama_memory_seq_pos_max(mem,0)==-1,"clear retained state");
    check(error(cold,step(fold.get(),tokens.data(),320))==0,"clear replay");
    auto unfold = make_ctx(model,true,true);
    check(bool(unfold),"unfold ctx");
    auto u=bank(unfold.get());
    step(unfold.get(),tokens.data(),320);
    for(int i=320;i<325;++i) step(unfold.get(),&tokens[i],1);
    check(u->unfold_retained_rows()==69,"retained count");
    llama_memory_clear(llama_get_memory(unfold.get()),true);
    check(!u->unfold_retained_rows(),"unfold reset");
    printf("PASS weights=%s scale=%g base=%g prefill_diff=%.9g mass=337 rejected_edit_diff=0 clear_replay_diff=0 retained=69\n",
           name, scale, base, error(cold,dense));
}
int main(int argc, char **argv) {
    llama_backend_init();
    try {
        check(argc==3,"usage: regression NEW_F32.gguf NEW_Q4.gguf");
        auto m=fixture(LLM_ARCH_GEMMA4,argv[1]);
        check(!make_ctx(m.get(),true,false,2),"multi-sequence accepted");
        check(!make_ctx(m.get(),true,false,1,256,1),"unsupported YaRN accepted");
        check(!make_ctx(m.get(),true,false,1,256,0,1),"no capture in draft");
        check(!make_ctx(fixture(LLM_ARCH_LLAMA).get(),true),"non-ISWA accepted");
        check(!make_ctx(fixture(LLM_ARCH_GEMMA3).get(),true),"missing graph accepted");
        check(!make_ctx(fixture(LLM_ARCH_GEMMA4,nullptr,true).get(),true),"all-SWA accepted");
        puts("PASS guards=multi-seq,yarn,draft-no-capture,llama,gemma3,all-swa");
        auto q = llama_model_quantize_default_params();
        q.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
        q.nthread = 1;
        check(llama_model_quantize(argv[1],argv[2],&q)==0,"quantization");
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        for (int i=1;i<=2;++i) {
            llama_model_ptr model(llama_model_load_from_file(argv[i],mp));
            check(bool(model),"reload");
            bool quant = false;
            for (auto &item : model->tensors_by_name) quant |= ggml_is_quantized(item.second->type);
            check(quant==(i==2),"wrong weight type");
            for (int mode=0;mode<3;++mode) {
                scale = mode==0 ? 1.0f : 0.5f;
                base = mode==2 ? 25000.0f : 0.0f;
                exercise(model.get(), i==1 ? "F32" : "Q4_0");
            }
        }
    } catch (const std::exception & e) {
        fprintf(stderr,"failure: %s\n",e.what());
        return 1;
    }
    llama_backend_free();
}
