// CPU smoke demo for the pinned fork. Keep model storage and KV policy independent.
#include "common.h"
#include "llama.h"
#include "llama-model.h"
#include "stories-hook.h"
#include "llama-cpp.h"
#include "llama-kv-cache-fold.h"
#include "llama-kv-cache-iswa.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

static void require(bool ok, const char * error) {
    if (!ok) throw std::runtime_error(error);
}

static void generate(const char * path, const std::string & mode, const char * prompt, const char * correction) {
    const bool fold = mode == "fold" || mode == "unfold";
    require(mode == "stock" || fold, "choose stock, fold or unfold");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    require(bool(model), "GGUF load failed");
    if (model->arch==LLM_ARCH_LLAMA && model->output_norm && model->output_norm->type==GGML_TYPE_F16) {
        throw std::runtime_error("unsupported F16 norms on this CPU build. Check the legacy conversion guide");
    }
    auto * vocab = llama_model_get_vocab(model.get());
    auto ids = common_tokenize(vocab, prompt, true, false);
    require(!ids.empty(), "empty token sequence");
    constexpr size_t steps = 24;
    const size_t limit = std::min<size_t>(4096, llama_model_n_ctx_train(model.get()));
    require(ids.size() + steps <= limit, "prompt + 24 exceeds the model or demo limit");
    if (fold) {
        require(limit >= 1024, "Fold demo needs at least 1024 context slots");
        require(ids.size() > 256, "use more than 256 prompt tokens to exercise folding");
    }
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_ctx = limit;
    cp.n_batch = cp.n_ubatch = std::min<size_t>(512, limit);
    cp.swa_full = false;
    cp.fold_kv = fold;
    cp.fold_exact_window = 256;
    cp.fold_unfold = mode == "unfold";
    Hook h;
    if (correction) {
        require(!fold && llama_model_n_embd(model.get())==D && llama_model_n_layer(model.get())==6 &&
                llama_vocab_n_tokens(vocab)==32000 && llama_model_size(model.get())==18350208,
                "this map is for the Stories15M Q4 demo only");
        h.mode="map";
        h.setup(correction);
        cp.cb_eval=Hook::eval;
        cp.cb_eval_user_data=&h;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    require(bool(ctx), "context refused this configuration");
    for (size_t i = 0; i < ids.size();) {
        int n = std::min<size_t>(cp.n_batch, ids.size() - i);
        require(llama_decode(ctx.get(), llama_batch_get_one(ids.data()+i,n)) == 0, "prefill failed");
        i += n;
    }
    fprintf(stderr, "demo mode=%s model_bytes=%llu input=%zu context=%zu\n",
            mode.c_str(), (unsigned long long) llama_model_size(model.get()), ids.size(), limit);
    if (fold) {
        auto * mem = dynamic_cast<llama_kv_cache_iswa *>(llama_get_memory(ctx.get()));
        auto * bank = mem ? dynamic_cast<llama_kv_cache_fold *>(mem->get_base()) : nullptr;
        require(bank, "no Fold cache");
        int captured = 0;
        for (int il = 0; il < llama_model_n_layer(model.get()); ++il) {
            auto * st = bank->get_fold_state(il);
            if (!st) continue;
            uint64_t mass = 0;
            for (const auto & bin : st->bins) mass += bin.mass;
            require(mass && mass + st->ring.size() == ids.size(), "incorrect folded mass");
            ++captured;
        }
        require(captured, "no captured layers");
        fprintf(stderr, "demo global_capture_layers=%d retained_bytes=%zu\n",
                captured, bank->unfold_retained_bytes());
    }
    std::string output;
    for (size_t i = 0; i < steps; ++i) {
        const auto * logits = llama_get_logits_ith(ctx.get(), -1);
        const auto n = llama_vocab_n_tokens(vocab);
        require(logits && n > 0, "missing logits");
        for (int j = 0; j < n; ++j) require(std::isfinite(logits[j]), "nonfinite logits");
        llama_token token = std::max_element(logits, logits + n) - logits;
        if (llama_vocab_is_eog(vocab,token)) break;
        output += common_token_to_piece(vocab,token,false);
        if (i+1 < steps) require(llama_decode(ctx.get(), llama_batch_get_one(&token,1))==0, "decode failed");
    }
    if (correction) {
        require(h.fired>0,"repair hook missed");
        fprintf(stderr,"demo correction_rank=%d callback_count=%d\n",h.rank,h.fired);
    }
    fwrite(output.data(),1,output.size(),stdout);
    puts("");
}

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: run-local MODEL.gguf stock|fold|unfold 'raw prompt' [STORIES_Q4.map]\n");
        return 2;
    }
    llama_backend_init();
    int status = 0;
    try { generate(argv[1], argv[2], argv[3], argc==5 ? argv[4] : nullptr); }
    catch (const std::exception & e) { fprintf(stderr,"demo error: %s\n",e.what()); status = 1; }
    llama_backend_free();
    return status;
}
