// Binary host-state witness, includes the unmodified Fold header from the pinned source.
#include "llama-fold-state.h"
#include <cstdio>
#include <cstdlib>

static void out(const std::vector<float> &v) {
    if (fwrite(v.data(),sizeof(float),v.size(),stdout)!=v.size()) std::abort();
}
static void scalar(double x) { if(fwrite(&x,sizeof(x),1,stdout)!=1) std::abort(); }
int main(int argc, char **argv) {
    if (argc!=3) return 2;
    llama_fold_layer_state st;
    st.init(2,8,256,std::atoi(argv[1])==1);
    st.retain=std::atoi(argv[2])==1;
    float k[16], v[16];
    while (fread(k,4,16,stdin)==16) {
        if (fread(v,4,16,stdin)!=16) return 3;
        st.append(k,v,st.total_tokens);
    }
    scalar(st.total_tokens); scalar(st.n_folded); scalar(st.ring.size()); scalar(st.bins.size());
    scalar(st.n_retained()); scalar(st.retained_bytes());
    for(const auto &b:st.bins) {
        scalar(b.level); scalar(b.mass); scalar(b.sum_pos); scalar(b.pos_lo); scalar(b.pos_hi);
        out(b.sum_k); out(b.sum_v); out(b.sum_k2);
    }
    for(const auto &r:st.ring) {scalar(r.pos);out(r.k);out(r.v);}
    if(st.retain) {
        out(st.ret_pos);
        for(auto h:st.ret_k) scalar(llama_fold_f16_to_f32(h));
        for(auto h:st.ret_v) scalar(llama_fold_f16_to_f32(h));
    }
}
