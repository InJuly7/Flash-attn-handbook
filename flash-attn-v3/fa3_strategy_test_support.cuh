#pragma once
#include "fa3_hopper_primitives.cuh"
#include <limits>
#include <cstring>

namespace fa3_test {
template <typename T>
struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { if (n) CUDA_CHECK(cudaMalloc(&ptr,n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& host) : Buffer(host.size()) {
        if (count) CUDA_CHECK(cudaMemcpy(ptr,host.data(),count*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Buffer() { if (ptr) CUDA_CHECK(cudaFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<T> read() const {
        std::vector<T> host(count);
        if (count) CUDA_CHECK(cudaMemcpy(host.data(),ptr,count*sizeof(T),cudaMemcpyDeviceToHost));
        return host;
    }
};

template <typename T>
std::vector<T> input(size_t n,uint32_t& seed) {
    std::vector<T> data(n);
    for (auto& x:data) {
        seed=1664525u*seed+1013904223u;
        x=T(float(int((seed>>16)&0xffff)-32768)/16384.f);
    }
    return data;
}

// 独立 CPU double reference。dense 采用 BSHD，ragged 的 O 采用 THD、LSE 采用 HT。
template <typename T, typename Out>
void verify(const char* name,const std::vector<T>& q,const std::vector<T>& k,const std::vector<T>& v,
            const std::vector<Out>& out,const std::vector<float>& lse,
            int batch,int heads,int d,int sq,int sk,const std::vector<int>& qlens,const std::vector<int>& klens,
            bool ragged,bool causal,int left=-1,int right=-1,float cap=0.f) {
    double max_abs=0.,max_lse=0.;
    int qoffset=0;
    const int total_q=ragged ? int(out.size())/(heads*d) : batch*sq;
    for (int b=0;b<batch;++b) {
        const int nq=qlens[b],nk=klens[b];
        for (int h=0;h<heads;++h) {
            for (int row:{0,nq/2,nq-1}) {
                if (row<0) continue;
                std::vector<double> score(nk,-std::numeric_limits<double>::infinity());
                double m=-std::numeric_limits<double>::infinity();
                for (int col=0;col<nk;++col) {
                    const int diagonal=row+nk-nq;
                    if ((causal&&col>diagonal)||(left>=0&&col<diagonal-left)||(right>=0&&col>diagonal+right)) continue;
                    double s=0;
                    for (int i=0;i<d;++i)
                        s+=double(float(q[((b*sq+row)*heads+h)*d+i]))*float(k[((b*sk+col)*heads+h)*d+i]);
                    s/=std::sqrt(double(d));
                    if (cap>0) s=cap*std::tanh(s/cap);
                    score[col]=s;
                    m=std::max(m,s);
                }
                double l=0;
                for (auto& s:score) {s=std::isfinite(m)?std::exp(s-m):0.;l+=s;}
                const int seqrow=ragged?qoffset+row:b*sq+row;
                for (int i=0;i<d;++i) {
                    double expected=0;
                    for (int col=0;col<nk;++col) expected+=score[col]*float(v[((b*sk+col)*heads+h)*d+i]);
                    if(l>0)expected/=l;
                    const double actual=float(out[(seqrow*heads+h)*d+i]);
                    assert(std::isfinite(actual));
                    max_abs=std::max(max_abs,std::abs(actual-expected));
                }
                const double actual=lse[ragged?h*total_q+seqrow:(b*heads+h)*sq+row];
                if(l>0) {
                    assert(std::isfinite(actual));
                    max_lse=std::max(max_lse,std::abs(actual-(m+std::log(l))));
                } else assert(actual==-INFINITY);
            }
        }
        qoffset+=nq;
    }
    std::printf("%s: max_abs=%g max_lse_abs=%g\n",name,max_abs,max_lse);
    assert(max_abs<(sizeof(T)==1?0.08:0.004));
    assert(max_lse<(sizeof(T)==1?0.004:0.00003));
}

template <typename T,typename Launch>
void dense(const char* name,int sq,int sk,int d,Launch launch) {
    constexpr int B=2,H=2;
    using Out=fa3::Output<T>;
    uint32_t seed=713;
    const auto q=input<T>(B*sq*H*d,seed),k=input<T>(B*sk*H*d,seed),v=input<T>(B*sk*H*d,seed);
    Buffer<T> Q(q),K(k),V(v);
    Buffer<Out> O(q.size()); Buffer<float> LSE(B*H*sq);
    CUDA_CHECK(launch(Q.ptr,K.ptr,V.ptr,O.ptr,LSE.ptr,B,H,sq,sk));
    CUDA_CHECK(cudaDeviceSynchronize());
    verify(name,q,k,v,O.read(),LSE.read(),B,H,d,sq,sk,std::vector<int>(B,sq),std::vector<int>(B,sk),false,false);
}
} // namespace fa3_test
