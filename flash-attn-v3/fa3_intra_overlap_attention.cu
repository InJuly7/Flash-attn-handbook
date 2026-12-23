#include "fa3_hopper_primitives.cuh"

// m64n64k16: 每 lane 32 个 FP32 accumulator，覆盖两行 x 16 列。
#define ACC64_NAMES "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
                    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define ACC64_ARGS(c) \
    "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), \
    "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), \
    "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), \
    "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
#define WGMMA_64_SS(c, a, b, trans) \
    asm volatile("{.reg .pred p; setp.ne.u32 p,1,0;" \
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " ACC64_NAMES \
                 ", %32, %33, p, 1, 1, 0, %34;}" : ACC64_ARGS(c) : "l"(a), "l"(b), "n"(trans) : "memory")
#define WGMMA_WAIT_GROUP(n) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory")
#define FENCE_ACC64(c) asm volatile("" : ACC64_ARGS(c))

namespace fa3_intra {
constexpr int Br = 64, Bc = 64, D = 64, Threads = 128, Tile = 64 * 64;
constexpr float kScaleLog2 = 1.4426950408889634f / 8.f;
constexpr float kLn2 = 0.6931471805599453f;
using fa3::shared_address;
using fa3::swizzle128;
using fa3::descriptor;
using fa3::exp2_approx;

__device__ __forceinline__ void tma_tile(__half* smem, const CUtensorMap* map, int row, int head, int batch, uint32_t bar) {
    const int ld_gmem_r = row, ld_gmem_c = 0;
    const int st_smem_r = 0, st_smem_c = 0;
    const uint32_t st_smem = shared_address(smem + st_smem_r * D + st_smem_c);
    TMA_LOAD_4D(st_smem,map,ld_gmem_c,head,ld_gmem_r,batch,bar);
}

// Full Prefill, D64。P 采用 SS 路径，双 P slot 使 Softmax(n) 可写 P(n)，
// 同时 PV(n-1) 仍从另一个 slot 读取。QK(n) 和 PV(n-1) 是独立 async groups。
template <bool Overlap>
__global__ void fa3_intra_kernel(const __grid_constant__ CUtensorMap q_map,
                                 const __grid_constant__ CUtensorMap k_map,
                                 const __grid_constant__ CUtensorMap v_map,
                                 __half* O,float* LSE,int heads,int sq,int sk) {
    const int tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const int r=warp*16+lane/4, c=lane%4*2;
    const int b=blockIdx.y/heads,h=blockIdx.y%heads,q_tile=blockIdx.x;
    const int tiles=sk/Bc;
    extern __shared__ __align__(1024) __half Q_smem[];
    auto K_smem = reinterpret_cast<__half(*)[Tile]>(Q_smem + Tile);
    auto V_smem = K_smem + 2;
    auto P_smem = V_smem + 2;
    __shared__ __align__(8) uint64_t q_full,kv_full[2];
    const uint32_t q_bar=shared_address(&q_full);
    if (tid==0) {
        MBARRIER_INIT(q_bar);
        MBARRIER_INIT(shared_address(&kv_full[0]));
        MBARRIER_INIT(shared_address(&kv_full[1]));
        FENCE_PROXY_ASYNC_SHARED();
        MBARRIER_EXPECT_TX(q_bar,int(Tile*sizeof(__half)));
        tma_tile(Q_smem,&q_map,q_tile*Br,h,b,q_bar);
        for (int slot=0;slot<min(2,tiles);++slot) {
            const uint32_t bar=shared_address(&kv_full[slot]);
            MBARRIER_EXPECT_TX(bar,int(2*Tile*sizeof(__half)));
            tma_tile(K_smem[slot],&k_map,slot*Bc,h,b,bar);
            tma_tile(V_smem[slot],&v_map,slot*Bc,h,b,bar);
        }
    }
    __syncthreads();
    MBARRIER_WAIT(q_bar,0);
    float m[2]={-INFINITY,-INFINITY},l[2]={},R_O[32]={};
    for (int tile=0;tile<tiles;++tile) {
        const int slot=tile%2, phase=tile/2%2, prev=slot^1;
        MBARRIER_WAIT(shared_address(&kv_full[slot]),phase);
        float R_S[32]={};
        FENCE_ACC64(R_S);
        FENCE_ACC64(R_O);
        WGMMA_FENCE();
#pragma unroll
        for (int k=0;k<D;k+=16) {
            const int ld_smem_q_c=k,ld_smem_k_c=k;
            const uint64_t desc_q=descriptor(Q_smem+ld_smem_q_c,16);
            const uint64_t desc_k=descriptor(K_smem[slot]+ld_smem_k_c,16);
            WGMMA_64_SS(R_S,desc_q,desc_k,0);
        }
        WGMMA_COMMIT();
        if (tile>0) {
            if constexpr (!Overlap) WGMMA_WAIT_GROUP(0);
#pragma unroll
            for (int k=0;k<Bc;k+=16) {
                const int ld_smem_p_c=k,ld_smem_v_r=k;
                const uint64_t desc_p=descriptor(P_smem[prev]+ld_smem_p_c,16);
                const uint64_t desc_v=descriptor(V_smem[prev]+ld_smem_v_r*D,Bc*128);
                WGMMA_64_SS(R_O,desc_p,desc_v,1);
            }
            WGMMA_COMMIT();
            if constexpr (Overlap) WGMMA_WAIT_GROUP(1);
            else WGMMA_WAIT_GROUP(0);
        } else WGMMA_WAIT_GROUP(0);
        FENCE_ACC64(R_S);

        float rescale[2];
#pragma unroll
        for (int row=0;row<2;++row) {
            float m_new=m[row];
#pragma unroll
            for (int j=0;j<Bc/8;++j) {
                const int f=j*4+row*2;
                R_S[f]*=kScaleLog2; R_S[f+1]*=kScaleLog2;
                m_new=fmaxf(m_new,fmaxf(R_S[f],R_S[f+1]));
            }
            m_new=fmaxf(m_new,__shfl_xor_sync(0xffffffff,m_new,1,4));
            m_new=fmaxf(m_new,__shfl_xor_sync(0xffffffff,m_new,2,4));
            rescale[row]=exp2_approx(m[row]-m_new);
            float sum=0.f;
#pragma unroll
            for (int j=0;j<Bc/8;++j) {
                const int f=j*4+row*2;
                const float p0=exp2_approx(R_S[f]-m_new),p1=exp2_approx(R_S[f+1]-m_new);
                sum+=p0+p1;
                const int st_smem_p_r=r+row*8,st_smem_p_c=j*8+c;
                const int physical=swizzle128((st_smem_p_r*Bc+st_smem_p_c)*sizeof(__half));
                auto* st_smem_p=reinterpret_cast<__half2*>(reinterpret_cast<uint8_t*>(P_smem[slot])+physical);
                *st_smem_p=__floats2half2_rn(p0,p1);
            }
            sum+=__shfl_xor_sync(0xffffffff,sum,1,4);
            sum+=__shfl_xor_sync(0xffffffff,sum,2,4);
            l[row]=l[row]*rescale[row]+sum;
            m[row]=m_new;
        }
        FENCE_PROXY_ASYNC_SHARED();
        // PV(n-1) 完成后才能 rescale O；此时 P(n) 已经写到另一个 slot。
        WGMMA_WAIT_GROUP(0);
        FENCE_ACC64(R_O);
#pragma unroll
        for (int j=0;j<D/8;++j) {
            R_O[j*4]*=rescale[0]; R_O[j*4+1]*=rescale[0];
            R_O[j*4+2]*=rescale[1]; R_O[j*4+3]*=rescale[1];
        }
        __syncthreads();
        if (tid==0 && tile>0 && tile+1<tiles) {
            const uint32_t bar=shared_address(&kv_full[prev]);
            MBARRIER_EXPECT_TX(bar,int(2*Tile*sizeof(__half)));
            tma_tile(K_smem[prev],&k_map,(tile+1)*Bc,h,b,bar);
            tma_tile(V_smem[prev],&v_map,(tile+1)*Bc,h,b,bar);
        }
    }

    {
        const int slot=(tiles-1)%2;
        FENCE_ACC64(R_O);
        WGMMA_FENCE();
#pragma unroll
        for (int k=0;k<Bc;k+=16) {
            const uint64_t desc_p=descriptor(P_smem[slot]+k,16);
            const uint64_t desc_v=descriptor(V_smem[slot]+k*D,Bc*128);
            WGMMA_64_SS(R_O,desc_p,desc_v,1);
        }
        WGMMA_COMMIT();
        WGMMA_WAIT_GROUP(0);
        FENCE_ACC64(R_O);
    }
#pragma unroll
    for (int row=0;row<2;++row) {
        const int st_gmem_o_r=q_tile*Br+r+row*8;
#pragma unroll
        for (int j=0;j<D/8;++j) {
            const int st_gmem_o_c=j*8+c,f=j*4+row*2;
            __half* st_gmem_o=O+((b*sq+st_gmem_o_r)*heads+h)*D+st_gmem_o_c;
            *reinterpret_cast<__half2*>(st_gmem_o)=__floats2half2_rn(R_O[f]/l[row],R_O[f+1]/l[row]);
        }
        if (lane%4==0) LSE[(b*heads+h)*sq+st_gmem_o_r]=(m[row]+log2f(l[row]))*kLn2;
    }
}

CUresult make_map(CUtensorMap& map,const __half* data,int batch,int heads,int seq) {
    uint64_t dims[]={D,uint64_t(heads),uint64_t(seq),uint64_t(batch)};
    uint64_t strides[]={D*sizeof(__half),uint64_t(D)*heads*sizeof(__half),uint64_t(D)*heads*seq*sizeof(__half)};
    uint32_t box[]={D,1,64,1},steps[]={1,1,1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_FLOAT16,4,const_cast<__half*>(data),dims,strides,box,steps,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <bool Overlap>
cudaError_t launch(const __half* Q,const __half* K,const __half* V,__half* O,float* LSE,
                   int batch,int heads,int sq,int sk,cudaStream_t stream) {
    if (batch<=0||heads<=0||sq<=0||sk<=0||sq%Br||sk%Bc) return cudaErrorInvalidValue;
    alignas(64) CUtensorMap q_map{},k_map{},v_map{};
    if (make_map(q_map,Q,batch,heads,sq)!=CUDA_SUCCESS||make_map(k_map,K,batch,heads,sk)!=CUDA_SUCCESS||
        make_map(v_map,V,batch,heads,sk)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    constexpr int bytes=7*Tile*sizeof(__half);
    auto status=cudaFuncSetAttribute(fa3_intra_kernel<Overlap>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if (status!=cudaSuccess) return status;
    fa3_intra_kernel<Overlap><<<dim3(sq/Br,batch*heads),Threads,bytes,stream>>>(q_map,k_map,v_map,O,LSE,heads,sq,sk);
    return cudaGetLastError();
}
} // namespace fa3_intra

extern "C" int run_fa3_intra(const __half* Q,const __half* K,const __half* V,__half* O,float* LSE,
                             int batch,int heads,int sq,int sk,int overlap,cudaStream_t stream) {
    if (overlap) return fa3_intra::launch<true>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
    return fa3_intra::launch<false>(Q,K,V,O,LSE,batch,heads,sq,sk,stream);
}

#ifndef FA3_LIBRARY
#include "fa3_strategy_test_support.cuh"
int main() {
    for (int overlap : {0,1}) {
        fa3_test::dense<__half>(overlap?"intra wait1":"intra wait0",128,320,64,
            [=](auto q,auto k,auto v,auto o,auto lse,int b,int h,int sq,int sk) {
                return cudaError_t(run_fa3_intra(q,k,v,o,lse,b,h,sq,sk,overlap,nullptr));
            });
    }
}
#endif
