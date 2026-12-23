// Evaluate the real upstream constexpr tile-selection functions on the host.
#include <iostream>
#include <tuple>
#include "tile_size.h"

int main() {
    for (int d : {64, 96, 128, 192, 256}) {
        for (int dv : {64, 96, 128, 192, 256, 512}) {
            if (dv != d && !(d == 64 && (dv == 256 || dv == 512)) && !(d == 192 && dv == 128)) continue;
            for (int bytes : {1, 2}) for (int mask : {0, 1, 2}) for (int paged : {0, 1})
                for (int softcap : {0, 1}) for (int colmajor : {0, 1}) for (int one_wg : {0, 1}) {
                    if (colmajor && bytes != 1) continue;
#ifndef TEST_VLLM
                    if (one_wg) continue;
                    auto [m,n,rs,overlap] = tile_size_fwd_sm90(d,dv,mask==1,mask==2,bytes,colmajor,paged,softcap);
#else
                    auto [m,n,rs,overlap] = tile_size_fwd_sm90(d,dv,mask==1,mask==2,bytes,colmajor,paged,softcap,one_wg);
#endif
                    std::cout << "sm90," << d << ',' << dv << ',' << bytes << ',' << mask << ',' << paged << ',' << softcap << ',' << colmajor << ',' << one_wg
                              << ',' << m << ',' << n << ',' << rs << ',' << overlap << '\n';
                }
            for (int bytes : {1,2}) for (int mask : {0,1,2}) for (int paged : {0,1}) for (int softcap : {0,1})
                for (int sm86 : {0,1}) for (int varlen_split : {0,1}) for(int append : {0,1}) {
                    auto [m,n,warps,stages,q_regs] = tile_size_fwd_sm8x(sm86,d,dv,mask==1,mask==2,bytes,paged,varlen_split,softcap,append);
                    std::cout << "sm8x," << d << ',' << dv << ',' << bytes << ',' << mask << ',' << paged << ',' << softcap << ',' << sm86 << ',' << varlen_split << ',' << append
                              << ',' << m << ',' << n << ',' << warps << ',' << stages << ',' << q_regs << '\n';
                }
        }
    }
}
