# FlashAttention SVG 制图模板

这些原图以具体线程和寄存器布局为核心, 适合放大逐格追踪. 新图按实际 kernel 配置绘制, 保留 SVG 矢量文字和矩阵格子.

## 四张 FA2 原图

| 原图 | 画法和知识点 |
| --- | --- |
| [00 GMem → SMem](fa2_0_qkv_stage_thread_layout.svg) | 顶部真实 B/H/N/D、block、Br/Bc、threads、stage、pad; 顺序条展示 Q、K0、wait/sync、V0、K1. 左侧 GMem 与右侧 SMem 地址格对应, 展示每个 T0~T255 的复制区域、8 half/格、stride、PAD、slot byte offset; 图末接 Q/K ldmatrix 到 R_Q/R_K. |
| [01 QK SMem → Reg → MMA](fa2_1_qk_smem_reg_mma_warp0.svg) | 固定 warp 0、tile_K_d=0. 每个 j 一行, 完整 Q/K 网格保留未读区域; 画出 m16n8k16 操作数区域、S 的输出小块以及 L0~L31 的 4 个 FP32 累加器. D0~15 一格一 half, 后续维度按 8 half 压缩并注明. |
| [02 V SMem → Reg](fa2_2_v_smem_reg_warp0.svg) | 按 tile_V_Bc=0~3 逐阶段展示 ldmatrix.x2.trans, 保留完整 V[64,136] 网格; j=0~15 全部 R_V[j][0/1] 的 32 lane 寄存器表, 分清低/高 half 的 V[r,c] / V[r+1,c]. |
| [03 PV Reg → MMA → GMem O](fa2_3_pv_reg_mma_warp0.svg) | 各 tile_V_Bc 展示 P/V 输入和 R_O 的 FP32 坐标/寄存器, 对应 w=0/2/4/6; 最后一节展示 R_D packed FP16 → shuffle → R_Z → O, 仅标实际 writer 和 16 B 向量 store. |

原图 00 中的 Br=Bc=64、D=128、256 threads 配置是图自身的历史示例. 当前 `fa2_split_q_kv.cu` 的实际 CTA 为 128 threads, 所以后续必须用真实 launch/模板实例重新计算布局, 不能直接套用旧图的线程数或 MMA 累加精度.

FA1 的 [GMem/SMem](../../flash-attn-v1/figure/fa1_0_qkv_stage_thread_layout.svg)、[QK](../../flash-attn-v1/figure/fa1_1_mma_rounds_smem_acc.svg)、[P shuffle](../../flash-attn-v1/figure/fa1_2_reg_shuffle_to_smem_p_warp0.svg)、[PV](../../flash-attn-v1/figure/fa1_3_pv_smem_reg_mma_warp0.svg) 是跨 warp P 交换的对应原图.

## 可复用规则

1. 计算与代码同步. 图顶写实际模板参数、dtype、block/warp/warpgroup、迭代、pad/swizzle. 每一面板对应代码一次 load/MMA/同步/写回; 编号跟随执行顺序.
2. 源与目的矩阵画完整行列坐标, 标逻辑 shape、物理 stride 和元素/字节单位. 灰色 `#eef1f5` 表示未被当前指令覆盖或 padding; 用文字区分. 若压缩显示剩余维度, 注明比例.
3. 线程归属使用固定浅色. Warp0~7 分别为 `#cbc8ed #ccebd7 #fff0b6 #f2cbd3 #c8e4f4 #f7d9b4 #d8dcf1 #d9e9b6`; warp 内 L0~7、8~15、16~23、24~31 重用前四色. 地址提供者所在元素用黑色边框, 低/高 K 分片用 `#94d9cf/#ffd095` 并配图例.
4. 每个被读取或写入的寄存器列标对应代码名、lane、寄存器序号和 packed .lo/.hi 或 FP32 f0~f3 的矩阵坐标. MMA 左/右操作数、分数/输出 accumulator 分开; 用箭头、乘号和必要的 shuffle 路线表示数据流. GMem O 写回明确 writer、目标坐标与 store 字节数.
5. Hopper 图延续同一套视觉语言. TMA 源/目标 tile 和搬运提交者、mbarrier slot/phase、producer/consumer warpgroup、WGMMA SS/RS 及 128 线程输出布局直接标出. 异步图增加各 warpgroup 的时间线, 标 commit/wait/复用边界.

输出为可缩放的独立 SVG, 背景为浅灰、内容区白色、阶段标题蓝灰、网格白/浅灰细线. 大图按阶段竖向展开, 单页允许非常大, 方便逐格放大. 生成后解析 XML、渲染检查裁切和重叠, 用代码和 PTX ISA 或真实 CuTe layout 核对所有元素映射.
