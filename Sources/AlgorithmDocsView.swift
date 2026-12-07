import SwiftUI

struct AlgorithmDocsView: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("算力与显存估算核心算法说明")
                        .font(.title2.bold())
                    Text("以下公式完整对应本程序计算引擎（ComputeEngine）中的每一项推导逻辑，涵盖显存占用、多卡拓扑对齐、Roofline 推理时延估算，以及多机分布式与多副本扩展模型。")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                }

                algoSection(
                    title: "一、总显存占用模型（全链路统一二进制 GiB）",
                    formula: "V_total(GiB) = V_weight(GiB) + V_KV(GiB) + V_act(GiB)",
                    details: [
                        "1. 模型权重显存：优先读取已核验的官方 Checkpoint 索引全量张量体积（如 DeepSeek-V4-Flash-0731 原版 FP4+FP8 为 155.43 GiB / 166.88 GB，昇腾 W8A8 为 291.83 GiB / 313.35 GB；DeepSeek-V4.1-Flash 官方包为 475.3 GiB）。未收录精确索引的组合则按 V_weight(GiB) = 总参数量(B) × 10⁹ × 单参数有效字节 / 1024³ 统一换算为二进制 GiB，消除 GB 与 GiB 混用误差。",
                        "2. KV Cache 显存（含 TP 副本因子）：V_KV(GiB) = C_inst × L_eff × 单副本单Token KV字节 × S_kv × TP复制因子 / 1024³。",
                        "   • 标准 GQA 架构（如 Qwen3、Gemma）：直接按模型配置 2 × Layers × KV_Heads × Head_Dim × 2 Bytes 动态推导。",
                        "   • 压缩注意力架构：如 DeepSeek-V4-Flash-0731（官方 config 为 43 层、1 个 KV 头、head_dim 512，CSA+HCA 混合）或 DeepSeek-V3.2（MLA 61 层潜向量），当 numKVHeads < TP 并行度时，每张卡至少需保留 1 份完整 KV 头，系统自动乘以 TP 复制因子（如单头在 TP=8 下为 8× 副本）。",
                        "3. 激活值与框架开销：V_act(GiB) = 2.5 GiB（CUDA/CANN 运行时）+ 0.06 × V_weight（CUDA Graph 与显存碎片）+ Chunked Prefill 峰值激活缓冲。"
                    ]
                )

                algoSection(
                    title: "二、卡数计算与单机 / 多机拓扑对齐",
                    formula: "N_min = ceil( V_total(GiB) / (V_card(GiB) × U_safe) )  （默认安全利用率 U_safe = 88%）",
                    details: [
                        "1. 单机模式（默认）：将 N_min 向上对齐至合法张量并行度（1 / 2 / 4 / 8 / 16）。若单机总显存不足（例如 8×32 GiB 昇腾 910B4 无法放下 291.83 GiB 的 0731 W8A8 权重包），直接提示 OOM。",
                        "2. 双 Die 与 PCIe 拓扑区分：对双 Die 封装卡（如华为昇腾 910C，单卡=2逻辑Die）按逻辑 Rank 规模计算片间通信与效率；对 8 卡 PCIe 无 NVLink 服务器（如 RTX 5090 / L20），推荐 TP=4 × PP=2 对齐双路 NUMA。",
                        "3. 多机分布式与多副本：分布式跨机按互联协议（IB XDR/NDR、RoCE v2、HCCS、25GbE）施加带宽与效率折损；多副本模式通过 AI 网关负载均衡实现高并发近似线性扩展。"
                    ]
                )

                algoSection(
                    title: "三、芯片与量化路径校准的 Roofline 性能估算",
                    formula: "TPOT = [max((权重读取 + KV读取) / BW_eff(GiB/s), 算力耗时) + 通信延迟] ÷ 投机解码加速比",
                    details: [
                        "1. 芯片差异化校准：针对不同芯片架构与软件栈设定差异化有效带宽利用率（如 NVIDIA HBM3/3e ~72%、Blackwell GDDR7 ~66%、Ada GDDR6 ~56%、昇腾 910C 双Die ~58%、昇腾 910B ~52%）与 Prefill MFU，并将标称 GB/s 统一换算为 GiB/s。",
                        "2. 量化执行路径校准：区分 Blackwell 原生 FP4 路径（RTX PRO 6000 / 5090 / B200）、非原生 FP4 反量化路径（H20 / L20 Marlin 核函数）及国产卡原生 W8A8 路径。",
                        "3. 投机解码 (DSpark / MTP)：支持开启投机解码并自定义单路提速倍率（自动随并发数衰减）。注：跨芯片精准选型请优先参考「DeepSeek V4 Flash 实测卡片」中的公开压测结论。"
                    ]
                )

                algoSection(
                    title: "四、功耗、电费与综合 TCO 成本模型",
                    formula: "月度 TCO = 硬件月度折旧 + 机房月度电费；百万输出 Token 成本 = 月度 TCO / 月度有效输出 Token 数",
                    details: [
                        "1. 机房峰值供电需求：P_facility = (N_cards × TDP_card / 1000 + N_nodes × 0.65 kW) × PUE（单台双路服务器底座功耗按 650W 估算）。",
                        "2. 实际平均运行功耗：考虑 GPU 空闲基础功耗约占 TDP 的 30%，平均功耗 P_avg = [P_gpu × (0.30 + 0.70 × 负载率) + P_base × 0.85] × PUE。",
                        "3. 月度/年度电费：月度电费 = P_avg × 每日运行时长 × 30 × 电价（元/kWh）；年度按 365 天计。",
                        "4. 硬件采购与折旧：总采购 CapEx = N_cards × 单卡单价 + N_nodes × 单台底座价；月度折旧 = CapEx / (折旧年限 × 12)。",
                        "5. 单位百万输出 Token 成本：按月度有效产出 Token（系统总输出吞吐 × 3600 × 每日时长 × 30 × 负载率）分摊月度 TCO，可直接与云端 API 定价做经济性对比。"
                    ]
                )
            }
            .padding(20)
        }
        .background(Color(nsColor: .underPageBackgroundColor))
    }

    private func algoSection(title: String, formula: String, details: [String]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.headline)
            Text(formula)
                .font(.system(.subheadline, design: .monospaced).bold())
                .foregroundColor(.accentColor)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.accentColor.opacity(0.08))
                .cornerRadius(6)

            VStack(alignment: .leading, spacing: 6) {
                ForEach(details, id: \.self) { line in
                    Text(line)
                        .font(.subheadline)
                        .foregroundColor(.primary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
    }
}
