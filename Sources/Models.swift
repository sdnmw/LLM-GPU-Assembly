import Foundation

// MARK: - Model Definitions

enum ModelFamily: String, CaseIterable, Identifiable, Codable {
    case remote = "在线导入 (HF / ModelScope)"
    case deepseek = "DeepSeek 系列"
    case qwen = "Qwen 通义千问系列"
    case kimiGlm = "Kimi / GLM 系列"
    case gemma = "Gemma 系列"
    var id: String { rawValue }
}

enum AttentionArchitecture: String, Codable {
    case gqa = "GQA (Grouped-Query Attention)"
    case mla = "MLA (Multi-Head Latent Attention)"
    case csaHca = "CSA + HCA (稀疏压缩混合注意力)"
    case csa2Ced = "CSA2 + CED (因果编解码压缩注意力)"
    case gdnQsa = "GDN + QSA (线性/稀疏混合注意力)"
}

struct LLMModelSpec: Identifiable, Hashable, Codable {
    let id: String
    let name: String
    let family: ModelFamily
    let totalParamsB: Double          // 总参数量 (Billion, 10^9)
    let activePrefillParamsB: Double  // Prefill 单 token 激活参数 (Billion)
    let activeDecodeParamsB: Double   // Decode 单 token 激活参数 (Billion)
    let isMoE: Bool
    let numLayers: Int
    let hiddenSize: Int
    let numKVHeads: Int
    let headDim: Int
    let maxContextTokens: Int
    let attentionType: AttentionArchitecture
    /// 对于 MLA / CSA / CSA2 / GDN 等非标准 GQA 架构，提供按论文/官方 config 标定的 BF16 等效单 token KV 字节数；
    /// 对于标准 GQA 架构，计算引擎直接按 `2 * numLayers * numKVHeads * headDim * 2` 动态推导。
    let compressedKVBytesPerTokenFP16: Double?
    /// 已核验的官方 Checkpoint 权重包精确体积（单位：GiB，含官方 safetensors 索引全量张量）
    let verifiedCheckpointGiB: [QuantizationType: Double]
    /// 是否内置 DSpark / MTP 投机解码模块
    let supportsSpeculativeDecoding: Bool
    let nativeQuantNote: String
    let sourceURL: String
    /// 在线导入模型的默认推荐量化精度（可选）
    let preferredQuant: QuantizationType?

    init(
        id: String,
        name: String,
        family: ModelFamily,
        totalParamsB: Double,
        activePrefillParamsB: Double,
        activeDecodeParamsB: Double,
        isMoE: Bool,
        numLayers: Int,
        hiddenSize: Int,
        numKVHeads: Int,
        headDim: Int,
        maxContextTokens: Int,
        attentionType: AttentionArchitecture,
        compressedKVBytesPerTokenFP16: Double?,
        verifiedCheckpointGiB: [QuantizationType: Double],
        supportsSpeculativeDecoding: Bool,
        nativeQuantNote: String,
        sourceURL: String,
        preferredQuant: QuantizationType? = nil
    ) {
        self.id = id
        self.name = name
        self.family = family
        self.totalParamsB = totalParamsB
        self.activePrefillParamsB = activePrefillParamsB
        self.activeDecodeParamsB = activeDecodeParamsB
        self.isMoE = isMoE
        self.numLayers = numLayers
        self.hiddenSize = hiddenSize
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.maxContextTokens = maxContextTokens
        self.attentionType = attentionType
        self.compressedKVBytesPerTokenFP16 = compressedKVBytesPerTokenFP16
        self.verifiedCheckpointGiB = verifiedCheckpointGiB
        self.supportsSpeculativeDecoding = supportsSpeculativeDecoding
        self.nativeQuantNote = nativeQuantNote
        self.sourceURL = sourceURL
        self.preferredQuant = preferredQuant
    }

    /// 计算在 BF16/FP16 下单 token 的逻辑 KV 字节数（不含 TP 复制）
    var baseKVBytesPerTokenFP16: Double {
        if let compressed = compressedKVBytesPerTokenFP16 {
            return compressed
        }
        // 标准 GQA: 2 (K&V) * layers * kv_heads * head_dim * 2 Bytes (FP16)
        return Double(2 * numLayers * numKVHeads * headDim * 2)
    }

    var architectureSummary: String {
        if isMoE {
            if abs(activePrefillParamsB - activeDecodeParamsB) > 0.1 {
                return "MoE · 总参 \(formatB(totalParamsB)) · 激活 \(formatB(activePrefillParamsB))(P)/\(formatB(activeDecodeParamsB))(D)"
            }
            return "MoE · 总参 \(formatB(totalParamsB)) · 激活 \(formatB(activeDecodeParamsB))"
        } else {
            return "Dense · \(formatB(totalParamsB))"
        }
    }

    private func formatB(_ val: Double) -> String {
        if val >= 1000 {
            return String(format: "%.1fT", val / 1000.0)
        } else if val == floor(val) {
            return String(format: "%.0fB", val)
        } else {
            return String(format: "%.1fB", val)
        }
    }
}

// MARK: - Quantization

enum QuantizationType: String, CaseIterable, Identifiable, Codable {
    case bf16 = "BF16 / FP16 (16-bit)"
    case fp8 = "FP8 E4M3 (8-bit)"
    case fp4fp8Mixed = "FP4+FP8 混合 (DS-V4 官方)"
    case int8 = "INT8 / W8A8 (8-bit)"
    case ggufQ8 = "GGUF Q8_0 (~8.5-bit)"
    case nvfp4 = "NVFP4 / MXFP4 (~4.25-bit)"
    case int4 = "INT4 AWQ/GPTQ (~4.4-bit)"
    case ggufQ4KM = "GGUF Q4_K_M (~4.65-bit)"
    case ggufQ3KM = "GGUF Q3_K_M (~3.6-bit)"

    var id: String { rawValue }

    /// 每个参数平均占用字节数（含分组缩放因子 scale/zero-point 元数据开销，用于无精确权重索引时的估算）
    var bytesPerParam: Double {
        switch self {
        case .bf16: return 2.00
        case .fp8: return 1.02
        case .fp4fp8Mixed: return 0.56
        case .int8: return 1.02
        case .ggufQ8: return 1.06
        case .nvfp4: return 0.53
        case .int4: return 0.55
        case .ggufQ4KM: return 0.58
        case .ggufQ3KM: return 0.45
        }
    }

    var requiresFP8Hardware: Bool {
        self == .fp8 || self == .fp4fp8Mixed
    }

    var requiresFP4Hardware: Bool {
        self == .nvfp4 || self == .fp4fp8Mixed
    }

    var shortLabel: String {
        switch self {
        case .bf16: return "BF16"
        case .fp8: return "FP8"
        case .fp4fp8Mixed: return "FP4+FP8"
        case .int8: return "W8A8/INT8"
        case .ggufQ8: return "Q8_0"
        case .nvfp4: return "NVFP4"
        case .int4: return "INT4"
        case .ggufQ4KM: return "Q4_K_M"
        case .ggufQ3KM: return "Q3_K_M"
        }
    }
}

enum KVCachePrecision: String, CaseIterable, Identifiable {
    case fp16 = "BF16 / FP16 (2 Bytes)"
    case fp8 = "FP8 / INT8 (1 Byte)"
    case fp4 = "FP4 压缩 (0.5 Byte)"

    var id: String { rawValue }

    var scaleFactorRelativeToFP16: Double {
        switch self {
        case .fp16: return 1.0
        case .fp8: return 0.5
        case .fp4: return 0.25
        }
    }
}

// MARK: - GPU / Accelerator Definitions

enum GPUVendor: String, CaseIterable, Identifiable {
    case nvidia = "NVIDIA"
    case amd = "AMD (Instinct / Radeon)"
    case intel = "Intel (Gaudi)"
    case huawei = "华为昇腾 (Ascend)"
    case cambricon = "寒武纪 (Cambricon)"
    case metax = "沐曦 (MetaX)"
    case iluvatar = "天数智芯 (Iluvatar)"
    case hygon = "海光 (Hygon DCU)"
    case mthreads = "摩尔线程 (Moore Threads)"
    case kunlunxin = "昆仑芯 (Kunlunxin)"
    case birenEnflame = "壁仞 / 燧原"
    case apple = "Apple Silicon (统一内存)"
    var id: String { rawValue }
}

struct GPUCardSpec: Identifiable, Hashable {
    let id: String
    let name: String
    let vendor: GPUVendor
    let vramGB: Double                // 显存容量（标称 GiB，与 nvidia-smi / npu-smi 一致）
    let memoryType: String
    let memoryBandwidthGBs: Double    // 标称显存带宽 (GB/s)
    let fp16TFLOPS: Double            // Dense FP16/BF16 TFLOPS
    let fp8OrInt8TOPS: Double         // Dense FP8/INT8 TOPS
    let supportsNativeFP8: Bool
    let supportsNativeFP4: Bool
    let intraNodeInterconnect: String
    let intraNodeBandwidthGBs: Double // 单卡双向互联带宽 GB/s
    let tdpWatts: Int
    let defaultCardsPerNode: Int
    // 芯片架构与软件栈差异化校准系数
    let decodeBandwidthEfficiency: Double // 典型 Decode 显存有效带宽利用率 (0.45~0.75)
    let prefillMFU: Double                // 典型 Prefill 有效算力利用率 (0.28~0.50)
    let isDualDiePackage: Bool            // 是否双 Die 封装（如昇腾 910C，单卡=2逻辑Die）
    let sourceURL: String
    let notes: String

    /// 参考市场单卡价格（万元 RMB，仅供 TCO 测算初始默认值，用户可在界面自由修改）
    var defaultReferencePriceWanRMB: Double {
        switch id {
        case "nv-gb300-nvl72": return 46.0
        case "nv-gb200-nvl72": return 35.0
        case "nv-b300": return 42.0
        case "nv-b200": return 32.0
        case "nv-h200-sxm": return 26.0
        case "nv-h200-nvl": return 24.0
        case "nv-h100-sxm": return 22.0
        case "nv-h100-pcie": return 19.5
        case "nv-h800-sxm": return 21.0
        case "nv-h20-141": return 12.5
        case "nv-h20-96": return 9.5
        case "nv-a100-80": return 8.0
        case "nv-a800-80": return 7.8
        case "nv-a100-40": return 4.5
        case "nv-rtx-pro-6000": return 7.2
        case "nv-rtx-pro-6000-server": return 7.8
        case "nv-rtx-pro-6000d": return 6.8
        case "nv-rtx-pro-5000-72": return 4.8
        case "nv-rtx-pro-5000": return 3.6
        case "nv-rtx-6000-ada": return 5.5
        case "nv-l40s": return 6.2
        case "nv-l20": return 4.5
        case "nv-l4": return 1.8
        case "nv-rtx-5090": return 2.2
        case "nv-rtx-5080": return 1.0
        case "nv-rtx-4090": return 1.5
        case "nv-rtx-3090": return 0.7
        case "amd-mi355x": return 28.0
        case "amd-mi350x": return 24.0
        case "amd-mi325x": return 18.0
        case "amd-mi300x": return 14.0
        case "amd-w7900": return 2.8
        case "intel-gaudi3": return 11.5
        case "hw-950dt-superpod": return 19.5
        case "hw-950pr-superpod": return 16.0
        case "hw-910c-128": return 15.0
        case "hw-910b-64": return 10.5
        case "hw-910b4-32": return 6.5
        case "hw-300i-duo-96": return 2.8
        case "mthreads-s5000": return 11.0
        case "mthreads-s4000": return 5.2
        case "kunlunxin-p800": return 10.5
        case "kunlunxin-r300": return 3.5
        case "biren-br100": return 9.5
        case "enflame-s60": return 4.8
        case "cambricon-mlu590": return 11.0
        case "cambricon-mlu370-x8": return 4.2
        case "iluvatar-bi150": return 8.1
        case "iluvatar-bi100": return 4.8
        case "iluvatar-mr100": return 3.6
        case "hygon-scalex640": return 13.5
        case "hygon-scalex40": return 11.5
        case "hygon-k100-ai": return 7.5
        case "hygon-k100": return 5.2
        case "metax-c500": return 8.5
        case "metax-n100": return 2.5
        case "apple-m3-ultra-512": return 7.2
        case "apple-m4-max-128": return 2.8
        default: return 6.0
        }
    }

    /// 厂商官方公开指导价 / 官网售价（仅收录官方明确公布的价格，B2B 商谈定价统一标注“无官方资料”）
    var officialPriceLabel: String {
        switch id {
        case "nv-rtx-6000-ada": return "$6,800 (官方指导价)"
        case "nv-rtx-5090": return "$1,999 / ¥16,499 起"
        case "nv-rtx-5080": return "$999 / ¥8,299 起"
        case "nv-rtx-4090": return "$1,599 / ¥12,999 起"
        case "nv-rtx-3090": return "$1,499 / ¥11,999 起"
        case "amd-w7900": return "$3,999 (官方指导价)"
        case "intel-gaudi3": return "$125,000 / 8卡套件 (单卡 $15,625)"
        case "apple-m3-ultra-512": return "$9,499 / ¥74,249 起"
        case "apple-m4-max-128": return "$3,499 / ¥27,749 起"
        default: return "无官方资料"
        }
    }
}

// MARK: - Multi-Node & Interconnect

enum DeploymentMode: String, CaseIterable, Identifiable {
    case singleNode = "单机部署（默认）"
    case multiNodeDistributed = "多机分布式（单模型跨机）"
    case multiNodeReplica = "多机多副本（横向扩展并发）"
    var id: String { rawValue }
}

enum InterconnectNetwork: String, CaseIterable, Identifiable {
    case ibXdr800 = "InfiniBand XDR 800Gb/s (RDMA)"
    case ibNdr400 = "InfiniBand NDR 400Gb/s (RDMA)"
    case roce400 = "RoCE v2 400GbE (RDMA)"
    case roce200 = "RoCE v2 200GbE / 昇腾 HCCS+RoCE"
    case roce100 = "RoCE v2 100GbE"
    case eth25 = "普通以太网 25GbE TCP"

    var id: String { rawValue }

    var effectiveBandwidthGBs: Double {
        switch self {
        case .ibXdr800: return 92.0
        case .ibNdr400: return 46.0
        case .roce400: return 42.0
        case .roce200: return 22.0
        case .roce100: return 10.5
        case .eth25: return 2.5
        }
    }

    var crossNodeEfficiency: Double {
        switch self {
        case .ibXdr800: return 0.90
        case .ibNdr400: return 0.85
        case .roce400: return 0.82
        case .roce200: return 0.76
        case .roce100: return 0.65
        case .eth25: return 0.42
        }
    }

    var protocolSummary: String {
        switch self {
        case .ibXdr800: return "IB Verbs + NCCL GPUDirect RDMA · 适合跨机 TP/EP/PP"
        case .ibNdr400: return "IB Verbs + NCCL GPUDirect RDMA · 适合跨机 PP/EP 及低度 TP"
        case .roce400: return "RoCE v2 (PFC/ECN) + NCCL · 推荐跨机 PP/EP 或 P/D 分离"
        case .roce200: return "RoCE v2 + HCCL/NCCL · 推荐机内 TP + 跨机 PP/DP/PD 分离"
        case .roce100: return "100G RoCE v2 · 仅推荐跨机 PP 或多副本，避免跨机 TP"
        case .eth25: return "TCP/IP Socket · 严禁跨机 TP，仅建议多机独立副本负载均衡"
        }
    }
}

// MARK: - Calculation Result

struct CalculationResult {
    // 显存拆解（全链路统一二进制 GiB）
    let weightMemoryGB: Double        // 实际为 GiB
    let weightIsVerifiedIndex: Bool   // 是否取自官方权重包索引
    let kvCacheMemoryGB: Double       // 实际为 GiB（含最终 TP 副本）
    let kvReplicationFactor: Int      // 最终 TP 并行下的 KV 复制倍数
    let effectiveTP: Int              // 最终拓扑对应的单机内 TP 并行度
    let effectiveSeqLen: Int          // 每路实际预留 KV 长度 (tokens)
    let activationAndOverheadGB: Double
    let totalRequiredVRAMGB: Double

    // 卡数与节点配置
    let cardsPerNode: Int
    let minCardsByVRAM: Int
    let recommendedCardsPerInstance: Int
    let replicaCount: Int
    let totalCards: Int
    let totalNodes: Int
    let totalAvailableVRAMGB: Double
    let budgetAvailableVRAMGB: Double   // 扣除利用率上限后的预算可用总量
    let budgetRemainingVRAMGB: Double   // 预算内余量（可为负，表示超预算）
    let physicalRemainingVRAMGB: Double // 物理显存余量
    let peakPerCardVRAMGB: Double       // 最高单卡显存占用
    let usablePerCardVRAMGB: Double     // 单卡显存预算上限
    let isTightBudget: Bool             // 预算内余量临界 (<5% 或 <2 GiB)
    let hasNativeHardwareSupport: Bool  // 所选量化是否由硬件原生 Tensor Core 加速
    let vramUtilizationPercent: Double
    let fitsInSingleNode: Bool
    let topologyRecommendation: String

    // 性能估算
    let estimatedPrefillTokPerSec: Double
    let estimatedTTFTms: Double
    let estimatedDecodePerUserTokPerSec: Double
    let estimatedTPOTms: Double
    let estimatedSystemOutputTokPerSec: Double
    let bottleneckDescription: String
    let executionPathNote: String

    // 警告与提示
    let warnings: [String]
    // 算法推导追踪步骤
    let formulaSteps: [FormulaStep]

    // 功耗与 TCO 成本测算
    let gpuPeakPowerKW: Double
    let totalITPowerKW: Double
    let facilityPowerKW: Double
    let monthlyElectricityRMB: Double
    let annualElectricityRMB: Double
    let hardwareCapexWanRMB: Double
    let monthlyDepreciationWanRMB: Double
    let monthlyTotalTCOWanRMB: Double
    let costPerMillionOutputTokensRMB: Double
}

struct FormulaStep: Identifiable {
    let id = UUID()
    let title: String
    let formula: String
    let substituted: String
    let result: String
}

// MARK: - Public Benchmark Cards

struct BenchmarkDataPoint: Identifiable {
    let id = UUID()
    let concurrencyLabel: String
    let inputOutputLabel: String
    let contextLabel: String
    let ttftLabel: String
    let tpotOrItlLabel: String
    let throughputLabel: String
}

struct PublicBenchmarkCard: Identifiable {
    let id: String
    let title: String
    let subtitle: String
    let modelName: String
    let gpuName: String
    let serverConfig: String
    let totalVRAMLabel: String
    let quantizationAndEngine: String
    let isMeasured: Bool
    let badgeText: String
    let summaryHighlight: String
    let dataPoints: [BenchmarkDataPoint]
    let caveatNote: String
    let sourceTitle: String
    let sourceURL: String
    let linkedModelID: String
    let linkedGPUID: String
    let linkedQuant: QuantizationType
    let linkedCardsPerNode: Int
    let linkedConcurrency: Int
    let linkedContext: Int
}
