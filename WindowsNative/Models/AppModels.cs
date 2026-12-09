using System.Text.Json.Serialization;

namespace LLMComputeCalculator.Models;

public static class EnumLabels
{
    public static readonly string[] ModelFamilies =
    [
        "在线导入 (HF / ModelScope)",
        "DeepSeek 系列",
        "Qwen 通义千问系列",
        "Kimi / GLM 系列",
        "Gemma 系列"
    ];

    public const string RemoteFamily = "在线导入 (HF / ModelScope)";

    public static readonly string[] GPUVendors =
    [
        "NVIDIA",
        "AMD (Instinct / Radeon)",
        "Intel (Gaudi)",
        "华为昇腾 (Ascend)",
        "寒武纪 (Cambricon)",
        "沐曦 (MetaX)",
        "天数智芯 (Iluvatar)",
        "海光 (Hygon DCU)",
        "摩尔线程 (Moore Threads)",
        "昆仑芯 (Kunlunxin)",
        "壁仞 / 燧原",
        "Apple Silicon (统一内存)"
    ];
}

public sealed record QuantizationOption(
    string Id,
    string DisplayName,
    string ShortLabel,
    double BytesPerParam,
    bool RequiresFP8Hardware,
    bool RequiresFP4Hardware)
{
    public override string ToString() => DisplayName;

    public static readonly QuantizationOption Bf16 = new("bf16", "BF16 / FP16 (16-bit)", "BF16", 2.00, false, false);
    public static readonly QuantizationOption Fp8 = new("fp8", "FP8 E4M3 (8-bit)", "FP8", 1.02, true, false);
    public static readonly QuantizationOption Fp4Fp8Mixed = new("fp4fp8Mixed", "FP4+FP8 混合 (DS-V4 官方)", "FP4+FP8", 0.56, true, true);
    public static readonly QuantizationOption Int8 = new("int8", "INT8 / W8A8 (8-bit)", "W8A8/INT8", 1.02, false, false);
    public static readonly QuantizationOption GgufQ8 = new("ggufQ8", "GGUF Q8_0 (~8.5-bit)", "Q8_0", 1.06, false, false);
    public static readonly QuantizationOption Nvfp4 = new("nvfp4", "NVFP4 / MXFP4 (~4.25-bit)", "NVFP4", 0.53, false, true);
    public static readonly QuantizationOption Int4 = new("int4", "INT4 AWQ/GPTQ (~4.4-bit)", "INT4", 0.55, false, false);
    public static readonly QuantizationOption GgufQ4KM = new("ggufQ4KM", "GGUF Q4_K_M (~4.65-bit)", "Q4_K_M", 0.58, false, false);
    public static readonly QuantizationOption GgufQ3KM = new("ggufQ3KM", "GGUF Q3_K_M (~3.6-bit)", "Q3_K_M", 0.45, false, false);

    public static readonly IReadOnlyList<QuantizationOption> All =
    [
        Bf16, Fp8, Fp4Fp8Mixed, Int8, GgufQ8, Nvfp4, Int4, GgufQ4KM, GgufQ3KM
    ];

    public static QuantizationOption FromRaw(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return Fp4Fp8Mixed;
        foreach (var q in All)
        {
            if (string.Equals(q.DisplayName, raw, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(q.Id, raw, StringComparison.OrdinalIgnoreCase))
            {
                return q;
            }
        }
        return Bf16;
    }
}

public sealed record KVCachePrecisionOption(
    string Id,
    string DisplayName,
    double ScaleFactorRelativeToFP16)
{
    public override string ToString() => DisplayName;

    public static readonly KVCachePrecisionOption Fp16 = new("fp16", "BF16 / FP16 (2 Bytes)", 1.0);
    public static readonly KVCachePrecisionOption Fp8 = new("fp8", "FP8 / INT8 (1 Byte)", 0.5);
    public static readonly KVCachePrecisionOption Fp4 = new("fp4", "FP4 压缩 (0.5 Byte)", 0.25);

    public static readonly IReadOnlyList<KVCachePrecisionOption> All = [Fp16, Fp8, Fp4];
}

public enum DeploymentMode
{
    SingleNode,
    MultiNodeDistributed,
    MultiNodeReplica
}

public static class DeploymentModeExtensions
{
    public static string ToDisplayName(this DeploymentMode mode) => mode switch
    {
        DeploymentMode.SingleNode => "单机部署（默认）",
        DeploymentMode.MultiNodeDistributed => "多机分布式（单模型跨机）",
        DeploymentMode.MultiNodeReplica => "多机多副本（横向扩展并发）",
        _ => "单机部署（默认）"
    };
}

public sealed record InterconnectOption(
    string Id,
    string DisplayName,
    double EffectiveBandwidthGBs,
    double CrossNodeEfficiency,
    string ProtocolSummary)
{
    public override string ToString() => DisplayName;

    public static readonly InterconnectOption IbXdr800 = new("ibXdr800", "InfiniBand XDR 800Gb/s (RDMA)", 92.0, 0.90, "IB Verbs + NCCL GPUDirect RDMA · 适合跨机 TP/EP/PP");
    public static readonly InterconnectOption IbNdr400 = new("ibNdr400", "InfiniBand NDR 400Gb/s (RDMA)", 46.0, 0.85, "IB Verbs + NCCL GPUDirect RDMA · 适合跨机 PP/EP 及低度 TP");
    public static readonly InterconnectOption Roce400 = new("roce400", "RoCE v2 400GbE (RDMA)", 42.0, 0.82, "RoCE v2 (PFC/ECN) + NCCL · 推荐跨机 PP/EP 或 P/D 分离");
    public static readonly InterconnectOption Roce200 = new("roce200", "RoCE v2 200GbE / 昇腾 HCCS+RoCE", 22.0, 0.76, "RoCE v2 + HCCL/NCCL · 推荐机内 TP + 跨机 PP/DP/PD 分离");
    public static readonly InterconnectOption Roce100 = new("roce100", "RoCE v2 100GbE", 10.5, 0.65, "100G RoCE v2 · 仅推荐跨机 PP 或多副本，避免跨机 TP");
    public static readonly InterconnectOption Eth25 = new("eth25", "普通以太网 25GbE TCP", 2.5, 0.42, "TCP/IP Socket · 严禁跨机 TP，仅建议多机独立副本负载均衡");

    public static readonly IReadOnlyList<InterconnectOption> All =
    [
        IbXdr800, IbNdr400, Roce400, Roce200, Roce100, Eth25
    ];
}

public sealed record WorkloadScenarioOption(
    string Id,
    string Name,
    int? Context,
    int? Input,
    int? Output,
    string Description)
{
    public static readonly WorkloadScenarioOption QaChat = new("qaChat", "智能问答 / 对话", 16384, 1024, 512, "16K 上下文 · 1K 输入 / 0.5K 输出");
    public static readonly WorkloadScenarioOption RagDify = new("ragDify", "RAG / Dify 工作流", 32768, 8192, 1024, "32K 上下文 · 8K 检索上下文输入 / 1K 输出");
    public static readonly WorkloadScenarioOption CodingAgent = new("codingAgent", "编程 Agent", 131072, 32768, 4096, "128K 上下文 · 32K 代码仓输入 / 4K 代码生成");
    public static readonly WorkloadScenarioOption LongDoc = new("longDoc", "长文档 / 合同分析", 131072, 65536, 2048, "128K 上下文 · 64K 文档输入 / 2K 摘要输出");
    public static readonly WorkloadScenarioOption DeepThinking = new("deepThinking", "深度思考推理", 65536, 4096, 8192, "64K 上下文 · 4K 提问 / 8K 思维链长输出");
    public static readonly WorkloadScenarioOption UltraLongAgent = new("ultraLongAgent", "超长多轮 Agent", 524288, 131072, 4096, "512K 上下文 · 128K 多轮轨迹 / 4K 输出");
    public static readonly WorkloadScenarioOption Custom = new("custom", "自定义参数", null, null, null, "自定义上下文与输入输出长度");

    public static readonly IReadOnlyList<WorkloadScenarioOption> Presets =
    [
        QaChat, RagDify, CodingAgent, LongDoc, DeepThinking, UltraLongAgent
    ];
}

public sealed class LLMModelSpec
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("family")] public string Family { get; set; } = "";
    [JsonPropertyName("totalParamsB")] public double TotalParamsB { get; set; }
    [JsonPropertyName("activePrefillParamsB")] public double ActivePrefillParamsB { get; set; }
    [JsonPropertyName("activeDecodeParamsB")] public double ActiveDecodeParamsB { get; set; }
    [JsonPropertyName("isMoE")] public bool IsMoE { get; set; }
    [JsonPropertyName("numLayers")] public int NumLayers { get; set; }
    [JsonPropertyName("hiddenSize")] public int HiddenSize { get; set; }
    [JsonPropertyName("numKVHeads")] public int NumKVHeads { get; set; }
    [JsonPropertyName("headDim")] public int HeadDim { get; set; }
    [JsonPropertyName("maxContextTokens")] public int MaxContextTokens { get; set; }
    [JsonPropertyName("attentionType")] public string AttentionType { get; set; } = "GQA (Grouped-Query Attention)";
    [JsonPropertyName("compressedKVBytesPerTokenFP16")] public double? CompressedKVBytesPerTokenFP16 { get; set; }
    [JsonPropertyName("verifiedCheckpointGiB")] public Dictionary<string, double> VerifiedCheckpointGiB { get; set; } = new();
    [JsonPropertyName("supportsSpeculativeDecoding")] public bool SupportsSpeculativeDecoding { get; set; }
    [JsonPropertyName("nativeQuantNote")] public string NativeQuantNote { get; set; } = "";
    [JsonPropertyName("sourceURL")] public string SourceURL { get; set; } = "";
    [JsonPropertyName("preferredQuant")] public string? PreferredQuant { get; set; }

    [JsonIgnore]
    public double BaseKVBytesPerTokenFP16 =>
        CompressedKVBytesPerTokenFP16 ?? (2.0 * NumLayers * NumKVHeads * HeadDim * 2.0);

    [JsonIgnore]
    public string ArchitectureSummary
    {
        get
        {
            if (IsMoE)
            {
                if (Math.Abs(ActivePrefillParamsB - ActiveDecodeParamsB) > 0.1)
                {
                    return $"MoE · 总参 {FormatB(TotalParamsB)} · 激活 {FormatB(ActivePrefillParamsB)}(P)/{FormatB(ActiveDecodeParamsB)}(D)";
                }
                return $"MoE · 总参 {FormatB(TotalParamsB)} · 激活 {FormatB(ActiveDecodeParamsB)}";
            }
            return $"Dense · {FormatB(TotalParamsB)}";
        }
    }

    public override string ToString() => Name;

    private static string FormatB(double val)
    {
        if (val >= 1000) return $"{val / 1000.0:F1}T";
        if (Math.Abs(val - Math.Floor(val)) < 1e-6) return $"{val:F0}B";
        return $"{val:F1}B";
    }
}

public sealed class GPUCardSpec
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("vendor")] public string Vendor { get; set; } = "";
    [JsonPropertyName("vramGB")] public double VramGB { get; set; }
    [JsonPropertyName("memoryType")] public string MemoryType { get; set; } = "";
    [JsonPropertyName("memoryBandwidthGBs")] public double MemoryBandwidthGBs { get; set; }
    [JsonPropertyName("fp16TFLOPS")] public double Fp16TFLOPS { get; set; }
    [JsonPropertyName("fp8OrInt8TOPS")] public double Fp8OrInt8TOPS { get; set; }
    [JsonPropertyName("supportsNativeFP8")] public bool SupportsNativeFP8 { get; set; }
    [JsonPropertyName("supportsNativeFP4")] public bool SupportsNativeFP4 { get; set; }
    [JsonPropertyName("intraNodeInterconnect")] public string IntraNodeInterconnect { get; set; } = "";
    [JsonPropertyName("intraNodeBandwidthGBs")] public double IntraNodeBandwidthGBs { get; set; }
    [JsonPropertyName("tdpWatts")] public int TdpWatts { get; set; }
    [JsonPropertyName("defaultCardsPerNode")] public int DefaultCardsPerNode { get; set; }
    [JsonPropertyName("decodeBandwidthEfficiency")] public double DecodeBandwidthEfficiency { get; set; }
    [JsonPropertyName("prefillMFU")] public double PrefillMFU { get; set; }
    [JsonPropertyName("isDualDiePackage")] public bool IsDualDiePackage { get; set; }
    [JsonPropertyName("defaultReferencePriceWanRMB")] public double DefaultReferencePriceWanRMB { get; set; }
    [JsonPropertyName("officialPriceLabel")] public string OfficialPriceLabel { get; set; } = "无官方资料";
    [JsonPropertyName("sourceURL")] public string SourceURL { get; set; } = "";
    [JsonPropertyName("notes")] public string Notes { get; set; } = "";

    public override string ToString() => Name;
}

public sealed class BenchmarkDataPoint
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("concurrencyLabel")] public string ConcurrencyLabel { get; set; } = "";
    [JsonPropertyName("inputOutputLabel")] public string InputOutputLabel { get; set; } = "";
    [JsonPropertyName("contextLabel")] public string ContextLabel { get; set; } = "";
    [JsonPropertyName("ttftLabel")] public string TtftLabel { get; set; } = "";
    [JsonPropertyName("tpotOrItlLabel")] public string TpotOrItlLabel { get; set; } = "";
    [JsonPropertyName("throughputLabel")] public string ThroughputLabel { get; set; } = "";
}

public sealed class PublicBenchmarkCard
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("title")] public string Title { get; set; } = "";
    [JsonPropertyName("subtitle")] public string Subtitle { get; set; } = "";
    [JsonPropertyName("modelName")] public string ModelName { get; set; } = "";
    [JsonPropertyName("gpuName")] public string GpuName { get; set; } = "";
    [JsonPropertyName("serverConfig")] public string ServerConfig { get; set; } = "";
    [JsonPropertyName("totalVRAMLabel")] public string TotalVRAMLabel { get; set; } = "";
    [JsonPropertyName("quantizationAndEngine")] public string QuantizationAndEngine { get; set; } = "";
    [JsonPropertyName("isMeasured")] public bool IsMeasured { get; set; }
    [JsonPropertyName("badgeText")] public string BadgeText { get; set; } = "";
    [JsonPropertyName("summaryHighlight")] public string SummaryHighlight { get; set; } = "";
    [JsonPropertyName("dataPoints")] public List<BenchmarkDataPoint> DataPoints { get; set; } = new();
    [JsonPropertyName("caveatNote")] public string CaveatNote { get; set; } = "";
    [JsonPropertyName("sourceTitle")] public string SourceTitle { get; set; } = "";
    [JsonPropertyName("sourceURL")] public string SourceURL { get; set; } = "";
    [JsonPropertyName("linkedModelID")] public string LinkedModelID { get; set; } = "";
    [JsonPropertyName("linkedGPUID")] public string LinkedGPUID { get; set; } = "";
    [JsonPropertyName("linkedQuant")] public string LinkedQuant { get; set; } = "";
    [JsonPropertyName("linkedCardsPerNode")] public int LinkedCardsPerNode { get; set; }
    [JsonPropertyName("linkedConcurrency")] public int LinkedConcurrency { get; set; }
    [JsonPropertyName("linkedContext")] public int LinkedContext { get; set; }
}

public sealed class CatalogBundle
{
    [JsonPropertyName("models")] public List<LLMModelSpec> Models { get; set; } = new();
    [JsonPropertyName("gpus")] public List<GPUCardSpec> Gpus { get; set; } = new();
    [JsonPropertyName("benchmarks")] public List<PublicBenchmarkCard> Benchmarks { get; set; } = new();
}

public sealed class ComputeInput
{
    public required LLMModelSpec Model { get; set; }
    public required QuantizationOption Quantization { get; set; }
    public required KVCachePrecisionOption KvPrecision { get; set; }
    public required GPUCardSpec Gpu { get; set; }
    public int Concurrency { get; set; } = 8;
    public int ContextLength { get; set; } = 65536;
    public int InputTokens { get; set; } = 4096;
    public int OutputTokens { get; set; } = 1024;
    public bool ReserveFullContextKV { get; set; } = false;
    public int CardsPerNode { get; set; } = 8;
    public DeploymentMode DeploymentMode { get; set; } = DeploymentMode.SingleNode;
    public required InterconnectOption Interconnect { get; set; }
    public int TargetReplicas { get; set; } = 2;
    public double GpuMemoryUtilization { get; set; } = 0.88;

    public bool EnableSpeculativeDecoding { get; set; } = false;
    public double SpeculativeSpeedup { get; set; } = 2.2;

    public double CardUnitPriceWanRMB { get; set; } = 9.5;
    public double ServerBasePriceWanRMB { get; set; } = 12.0;
    public double DepreciationYears { get; set; } = 3.0;
    public double ElectricityPricePerKWh { get; set; } = 0.85;
    public double Pue { get; set; } = 1.35;
    public double AvgLoadRatio { get; set; } = 0.65;
    public double DailyHours { get; set; } = 24.0;
}

public sealed record FormulaStep(
    string Title,
    string Formula,
    string Substituted,
    string Result);

public sealed class CalculationResult
{
    public double WeightMemoryGB { get; init; }
    public bool WeightIsVerifiedIndex { get; init; }
    public double KvCacheMemoryGB { get; init; }
    public int KvReplicationFactor { get; init; }
    public int EffectiveTP { get; init; }
    public int EffectiveSeqLen { get; init; }
    public double ActivationAndOverheadGB { get; init; }
    public double TotalRequiredVRAMGB { get; init; }

    public int CardsPerNode { get; init; }
    public int MinCardsByVRAM { get; init; }
    public int RecommendedCardsPerInstance { get; init; }
    public int ReplicaCount { get; init; }
    public int TotalCards { get; init; }
    public int TotalNodes { get; init; }
    public double TotalAvailableVRAMGB { get; init; }
    public double BudgetAvailableVRAMGB { get; init; }
    public double BudgetRemainingVRAMGB { get; init; }
    public double PhysicalRemainingVRAMGB { get; init; }
    public double PeakPerCardVRAMGB { get; init; }
    public double UsablePerCardVRAMGB { get; init; }
    public bool IsTightBudget { get; init; }
    public bool HasNativeHardwareSupport { get; init; }
    public double VramUtilizationPercent { get; init; }
    public bool FitsInSingleNode { get; init; }
    public string TopologyRecommendation { get; init; } = "";

    public double EstimatedPrefillTokPerSec { get; init; }
    public double EstimatedTTFTms { get; init; }
    public double EstimatedDecodePerUserTokPerSec { get; init; }
    public double EstimatedTPOTms { get; init; }
    public double EstimatedSystemOutputTokPerSec { get; init; }
    public string BottleneckDescription { get; init; } = "";
    public string ExecutionPathNote { get; init; } = "";

    public List<string> Warnings { get; init; } = new();
    public List<FormulaStep> FormulaSteps { get; init; } = new();

    public double GpuPeakPowerKW { get; init; }
    public double TotalITPowerKW { get; init; }
    public double FacilityPowerKW { get; init; }
    public double MonthlyElectricityRMB { get; init; }
    public double AnnualElectricityRMB { get; init; }
    public double HardwareCapexWanRMB { get; init; }
    public double MonthlyDepreciationWanRMB { get; init; }
    public double MonthlyTotalTCOWanRMB { get; init; }
    public double CostPerMillionOutputTokensRMB { get; init; }
}
