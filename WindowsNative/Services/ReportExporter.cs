using System.Text;
using LLMComputeCalculator.Models;

namespace LLMComputeCalculator.Services;

public static class ReportExporter
{
    public static string GenerateMarkdown(ComputeInput input, CalculationResult result)
    {
        var nowStr = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
        var sb = new StringBuilder();
        var totalReq = Math.Max(0.01, result.TotalRequiredVRAMGB);

        sb.AppendLine("# LLM 算力与成本选型评估报告");
        sb.AppendLine();
        sb.AppendLine($"> 生成时间：{nowStr}  |  工具：LLM 算力计算 (Windows 原生桌面版)");
        sb.AppendLine();
        sb.AppendLine("## 1. 核心评估结论");
        sb.AppendLine();
        sb.AppendLine("| 评估项 | 结论 |");
        sb.AppendLine("| --- | --- |");
        sb.AppendLine($"| 部署模型 | {input.Model.Name} ({input.Model.ArchitectureSummary}) |");
        sb.AppendLine($"| 量化与 KV 精度 | {input.Quantization.DisplayName} / KV: {input.KvPrecision.DisplayName} |");
        sb.AppendLine($"| 选定算力卡 | {input.Gpu.Name} ({(int)input.Gpu.VramGB} GB {input.Gpu.MemoryType}, {(int)input.Gpu.MemoryBandwidthGBs} GB/s) |");
        sb.AppendLine($"| 部署模式 | {input.DeploymentMode.ToDisplayName()}（单台 {input.CardsPerNode} 卡槽） |");
        sb.AppendLine($"| 推荐总卡数 / 服务器 | **{result.TotalCards} 张卡** / **{result.TotalNodes} 台服务器**（{result.ReplicaCount} 副本） |");
        sb.AppendLine($"| 推荐并行拓扑 | {result.TopologyRecommendation}（最终 TP={result.EffectiveTP} · KV {result.KvReplicationFactor}x 副本） |");
        sb.AppendLine($"| 单实例显存需求 | {result.TotalRequiredVRAMGB:F2} GiB / 物理 {result.TotalAvailableVRAMGB:F0} GiB（{(int)(input.GpuMemoryUtilization * 100)}% 预算内余量 {result.BudgetRemainingVRAMGB:F2} GiB · 物理余量 {Math.Max(0, result.PhysicalRemainingVRAMGB):F2} GiB） |");
        sb.AppendLine($"| 预估 TTFT / TPOT | TTFT {FormatMs(result.EstimatedTTFTms)} · TPOT {result.EstimatedTPOTms:F1} ms（单路 {result.EstimatedDecodePerUserTokPerSec:F1} tok/s） |");
        sb.AppendLine($"| 预估系统总输出吞吐 | **{result.EstimatedSystemOutputTokPerSec:F0} tok/s**（{input.Concurrency} 并发） |");
        sb.AppendLine($"| 硬件总投入 / 月度 TCO | **{result.HardwareCapexWanRMB:F1} 万元** / **{result.MonthlyTotalTCOWanRMB:F2} 万元/月** |");
        sb.AppendLine($"| 百万输出 Token 估算成本 | **¥{result.CostPerMillionOutputTokensRMB:F2} / 1M Output Tokens** |");
        sb.AppendLine();

        sb.AppendLine("## 2. 业务负载与硬件参数");
        sb.AppendLine();
        sb.AppendLine($"- **并发访问数**：{input.Concurrency} 路");
        sb.AppendLine($"- **上下文窗口上限**：{input.ContextLength} tokens（KV 预留策略：{(input.ReserveFullContextKV ? "按满上下文预留" : "按输入+输出估算")}）");
        sb.AppendLine($"- **平均输入 / 输出长度**：{input.InputTokens} / {input.OutputTokens} tokens");
        sb.AppendLine($"- **单卡显存利用率上限**：{(int)(input.GpuMemoryUtilization * 100)}%");
        sb.AppendLine($"- **机内互联**：{input.Gpu.IntraNodeInterconnect}");
        if (input.DeploymentMode == DeploymentMode.MultiNodeDistributed)
        {
            sb.AppendLine($"- **跨机互联网络**：{input.Interconnect.DisplayName}（{input.Interconnect.ProtocolSummary}）");
        }
        sb.AppendLine();

        sb.AppendLine("## 3. 单实例显存拆解（统一二进制 GiB）");
        sb.AppendLine();
        sb.AppendLine("| 显存组成部分 | 占用 (GiB) | 占比 |");
        sb.AppendLine("| --- | ---: | ---: |");
        sb.AppendLine($"| 模型权重 (Weights) | {result.WeightMemoryGB:F2} | {result.WeightMemoryGB / totalReq * 100:F1}% |");
        sb.AppendLine($"| KV Cache | {result.KvCacheMemoryGB:F2} | {result.KvCacheMemoryGB / totalReq * 100:F1}% |");
        sb.AppendLine($"| 激活值与框架/Graph 开销 | {result.ActivationAndOverheadGB:F2} | {result.ActivationAndOverheadGB / totalReq * 100:F1}% |");
        sb.AppendLine($"| **单实例总需求** | **{result.TotalRequiredVRAMGB:F2}** | **100.0%** |");
        sb.AppendLine();

        sb.AppendLine("## 4. 功耗、电费与 TCO 成本测算");
        sb.AppendLine();
        sb.AppendLine($"- **测算假设**：单卡参考价 {input.CardUnitPriceWanRMB:F1} 万元、服务器底座 {input.ServerBasePriceWanRMB:F1} 万元/台、折旧 {input.DepreciationYears:F0} 年、电价 ¥{input.ElectricityPricePerKWh:F2}/度、机房 PUE {input.Pue:F2}、日运行 {input.DailyHours:F0} 小时、平均负载率 {(int)(input.AvgLoadRatio * 100)}%。");
        sb.AppendLine($"- **GPU 峰值功耗**：{result.GpuPeakPowerKW:F2} kW（IT 设备总峰值 {result.TotalITPowerKW:F2} kW）");
        sb.AppendLine($"- **机房总供电需求（含 PUE）**：{result.FacilityPowerKW:F2} kW");
        sb.AppendLine($"- **预估月度 / 年度电费**：¥{result.MonthlyElectricityRMB:F0} / 月（¥{result.AnnualElectricityRMB:F0} / 年）");
        sb.AppendLine($"- **硬件采购总投入 (CapEx)**：{result.HardwareCapexWanRMB:F1} 万元（月度折旧 {result.MonthlyDepreciationWanRMB:F2} 万元/月）");
        sb.AppendLine($"- **月度综合 TCO**：{result.MonthlyTotalTCOWanRMB:F2} 万元/月");
        sb.AppendLine($"- **百万输出 Token 单位成本**：¥{result.CostPerMillionOutputTokensRMB:F2} / 1M Output Tokens");
        sb.AppendLine();

        sb.AppendLine("## 5. 瓶颈诊断与风险提示");
        sb.AppendLine();
        sb.AppendLine($"- **主要瓶颈**：{result.BottleneckDescription}");

        if (result.Warnings.Count > 0)
        {
            sb.AppendLine();
            sb.AppendLine("### 兼容性与风险提示");
            foreach (var w in result.Warnings)
            {
                sb.AppendLine($"- {w}");
            }
        }

        sb.AppendLine();
        sb.AppendLine("## 6. 具体算法与公式代入过程");
        sb.AppendLine();
        foreach (var step in result.FormulaSteps)
        {
            sb.AppendLine($"### {step.Title}");
            sb.AppendLine($"- **公式**：`{step.Formula}`");
            sb.AppendLine($"- **代入**：`{step.Substituted}`");
            sb.AppendLine($"- **结果**：**{step.Result}**");
            sb.AppendLine();
        }

        sb.AppendLine("---");
        sb.AppendLine($"*参考资料：模型规格 [{input.Model.SourceURL}]({input.Model.SourceURL}) · 显卡规格 [{input.Gpu.SourceURL}]({input.Gpu.SourceURL})*");
        return sb.ToString();
    }

    public static string GenerateCSV(ComputeInput input, CalculationResult result)
    {
        var rows = new (string K, string V, string N)[]
        {
            ("模型名称", input.Model.Name, input.Model.ArchitectureSummary),
            ("量化格式", input.Quantization.DisplayName, $"{input.Quantization.BytesPerParam} Bytes/param"),
            ("KV Cache 精度", input.KvPrecision.DisplayName, ""),
            ("算力卡型号", input.Gpu.Name, $"{(int)input.Gpu.VramGB}GB {input.Gpu.MemoryType} / {(int)input.Gpu.MemoryBandwidthGBs} GB/s"),
            ("部署模式", input.DeploymentMode.ToDisplayName(), $"单台 {input.CardsPerNode} 卡槽"),
            ("并发数", $"{input.Concurrency}", "路"),
            ("上下文上限", $"{input.ContextLength}", "tokens"),
            ("平均输入/输出", $"{input.InputTokens} / {input.OutputTokens}", "tokens"),
            ("推荐总卡数", $"{result.TotalCards}", $"张（单实例最低 {result.MinCardsByVRAM} 卡）"),
            ("服务器台数", $"{result.TotalNodes}", $"台（{result.ReplicaCount} 副本）"),
            ("推荐拓扑", result.TopologyRecommendation, ""),
            ("模型权重显存(GiB)", $"{result.WeightMemoryGB:F2}", result.WeightIsVerifiedIndex ? "已核验官方真实权重" : "参数估算"),
            ("KV Cache 显存(GiB)", $"{result.KvCacheMemoryGB:F2}", result.KvReplicationFactor > 1 ? $"TP {result.KvReplicationFactor}x 副本" : ""),
            ("激活与框架开销(GiB)", $"{result.ActivationAndOverheadGB:F2}", ""),
            ("单实例总显存需求(GiB)", $"{result.TotalRequiredVRAMGB:F2}", $"利用率 {result.VramUtilizationPercent:F1}%"),
            ("预估 Prefill 速率(tok/s)", $"{result.EstimatedPrefillTokPerSec:F0}", ""),
            ("预估 TTFT(ms)", $"{result.EstimatedTTFTms:F1}", ""),
            ("预估 TPOT(ms)", $"{result.EstimatedTPOTms:F2}", $"单路 {result.EstimatedDecodePerUserTokPerSec:F1} tok/s"),
            ("预估系统总输出吞吐(tok/s)", $"{result.EstimatedSystemOutputTokPerSec:F1}", ""),
            ("GPU 峰值功耗(kW)", $"{result.GpuPeakPowerKW:F2}", $"单卡 TDP {input.Gpu.TdpWatts}W"),
            ("机房总供电需求含PUE(kW)", $"{result.FacilityPowerKW:F2}", $"PUE {input.Pue:F2}"),
            ("预估月度电费(元)", $"{result.MonthlyElectricityRMB:F0}", $"电价 ¥{input.ElectricityPricePerKWh:F2}/kWh"),
            ("预估年度电费(元)", $"{result.AnnualElectricityRMB:F0}", ""),
            ("硬件采购总投入(万元)", $"{result.HardwareCapexWanRMB:F2}", $"单卡 {input.CardUnitPriceWanRMB:F1}万 + 底座 {input.ServerBasePriceWanRMB:F1}万/台"),
            ("月度折旧(万元/月)", $"{result.MonthlyDepreciationWanRMB:F2}", $"折旧 {input.DepreciationYears:F0} 年"),
            ("月度综合 TCO(万元/月)", $"{result.MonthlyTotalTCOWanRMB:F2}", ""),
            ("百万输出Token成本(元)", $"{result.CostPerMillionOutputTokensRMB:F2}", $"平均负载率 {(int)(input.AvgLoadRatio * 100)}%"),
            ("主要瓶颈诊断", result.BottleneckDescription, "")
        };

        var sb = new StringBuilder();
        sb.Append('\uFEFF'); // UTF-8 BOM for Windows Excel
        sb.AppendLine("评估维度,数值/结论,说明");
        foreach (var (k, v, n) in rows)
        {
            sb.AppendLine($"{EscapeCsv(k)},{EscapeCsv(v)},{EscapeCsv(n)}");
        }
        return sb.ToString();
    }

    private static string EscapeCsv(string s)
    {
        if (s.Contains(',') || s.Contains('"') || s.Contains('\n'))
        {
            return "\"" + s.Replace("\"", "\"\"") + "\"";
        }
        return s;
    }

    public static string FormatMs(double ms)
    {
        if (ms >= 1000) return $"{ms / 1000.0:F2} s";
        return $"{ms:F0} ms";
    }
}
