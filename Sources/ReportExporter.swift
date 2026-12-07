import Foundation
import AppKit
import UniformTypeIdentifiers

struct ReportExporter {

    static func generateMarkdown(input: ComputeInput, result: CalculationResult) -> String {
        let df = DateFormatter()
        df.dateFormat = "yyyy-MM-dd HH:mm:ss"
        let nowStr = df.string(from: Date())

        var md = """
        # LLM 算力与成本选型评估报告

        > 生成时间：\(nowStr)  |  工具：LLM 算力计算 (macOS)

        ## 1. 核心评估结论

        | 评估项 | 结论 |
        | --- | --- |
        | 部署模型 | \(input.model.name) (\(input.model.architectureSummary)) |
        | 量化与 KV 精度 | \(input.quantization.rawValue) / KV: \(input.kvPrecision.rawValue) |
        | 选定算力卡 | \(input.gpu.name) (\(Int(input.gpu.vramGB)) GB \(input.gpu.memoryType), \(Int(input.gpu.memoryBandwidthGBs)) GB/s) |
        | 部署模式 | \(input.deploymentMode.rawValue)（单台 \(input.cardsPerNode) 卡槽） |
        | 推荐总卡数 / 服务器 | **\(result.totalCards) 张卡** / **\(result.totalNodes) 台服务器**（\(result.replicaCount) 副本） |
        | 推荐并行拓扑 | \(result.topologyRecommendation)（最终 TP=\(result.effectiveTP) · KV \(result.kvReplicationFactor)x 副本） |
        | 单实例显存需求 | \(String(format: "%.2f GiB", result.totalRequiredVRAMGB)) / 物理 \(String(format: "%.0f GiB", result.totalAvailableVRAMGB))（\(Int(input.gpuMemoryUtilization * 100))% 预算内余量 \(String(format: "%.2f GiB", result.budgetRemainingVRAMGB)) · 物理余量 \(String(format: "%.2f GiB", max(0, result.physicalRemainingVRAMGB)))） |
        | 预估 TTFT / TPOT | TTFT \(formatMs(result.estimatedTTFTms)) · TPOT \(String(format: "%.1f ms", result.estimatedTPOTms))（单路 \(String(format: "%.1f tok/s", result.estimatedDecodePerUserTokPerSec))） |
        | 预估系统总输出吞吐 | **\(String(format: "%.0f tok/s", result.estimatedSystemOutputTokPerSec))**（\(input.concurrency) 并发） |
        | 硬件总投入 / 月度 TCO | **\(String(format: "%.1f 万元", result.hardwareCapexWanRMB))** / **\(String(format: "%.2f 万元/月", result.monthlyTotalTCOWanRMB))** |
        | 百万输出 Token 估算成本 | **¥\(String(format: "%.2f", result.costPerMillionOutputTokensRMB)) / 1M Output Tokens** |

        ## 2. 业务负载与硬件参数

        - **并发访问数**：\(input.concurrency) 路
        - **上下文窗口上限**：\(input.contextLength) tokens（KV 预留策略：\(input.reserveFullContextKV ? "按满上下文预留" : "按输入+输出估算")）
        - **平均输入 / 输出长度**：\(input.inputTokens) / \(input.outputTokens) tokens
        - **单卡显存利用率上限**：\(Int(input.gpuMemoryUtilization * 100))%
        - **机内互联**：\(input.gpu.intraNodeInterconnect)
        \(input.deploymentMode == .multiNodeDistributed ? "- **跨机互联网络**：\(input.interconnect.rawValue)（\(input.interconnect.protocolSummary)）\n" : "")

        ## 3. 单实例显存拆解（统一二进制 GiB）

        | 显存组成部分 | 占用 (GiB) | 占比 |
        | --- | ---: | ---: |
        | 模型权重 (Weights) | \(String(format: "%.2f", result.weightMemoryGB)) | \(String(format: "%.1f%%", result.weightMemoryGB / max(0.01, result.totalRequiredVRAMGB) * 100)) |
        | KV Cache | \(String(format: "%.2f", result.kvCacheMemoryGB)) | \(String(format: "%.1f%%", result.kvCacheMemoryGB / max(0.01, result.totalRequiredVRAMGB) * 100)) |
        | 激活值与框架/Graph 开销 | \(String(format: "%.2f", result.activationAndOverheadGB)) | \(String(format: "%.1f%%", result.activationAndOverheadGB / max(0.01, result.totalRequiredVRAMGB) * 100)) |
        | **单实例总需求** | **\(String(format: "%.2f", result.totalRequiredVRAMGB))** | **100.0%** |

        ## 4. 功耗、电费与 TCO 成本测算

        - **测算假设**：单卡参考价 \(String(format: "%.1f", input.cardUnitPriceWanRMB)) 万元、服务器底座 \(String(format: "%.1f", input.serverBasePriceWanRMB)) 万元/台、折旧 \(String(format: "%.0f", input.depreciationYears)) 年、电价 ¥\(String(format: "%.2f", input.electricityPricePerKWh))/度、机房 PUE \(String(format: "%.2f", input.pue))、日运行 \(String(format: "%.0f", input.dailyHours)) 小时、平均负载率 \(Int(input.avgLoadRatio * 100))%。
        - **GPU 峰值功耗**：\(String(format: "%.2f kW", result.gpuPeakPowerKW))（IT 设备总峰值 \(String(format: "%.2f kW", result.totalITPowerKW))）
        - **机房总供电需求（含 PUE）**：\(String(format: "%.2f kW", result.facilityPowerKW))
        - **预估月度 / 年度电费**：¥\(String(format: "%.0f", result.monthlyElectricityRMB)) / 月（¥\(String(format: "%.0f", result.annualElectricityRMB)) / 年）
        - **硬件采购总投入 (CapEx)**：\(String(format: "%.1f 万元", result.hardwareCapexWanRMB))（月度折旧 \(String(format: "%.2f 万元/月", result.monthlyDepreciationWanRMB))）
        - **月度综合 TCO**：\(String(format: "%.2f 万元/月", result.monthlyTotalTCOWanRMB))
        - **百万输出 Token 单位成本**：¥\(String(format: "%.2f", result.costPerMillionOutputTokensRMB)) / 1M Output Tokens

        ## 5. 瓶颈诊断与风险提示

        - **主要瓶颈**：\(result.bottleneckDescription)
        """

        if !result.warnings.isEmpty {
            md += "\n\n### 兼容性与风险提示\n"
            for w in result.warnings {
                md += "- \(w)\n"
            }
        }

        md += "\n\n## 6. 具体算法与公式代入过程\n\n"
        for step in result.formulaSteps {
            md += "### \(step.title)\n- **公式**：`\(step.formula)`\n- **代入**：`\(step.substituted)`\n- **结果**：**\(step.result)**\n\n"
        }

        md += "---\n*参考资料：模型规格 [\(input.model.sourceURL)](\(input.model.sourceURL)) · 显卡规格 [\(input.gpu.sourceURL)](\(input.gpu.sourceURL))*\n"
        return md
    }

    static func generateCSV(input: ComputeInput, result: CalculationResult) -> String {
        let rows: [(String, String, String)] = [
            ("模型名称", input.model.name, input.model.architectureSummary),
            ("量化格式", input.quantization.rawValue, "\(input.quantization.bytesPerParam) Bytes/param"),
            ("KV Cache 精度", input.kvPrecision.rawValue, ""),
            ("算力卡型号", input.gpu.name, "\(Int(input.gpu.vramGB))GB \(input.gpu.memoryType) / \(Int(input.gpu.memoryBandwidthGBs)) GB/s"),
            ("部署模式", input.deploymentMode.rawValue, "单台 \(input.cardsPerNode) 卡槽"),
            ("并发数", "\(input.concurrency)", "路"),
            ("上下文上限", "\(input.contextLength)", "tokens"),
            ("平均输入/输出", "\(input.inputTokens) / \(input.outputTokens)", "tokens"),
            ("推荐总卡数", "\(result.totalCards)", "张（单实例最低 \(result.minCardsByVRAM) 卡）"),
            ("服务器台数", "\(result.totalNodes)", "台（\(result.replicaCount) 副本）"),
            ("推荐拓扑", result.topologyRecommendation, ""),
            ("模型权重显存(GiB)", String(format: "%.2f", result.weightMemoryGB), result.weightIsVerifiedIndex ? "已核验官方真实权重" : "参数估算"),
            ("KV Cache 显存(GiB)", String(format: "%.2f", result.kvCacheMemoryGB), result.kvReplicationFactor > 1 ? "TP \(result.kvReplicationFactor)x 副本" : ""),
            ("激活与框架开销(GiB)", String(format: "%.2f", result.activationAndOverheadGB), ""),
            ("单实例总显存需求(GiB)", String(format: "%.2f", result.totalRequiredVRAMGB), String(format: "利用率 %.1f%%", result.vramUtilizationPercent)),
            ("预估 Prefill 速率(tok/s)", String(format: "%.0f", result.estimatedPrefillTokPerSec), ""),
            ("预估 TTFT(ms)", String(format: "%.1f", result.estimatedTTFTms), ""),
            ("预估 TPOT(ms)", String(format: "%.2f", result.estimatedTPOTms), String(format: "单路 %.1f tok/s", result.estimatedDecodePerUserTokPerSec)),
            ("预估系统总输出吞吐(tok/s)", String(format: "%.1f", result.estimatedSystemOutputTokPerSec), ""),
            ("GPU 峰值功耗(kW)", String(format: "%.2f", result.gpuPeakPowerKW), "单卡 TDP \(input.gpu.tdpWatts)W"),
            ("机房总供电需求含PUE(kW)", String(format: "%.2f", result.facilityPowerKW), "PUE \(String(format: "%.2f", input.pue))"),
            ("预估月度电费(元)", String(format: "%.0f", result.monthlyElectricityRMB), "电价 ¥\(String(format: "%.2f", input.electricityPricePerKWh))/kWh"),
            ("预估年度电费(元)", String(format: "%.0f", result.annualElectricityRMB), ""),
            ("硬件采购总投入(万元)", String(format: "%.2f", result.hardwareCapexWanRMB), "单卡 \(String(format: "%.1f", input.cardUnitPriceWanRMB))万 + 底座 \(String(format: "%.1f", input.serverBasePriceWanRMB))万/台"),
            ("月度折旧(万元/月)", String(format: "%.2f", result.monthlyDepreciationWanRMB), "折旧 \(String(format: "%.0f", input.depreciationYears)) 年"),
            ("月度综合 TCO(万元/月)", String(format: "%.2f", result.monthlyTotalTCOWanRMB), ""),
            ("百万输出Token成本(元)", String(format: "%.2f", result.costPerMillionOutputTokensRMB), "平均负载率 \(Int(input.avgLoadRatio * 100))%"),
            ("主要瓶颈诊断", result.bottleneckDescription, "")
        ]

        // 添加 UTF-8 BOM 以确保 macOS/Windows Excel 直接打开中文不乱码
        var csv = "\u{FEFF}评估维度,数值/结论,说明\n"
        for (k, v, n) in rows {
            csv += "\(escapeCSV(k)),\(escapeCSV(v)),\(escapeCSV(n))\n"
        }
        return csv
    }

    @MainActor
    static func saveFile(content: String, suggestedName: String, fileExtension: String) -> URL? {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedName
        panel.canCreateDirectories = true
        if fileExtension == "md" {
            panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText]
        } else if fileExtension == "csv" {
            panel.allowedContentTypes = [.commaSeparatedText]
        }
        if panel.runModal() == .OK, let url = panel.url {
            do {
                try content.write(to: url, atomically: true, encoding: .utf8)
                return url
            } catch {
                return nil
            }
        }
        return nil
    }

    private static func escapeCSV(_ s: String) -> String {
        if s.contains(",") || s.contains("\"") || s.contains("\n") {
            return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return s
    }

    private static func formatMs(_ ms: Double) -> String {
        if ms >= 1000 { return String(format: "%.2f s", ms / 1000.0) }
        return String(format: "%.0f ms", ms)
    }
}
