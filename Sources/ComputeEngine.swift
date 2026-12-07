import Foundation

struct ComputeInput {
    var model: LLMModelSpec
    var quantization: QuantizationType
    var kvPrecision: KVCachePrecision
    var gpu: GPUCardSpec
    var concurrency: Int
    var contextLength: Int
    var inputTokens: Int
    var outputTokens: Int
    var reserveFullContextKV: Bool
    var cardsPerNode: Int
    var deploymentMode: DeploymentMode
    var interconnect: InterconnectNetwork
    var targetReplicas: Int
    var gpuMemoryUtilization: Double

    // 投机解码 (DSpark / MTP) 选项
    var enableSpeculativeDecoding: Bool = false
    var speculativeSpeedup: Double = 2.2

    // 功耗与成本 TCO 参数
    var cardUnitPriceWanRMB: Double = 9.5
    var serverBasePriceWanRMB: Double = 12.0
    var depreciationYears: Double = 3.0
    var electricityPricePerKWh: Double = 0.85
    var pue: Double = 1.35
    var avgLoadRatio: Double = 0.65
    var dailyHours: Double = 24.0
}

struct ComputeEngine {

    /// 10^9 Bytes / 1024^3 Bytes = 0.9313225746 GiB per decimal GB
    private static let decimalBillionToGiB = 1_000_000_000.0 / 1_073_741_824.0

    static func calculate(_ input: ComputeInput) -> CalculationResult {
        let model = input.model
        let quant = input.quantization
        let gpu = input.gpu
        let cTotal = max(1, input.concurrency)
        let cardsPerNode = max(1, input.cardsPerNode)
        let memUtil = min(0.95, max(0.65, input.gpuMemoryUtilization))

        var warnings: [String] = []
        var steps: [FormulaStep] = []

        // 0. 硬件与量化兼容性检查
        let missingFP8 = quant.requiresFP8Hardware && !gpu.supportsNativeFP8
        let missingFP4 = quant.requiresFP4Hardware && !gpu.supportsNativeFP4
        let hasNativeHardwareSupport = !missingFP8 && !missingFP4

        if missingFP8 {
            warnings.append("\(gpu.name) 不支持原生 FP8 Tensor Core，若强行加载 FP8 将退化为反量化至 FP16/BF16 计算（建议改选 W8A8/INT8 或 BF16）。")
        }
        if missingFP4 {
            warnings.append("\(gpu.name) 不支持原生 Blackwell FP4，部署 FP4/MXFP4 需借助 Marlin/W4A16 核函数反量化执行，已按非原生路径折损带宽与算力。")
        }
        if input.contextLength > model.maxContextTokens {
            warnings.append("设定上下文 (\(input.contextLength)) 超出 \(model.name) 原生上限 (\(model.maxContextTokens))，已按模型上限折算。")
        }

        let effectiveContext = min(input.contextLength, model.maxContextTokens)
        let effectiveSeqLen = input.reserveFullContextKV
            ? effectiveContext
            : min(effectiveContext, input.inputTokens + input.outputTokens)

        // 1. 模型权重显存（统一二进制 GiB）
        let weightGiB: Double
        let weightIsVerified: Bool
        if let verifiedGiB = model.verifiedCheckpointGiB[quant] {
            weightGiB = verifiedGiB
            weightIsVerified = true
            let decimalGB = verifiedGiB / decimalBillionToGiB
            steps.append(FormulaStep(
                title: "1. 模型权重显存 (已核验权重包索引)",
                formula: "直接采用官方 Safetensors 索引全量张量体积（统一二进制 GiB）",
                substituted: String(format: "官方索引 %.2f GB ÷ 1.07374 = %.2f GiB", decimalGB, verifiedGiB),
                result: String(format: "%.2f GiB", weightGiB)
            ))
        } else {
            weightGiB = model.totalParamsB * quant.bytesPerParam * decimalBillionToGiB
            weightIsVerified = false
            steps.append(FormulaStep(
                title: "1. 模型权重显存 (统一二进制 GiB)",
                formula: "V_weight(GiB) = 总参数量(B) × 10⁹ × 单参数有效字节 / 1024³",
                substituted: String(format: "%.1f B × %.2f B/param × 0.9313", model.totalParamsB, quant.bytesPerParam),
                result: String(format: "%.2f GiB", weightGiB)
            ))
        }

        // 2. 单副本（逻辑）每 token KV 字节数 & 基础激活开销
        let usablePerCardGiB = gpu.vramGB * memUtil
        let baseKVBytesPerToken = model.baseKVBytesPerTokenFP16 * input.kvPrecision.scaleFactorRelativeToFP16
        let singleReplicaKVPerReqGiB = (Double(effectiveSeqLen) * baseKVBytesPerToken) / 1_073_741_824.0

        // 3. 候选拓扑迭代求解：确保最终 TP、KV 复制倍数、单卡峰值显存与单机可行性 100% 一致
        let baseWeightOverheadGiB = weightGiB * 1.06 + 2.5
        let minCardsForWeightOnly = max(1, Int(ceil(baseWeightOverheadGiB / usablePerCardGiB)))

        func evalCandidate(cards: Int, instConcurrency: Int) -> (tp: Int, kvRep: Int, kvGiB: Double, actGiB: Double, totalReqGiB: Double, peakPerCardGiB: Double) {
            let tp = computeTPForTopology(cards: cards, cardsPerNode: cardsPerNode, gpu: gpu)
            let kvRep = kvReplicationForTP(tp: tp, numKVHeads: model.numKVHeads)
            let kvGiB = Double(instConcurrency) * singleReplicaKVPerReqGiB * Double(kvRep)
            let chunkTokens = Double(min(input.inputTokens, 8192))
            let prefillActGiB = (Double(min(instConcurrency, 8)) * chunkTokens * Double(model.hiddenSize) * 8.0) / 1_073_741_824.0
            let actGiB = 2.5 + weightGiB * 0.06 + prefillActGiB
            let totalReqGiB = weightGiB + kvGiB + actGiB
            let peakPerCardGiB = totalReqGiB / Double(max(1, cards))
            return (tp, kvRep, kvGiB, actGiB, totalReqGiB, peakPerCardGiB)
        }

        let replicaCount: Int
        let concurrencyPerInstance: Int
        if input.deploymentMode == .multiNodeReplica {
            // 多副本模式：先按单机可承载权重最小卡数评估每副本可承载并发数
            let baseInstCards = nextValidCardCount(minCardsForWeightOnly, cardsPerNode: cardsPerNode)
            let baseTP = computeTPForTopology(cards: baseInstCards, cardsPerNode: cardsPerNode, gpu: gpu)
            let baseKVRep = kvReplicationForTP(tp: baseTP, numKVHeads: model.numKVHeads)
            let baseKVPerReq = singleReplicaKVPerReqGiB * Double(baseKVRep)
            let instUsableVRAM = Double(baseInstCards) * usablePerCardGiB
            let freeForKV = max(0.0, instUsableVRAM - baseWeightOverheadGiB)
            let maxCByVRAM = baseKVPerReq > 0 ? max(1, Int(floor(freeForKV / (baseKVPerReq + 0.08)))) : cTotal
            let autoReplicas = Int(ceil(Double(cTotal) / Double(maxCByVRAM)))
            replicaCount = max(max(1, input.targetReplicas), autoReplicas)
            concurrencyPerInstance = max(1, Int(ceil(Double(cTotal) / Double(replicaCount))))
        } else {
            replicaCount = 1
            concurrencyPerInstance = cTotal
        }

        // 构造升序候选卡数列表（先单机内合法卡数，再多机整节点倍数）
        let validSingleNodeBase = [1, 2, 4, 8, 16, 32, 40, 64, 72, 128, 256, 512, 640]
        var singleNodeCandidates = validSingleNodeBase.filter { $0 >= minCardsForWeightOnly && $0 <= cardsPerNode }
        if minCardsForWeightOnly <= cardsPerNode && !singleNodeCandidates.contains(cardsPerNode) {
            singleNodeCandidates.append(cardsPerNode)
        }
        singleNodeCandidates.sort()

        var chosenCards: Int? = nil
        var chosenEval = evalCandidate(cards: max(1, cardsPerNode), instConcurrency: concurrencyPerInstance)
        var fitsInSingleNode = false

        // 第一阶段：在单机/单超节点卡数上限内逐档评估，找到首个满足单卡预算上限的拓扑
        for cand in singleNodeCandidates {
            let ev = evalCandidate(cards: cand, instConcurrency: concurrencyPerInstance)
            if ev.peakPerCardGiB <= usablePerCardGiB + 1e-6 {
                chosenCards = cand
                chosenEval = ev
                fitsInSingleNode = true
                break
            }
        }

        // 第二阶段：若单机无法放下，按跨机多节点整倍评估
        if chosenCards == nil {
            fitsInSingleNode = false
            let maxNodesSearch = 64
            var foundMulti: Int? = nil
            for nodes in 2...maxNodesSearch {
                let cand = nodes * cardsPerNode
                let ev = evalCandidate(cards: cand, instConcurrency: concurrencyPerInstance)
                if ev.peakPerCardGiB <= usablePerCardGiB + 1e-6 {
                    foundMulti = cand
                    chosenEval = ev
                    break
                }
            }
            if let fm = foundMulti {
                chosenCards = fm
            } else {
                let fallbackCards = maxNodesSearch * cardsPerNode
                chosenCards = fallbackCards
                chosenEval = evalCandidate(cards: fallbackCards, instConcurrency: concurrencyPerInstance)
            }
        }

        let recommendedCardsPerInstance = chosenCards!
        let effectiveTP = chosenEval.tp
        let kvReplicationFactor = chosenEval.kvRep
        let kvCacheGiB = chosenEval.kvGiB
        let activationAndOverheadGiB = chosenEval.actGiB
        let totalRequiredVRAMGiB = chosenEval.totalReqGiB
        let peakPerCardVRAMGiB = chosenEval.peakPerCardGiB
        let minCardsByVRAM = max(1, Int(ceil(totalRequiredVRAMGiB / usablePerCardGiB)))

        // 4. 写入一致的 KV Cache、激活开销、拓扑公式推导步骤
        let kvFormulaText: String
        if model.compressedKVBytesPerTokenFP16 == nil {
            kvFormulaText = "V_KV(GiB) = C_inst × L_eff × (2×\(model.numLayers)层×\(model.numKVHeads)头×\(model.headDim)维×2B×S_kv) × 最终TP复制(\(kvReplicationFactor)x) / 1024³"
        } else {
            kvFormulaText = "V_KV(GiB) = C_inst × L_eff × 单副本压缩KV × S_kv × 最终TP复制(\(kvReplicationFactor)x) / 1024³ [\(model.attentionType.rawValue)]"
        }
        let effectiveKVPerReqGiB = singleReplicaKVPerReqGiB * Double(kvReplicationFactor)
        steps.append(FormulaStep(
            title: "2. 单实例 KV Cache 显存 (按最终 TP=\(effectiveTP) 复算)",
            formula: kvFormulaText,
            substituted: String(format: "%d 并发 × %d tok × %.0f B/tok × %dx副本 / 1024³", concurrencyPerInstance, effectiveSeqLen, baseKVBytesPerToken, kvReplicationFactor),
            result: String(format: "%.2f GiB (单请求 %.2f MiB)", kvCacheGiB, effectiveKVPerReqGiB * 1024.0)
        ))

        let chunkTokens = Double(min(input.inputTokens, 8192))
        let prefillActGiB = (Double(min(concurrencyPerInstance, 8)) * chunkTokens * Double(model.hiddenSize) * 8.0) / 1_073_741_824.0
        steps.append(FormulaStep(
            title: "3. 激活值与框架/Graph 开销 (GiB)",
            formula: "V_act(GiB) = 2.5 GiB(运行时) + 0.06 × V_weight + Chunked Prefill 峰值激活",
            substituted: String(format: "2.50 + %.2f + %.2f GiB", weightGiB * 0.06, prefillActGiB),
            result: String(format: "%.2f GiB", activationAndOverheadGiB)
        ))

        let totalCards = recommendedCardsPerInstance * replicaCount
        let totalNodes = max(1, Int(ceil(Double(totalCards) / Double(cardsPerNode))))
        let totalAvailableVRAMPerInstance = Double(recommendedCardsPerInstance) * gpu.vramGB
        let budgetAvailableVRAMPerInstance = totalAvailableVRAMPerInstance * memUtil
        let budgetRemainingVRAMPerInstance = budgetAvailableVRAMPerInstance - totalRequiredVRAMGiB
        let physicalRemainingVRAMPerInstance = totalAvailableVRAMPerInstance - totalRequiredVRAMGiB
        let vramUtilPercent = min(999.0, (totalRequiredVRAMGiB / max(1.0, totalAvailableVRAMPerInstance)) * 100.0)
        let isTightBudget = fitsInSingleNode && budgetRemainingVRAMPerInstance >= 0 && budgetRemainingVRAMPerInstance < max(2.0, budgetAvailableVRAMPerInstance * 0.05)

        if isTightBudget {
            warnings.append(String(format: "临界显存配置：在 %d%% 显存利用率预算内仅余 %.2f GiB（物理余量 %.2f GiB），实际推理引擎（vLLM/SGLang）加载后权重重排或 CUDA Graph 波动可能触发 OOM，建议适当留出余量或升级卡数。", Int(memUtil * 100), budgetRemainingVRAMPerInstance, physicalRemainingVRAMPerInstance))
        }

        steps.append(FormulaStep(
            title: "4. 单实例最低卡数与最终拓扑收敛",
            formula: "逐档评估候选卡数，确保 单卡峰值(Total / N) ≤ 单卡预算(V_card × 利用率上限)",
            substituted: String(format: "最终 TP=%d · 总需求 %.2f GiB / 单卡峰值 %.2f GiB ≤ 预算 %.2f GiB → %d 卡/实例", effectiveTP, totalRequiredVRAMGiB, peakPerCardVRAMGiB, usablePerCardGiB, recommendedCardsPerInstance),
            result: "\(totalNodes) 台服务器 · 共 \(totalCards) 张卡"
        ))

        // 5. 并行拓扑建议与硬件差异化并行效率
        let isCrossNodeSingleModel = (recommendedCardsPerInstance > cardsPerNode)
        let topologyRecommendation: String
        let parallelEfficiency: Double
        var commOverheadMsPerToken: Double = 0.0

        let logicalRanksPerInstance = gpu.isDualDiePackage ? recommendedCardsPerInstance * 2 : recommendedCardsPerInstance

        if input.deploymentMode == .singleNode && !fitsInSingleNode {
            let singleNodeMaxEval = evalCandidate(cards: cardsPerNode, instConcurrency: concurrencyPerInstance)
            let singleNodeBudget = Double(cardsPerNode) * usablePerCardGiB
            warnings.append(String(format: "单台 %d 卡 %@（物理显存 %.0f GiB，%d%% 预算上限 %.2f GiB）无法放下当前配置：按单机最大 TP=%d（KV %dx 副本）复算共需 %.2f GiB（单卡峰值 %.2f GiB > 上限 %.2f GiB，超预算 %.2f GiB）。请降低量化精度、缩减并发/上下文，或切换为「多机分布式」模式（跨机需 %d 台 / %d 卡）。", cardsPerNode, gpu.name, Double(cardsPerNode) * gpu.vramGB, Int(memUtil * 100), singleNodeBudget, singleNodeMaxEval.tp, singleNodeMaxEval.kvRep, singleNodeMaxEval.totalReqGiB, singleNodeMaxEval.peakPerCardGiB, usablePerCardGiB, singleNodeMaxEval.totalReqGiB - singleNodeBudget, totalNodes, totalCards))
            topologyRecommendation = "单机显存不足（需跨机 \(totalNodes) 台 · \(totalCards) 卡）"
            parallelEfficiency = 0.68
        } else if isCrossNodeSingleModel {
            let nodesPerInstance = Int(ceil(Double(recommendedCardsPerInstance) / Double(cardsPerNode)))
            let tp = effectiveTP
            let pp = max(2, recommendedCardsPerInstance / max(1, tp))
            topologyRecommendation = model.isMoE
                ? "\(nodesPerInstance) 机 × \(cardsPerNode) 卡：机内 TP=\(tp) + EP，跨机 PP=\(pp)（\(input.interconnect.rawValue)）"
                : "\(nodesPerInstance) 机 × \(cardsPerNode) 卡：机内 TP=\(tp)，跨机 PP=\(pp)（\(input.interconnect.rawValue)）"
            let intraEff = intraNodeParallelEfficiency(cards: cardsPerNode, gpu: gpu)
            parallelEfficiency = intraEff * input.interconnect.crossNodeEfficiency
            let activationMsgMB = (Double(concurrencyPerInstance) * Double(model.hiddenSize) * 2.0) / 1_048_576.0
            let hopLatencyMs = (activationMsgMB / (input.interconnect.effectiveBandwidthGBs * 1024.0)) * 1000.0 + (input.interconnect == .eth25 ? 2.5 : 0.15)
            commOverheadMsPerToken = Double(pp - 1) * hopLatencyMs * 2.0

            if input.interconnect == .eth25 {
                warnings.append("25GbE 普通以太网跨机带宽过低且无 RDMA，跨机运行单模型通信开销极高，强烈建议升级至 200G/400G RoCE v2 或 InfiniBand。")
            }
        } else if input.deploymentMode == .multiNodeReplica {
            let instTopo = singleNodeTopologyLabel(cards: recommendedCardsPerInstance, tp: effectiveTP, gpu: gpu, isMoE: model.isMoE)
            topologyRecommendation = "\(replicaCount) 副本 × (\(instTopo)) · 共 \(totalNodes) 台节点，网关负载均衡"
            parallelEfficiency = intraNodeParallelEfficiency(cards: recommendedCardsPerInstance, gpu: gpu) * 0.96
        } else {
            topologyRecommendation = singleNodeTopologyLabel(cards: recommendedCardsPerInstance, tp: effectiveTP, gpu: gpu, isMoE: model.isMoE)
            parallelEfficiency = intraNodeParallelEfficiency(cards: recommendedCardsPerInstance, gpu: gpu)
            if recommendedCardsPerInstance > 1 {
                if gpu.intraNodeBandwidthGBs >= 300 {
                    commOverheadMsPerToken = 0.25 + 0.04 * Double(logicalRanksPerInstance)
                } else {
                    commOverheadMsPerToken = recommendedCardsPerInstance >= 8 ? 2.4 : 1.1
                }
            }
        }

        // 6. 芯片 × 量化执行路径校准
        let pathComputeFactor: Double
        let pathBandwidthFactor: Double
        let executionPathNote: String

        if quant.requiresFP4Hardware {
            if gpu.supportsNativeFP4 {
                pathComputeFactor = 1.65
                pathBandwidthFactor = 1.00
                executionPathNote = "原生 FP4 Tensor Core 路径（Blackwell / 昇腾 950 原生）"
            } else if gpu.vendor == .nvidia {
                pathComputeFactor = 0.78
                pathBandwidthFactor = 0.86
                executionPathNote = "非原生 FP4 反量化路径（Marlin / W4A16 核函数）"
            } else {
                pathComputeFactor = 0.62
                pathBandwidthFactor = 0.75
                executionPathNote = "非原生 FP4 软件反量化路径（建议国产卡改用 W8A8）"
            }
        } else if quant == .fp8 {
            if gpu.supportsNativeFP8 {
                pathComputeFactor = 1.00
                pathBandwidthFactor = 1.00
                executionPathNote = "原生 FP8 Tensor Core 路径"
            } else {
                pathComputeFactor = 0.68
                pathBandwidthFactor = 0.80
                executionPathNote = "非原生 FP8 反量化至 FP16 路径"
            }
        } else if quant == .int8 || quant == .ggufQ8 {
            pathComputeFactor = 1.00
            pathBandwidthFactor = 0.96
            executionPathNote = gpu.vendor == .huawei ? "昇腾原生 W8A8 / CANN 加速路径" : "W8A8 / INT8 量化执行路径"
        } else if quant == .bf16 {
            pathComputeFactor = 1.00
            pathBandwidthFactor = 1.00
            executionPathNote = "原生 BF16 / FP16 标准路径"
        } else {
            pathComputeFactor = 0.82
            pathBandwidthFactor = 0.88
            executionPathNote = "W4A16 权重量化反量化路径"
        }

        let baseCardTFLOPS: Double
        if (quant.requiresFP4Hardware && gpu.supportsNativeFP4) || (quant.requiresFP8Hardware && gpu.supportsNativeFP8) || quant == .int8 || quant == .ggufQ8 {
            baseCardTFLOPS = gpu.fp8OrInt8TOPS
        } else {
            baseCardTFLOPS = gpu.fp16TFLOPS
        }

        let effectiveCardTFLOPS = baseCardTFLOPS * pathComputeFactor
        let instancePrefillTFLOPS = Double(recommendedCardsPerInstance) * effectiveCardTFLOPS * gpu.prefillMFU * parallelEfficiency
        let prefillFlopsPerTokenG = 2.0 * model.activePrefillParamsB
        let prefillTokPerSec = max(1.0, (instancePrefillTFLOPS * 1000.0) / prefillFlopsPerTokenG)

        let basePrefillSec = Double(input.inputTokens) / prefillTokPerSec
        let queueFactor = 1.0 + 0.30 * Double(max(0, concurrencyPerInstance - 1))
        let ttftMs = (basePrefillSec * queueFactor) * 1000.0 + 18.0 + commOverheadMsPerToken * 2.0

        steps.append(FormulaStep(
            title: "5. Prefill 吞吐与首字延迟 (TTFT · 理论估算)",
            formula: "TTFT ≈ (L_in × 2 × P_active,P) / (N_inst × TFLOPS_eff × MFU(\(String(format: "%.2f", gpu.prefillMFU))) × η(\(String(format: "%.2f", parallelEfficiency)))) × 排队系数",
            substituted: String(format: "(%d × 2 × %.1fB) / (%.1f TFLOPS 有效) × %.2f", input.inputTokens, model.activePrefillParamsB, instancePrefillTFLOPS, queueFactor),
            result: String(format: "Prefill %.0f tok/s · TTFT %.0f ms", prefillTokPerSec, ttftMs)
        ))

        // 7. Decode 阶段
        let moeBatchWeightFraction: Double
        if model.isMoE {
            let activeRatio = model.activeDecodeParamsB / max(1.0, model.totalParamsB)
            let effectiveRatio = min(1.0, 1.0 - pow(1.0 - activeRatio, Double(min(concurrencyPerInstance, 32))))
            moeBatchWeightFraction = max(activeRatio, effectiveRatio)
        } else {
            moeBatchWeightFraction = 1.0
        }

        let weightReadGiBPerStep = weightGiB * moeBatchWeightFraction
        let avgSeqLenDuringDecode = Double(input.inputTokens) + Double(input.outputTokens) * 0.5
        let kvReadGiBPerStep = (Double(concurrencyPerInstance) * avgSeqLenDuringDecode * baseKVBytesPerToken * Double(kvReplicationFactor)) / 1_073_741_824.0
        let totalReadGiBPerStep = weightReadGiBPerStep + kvReadGiBPerStep

        let instanceEffectiveBWGiBs = Double(recommendedCardsPerInstance) * (gpu.memoryBandwidthGBs * decimalBillionToGiB) * gpu.decodeBandwidthEfficiency * pathBandwidthFactor * parallelEfficiency
        let tpotBwMs = (totalReadGiBPerStep / max(1.0, instanceEffectiveBWGiBs)) * 1000.0

        let decodeFlopsPerStepG = 2.0 * Double(concurrencyPerInstance) * model.activeDecodeParamsB
        let tpotCompMs = (decodeFlopsPerStepG / max(1.0, instancePrefillTFLOPS * 1000.0)) * 1000.0

        let baseTpotMs = max(tpotBwMs, tpotCompMs) + commOverheadMsPerToken

        let effectiveSpecSpeedup: Double
        if input.enableSpeculativeDecoding && model.supportsSpeculativeDecoding {
            let concurrencyDecay = max(1.0, 1.0 + (input.speculativeSpeedup - 1.0) / (1.0 + 0.04 * Double(max(0, concurrencyPerInstance - 1))))
            effectiveSpecSpeedup = concurrencyDecay
        } else {
            effectiveSpecSpeedup = 1.0
        }

        let tpotMs = baseTpotMs / effectiveSpecSpeedup
        let perUserTokPerSec = 1000.0 / max(0.5, tpotMs)
        let systemOutputTokPerSec = perUserTokPerSec * Double(concurrencyPerInstance) * Double(replicaCount) * (replicaCount > 1 ? 0.96 : 1.0)

        let specNote = effectiveSpecSpeedup > 1.01 ? String(format: " ÷ %.2fx(DSpark)", effectiveSpecSpeedup) : ""
        steps.append(FormulaStep(
            title: "6. Decode 单字延迟 (TPOT) 与双列吞吐 (理论估算)",
            formula: "TPOT = [max((权重读取 + KV读取) / BW_eff(GiB/s), 算力耗时) + 通信延迟]\(specNote)",
            substituted: String(format: "(%.1f + %.2f GiB) / %.0f GiB/s + %.2f ms (芯片带宽效率 %.0f%% × 路径 %.0f%%)", weightReadGiBPerStep, kvReadGiBPerStep, instanceEffectiveBWGiBs, commOverheadMsPerToken, gpu.decodeBandwidthEfficiency * 100, pathBandwidthFactor * 100),
            result: String(format: "TPOT %.1f ms · 单路 %.1f / 并发 %.0f tok/s", tpotMs, perUserTokPerSec, systemOutputTokPerSec)
        ))

        // 8. 功耗与 TCO 成本测算
        let serverBasePowerKW = 0.65
        let gpuPeakPowerKW = (Double(totalCards) * Double(gpu.tdpWatts)) / 1000.0
        let totalITPowerKW = gpuPeakPowerKW + Double(totalNodes) * serverBasePowerKW
        let safePUE = max(1.0, input.pue)
        let facilityPowerKW = totalITPowerKW * safePUE

        let loadRatio = min(1.0, max(0.05, input.avgLoadRatio))
        let avgPowerKW = (gpuPeakPowerKW * (0.30 + 0.70 * loadRatio) + Double(totalNodes) * serverBasePowerKW * 0.85) * safePUE
        let dailyHours = min(24.0, max(1.0, input.dailyHours))
        let monthlyElectricityRMB = avgPowerKW * dailyHours * 30.0 * max(0.0, input.electricityPricePerKWh)
        let annualElectricityRMB = avgPowerKW * dailyHours * 365.0 * max(0.0, input.electricityPricePerKWh)

        let hardwareCapexWanRMB = Double(totalCards) * max(0.0, input.cardUnitPriceWanRMB) + Double(totalNodes) * max(0.0, input.serverBasePriceWanRMB)
        let depMonths = max(1.0, input.depreciationYears * 12.0)
        let monthlyDepreciationWanRMB = hardwareCapexWanRMB / depMonths
        let monthlyTotalTCOWanRMB = monthlyDepreciationWanRMB + (monthlyElectricityRMB / 10000.0)

        let monthlyMillionOutputTokens = max(0.001, (systemOutputTokPerSec * 3600.0 * dailyHours * 30.0 * loadRatio) / 1_000_000.0)
        let costPerMillionOutputTokensRMB = (monthlyTotalTCOWanRMB * 10000.0) / monthlyMillionOutputTokens

        steps.append(FormulaStep(
            title: "7. 功耗、电费与月度综合 TCO 成本",
            formula: "月度 TCO = (硬件总价 / 折旧月数) + (平均机房功耗 kW × 每日时长 × 30 × 电价)",
            substituted: String(format: "(%.1f万 / %.0f月) + (%.2fkW × %.0fh × 30 × ¥%.2f)", hardwareCapexWanRMB, depMonths, avgPowerKW, dailyHours, input.electricityPricePerKWh),
            result: String(format: "月 TCO %.2f 万元 · 约 ¥%.2f / 百万输出Token", monthlyTotalTCOWanRMB, costPerMillionOutputTokensRMB)
        ))

        // 9. 瓶颈诊断
        let bottleneck: String
        if !fitsInSingleNode && input.deploymentMode == .singleNode {
            bottleneck = "显存容量受限 (OOM)：单台显存预算不足以容纳权重与最终 TP 下的 KV Cache"
        } else if isCrossNodeSingleModel && input.interconnect.crossNodeEfficiency < 0.70 {
            bottleneck = "跨机互联受限：网络带宽与通信延迟成为主要瓶颈"
        } else if tpotCompMs >= tpotBwMs {
            bottleneck = "计算算力受限 (Compute-Bound)：高并发下矩阵算力打满"
        } else if kvReadGiBPerStep > weightReadGiBPerStep {
            bottleneck = "长上下文 KV 带宽受限：KV Cache 读取流量超过模型权重"
        } else {
            bottleneck = "显存带宽受限 (Memory-Bound)：典型 LLM Decode 访存瓶颈"
        }

        return CalculationResult(
            weightMemoryGB: weightGiB,
            weightIsVerifiedIndex: weightIsVerified,
            kvCacheMemoryGB: kvCacheGiB,
            kvReplicationFactor: kvReplicationFactor,
            effectiveTP: effectiveTP,
            effectiveSeqLen: effectiveSeqLen,
            activationAndOverheadGB: activationAndOverheadGiB,
            totalRequiredVRAMGB: totalRequiredVRAMGiB,
            cardsPerNode: cardsPerNode,
            minCardsByVRAM: minCardsByVRAM,
            recommendedCardsPerInstance: recommendedCardsPerInstance,
            replicaCount: replicaCount,
            totalCards: totalCards,
            totalNodes: totalNodes,
            totalAvailableVRAMGB: totalAvailableVRAMPerInstance,
            budgetAvailableVRAMGB: budgetAvailableVRAMPerInstance,
            budgetRemainingVRAMGB: budgetRemainingVRAMPerInstance,
            physicalRemainingVRAMGB: physicalRemainingVRAMPerInstance,
            peakPerCardVRAMGB: peakPerCardVRAMGiB,
            usablePerCardVRAMGB: usablePerCardGiB,
            isTightBudget: isTightBudget,
            hasNativeHardwareSupport: hasNativeHardwareSupport,
            vramUtilizationPercent: vramUtilPercent,
            fitsInSingleNode: fitsInSingleNode,
            topologyRecommendation: topologyRecommendation,
            estimatedPrefillTokPerSec: prefillTokPerSec,
            estimatedTTFTms: ttftMs,
            estimatedDecodePerUserTokPerSec: perUserTokPerSec,
            estimatedTPOTms: tpotMs,
            estimatedSystemOutputTokPerSec: systemOutputTokPerSec,
            bottleneckDescription: bottleneck,
            executionPathNote: executionPathNote,
            warnings: warnings,
            formulaSteps: steps,
            gpuPeakPowerKW: gpuPeakPowerKW,
            totalITPowerKW: totalITPowerKW,
            facilityPowerKW: facilityPowerKW,
            monthlyElectricityRMB: monthlyElectricityRMB,
            annualElectricityRMB: annualElectricityRMB,
            hardwareCapexWanRMB: hardwareCapexWanRMB,
            monthlyDepreciationWanRMB: monthlyDepreciationWanRMB,
            monthlyTotalTCOWanRMB: monthlyTotalTCOWanRMB,
            costPerMillionOutputTokensRMB: costPerMillionOutputTokensRMB
        )
    }

    private static func computeTPForTopology(cards: Int, cardsPerNode: Int, gpu: GPUCardSpec) -> Int {
        if cards <= 1 { return 1 }
        if cards > cardsPerNode {
            if cardsPerNode == 8 && gpu.intraNodeBandwidthGBs <= 128 { return 4 }
            return min(cardsPerNode, 16)
        }
        if cards == 8 && gpu.intraNodeBandwidthGBs <= 128 {
            return 4 // PCIe 8 卡对齐双路 NUMA 采用 TP=4 × PP=2
        }
        if gpu.defaultCardsPerNode >= 32 {
            return min(cards, 16)
        }
        return cards
    }

    private static func kvReplicationForTP(tp: Int, numKVHeads: Int) -> Int {
        let heads = max(1, numKVHeads)
        return tp > heads ? Int(ceil(Double(tp) / Double(heads))) : 1
    }

    private static func intraNodeParallelEfficiency(cards: Int, gpu: GPUCardSpec) -> Double {
        if cards <= 1 {
            return gpu.isDualDiePackage ? 0.94 : 1.0
        }
        let logicalRanks = gpu.isDualDiePackage ? cards * 2 : cards
        if gpu.intraNodeBandwidthGBs >= 1200 {
            return max(0.80, 0.97 - 0.003 * Double(logicalRanks - 1))
        } else if gpu.intraNodeBandwidthGBs >= 700 {
            return max(0.78, 0.96 - 0.008 * Double(min(logicalRanks, 32) - 1))
        } else if gpu.intraNodeBandwidthGBs >= 300 {
            return max(0.75, 0.92 - 0.015 * Double(min(logicalRanks, 16) - 1))
        } else {
            return cards >= 8 ? 0.70 : (cards >= 4 ? 0.78 : 0.85)
        }
    }

    private static func nextValidCardCount(_ minCards: Int, cardsPerNode: Int) -> Int {
        let validCounts = [1, 2, 4, 8, 16, 32, 40, 64, 72, 128, 256, 512, 640]
        for v in validCounts {
            if v >= minCards && v <= cardsPerNode {
                return v
            }
        }
        if minCards <= cardsPerNode {
            return cardsPerNode
        }
        let nodes = Int(ceil(Double(minCards) / Double(cardsPerNode)))
        return nodes * cardsPerNode
    }

    private static func singleNodeTopologyLabel(cards: Int, tp: Int, gpu: GPUCardSpec, isMoE: Bool) -> String {
        if cards == 1 {
            return gpu.isDualDiePackage ? "单机单卡（双 Die · TP=2）" : "单机单卡 (TP=1)"
        }
        if gpu.defaultCardsPerNode >= 32 {
            let pp = max(1, cards / max(1, tp))
            return isMoE
                ? "超节点单域 \(cards) 卡：TP=\(tp) + EP（柜内全对等高速互联）"
                : "超节点单域 \(cards) 卡：TP=\(tp) × PP=\(pp)（柜内高速互联）"
        }
        if gpu.isDualDiePackage {
            let dies = cards * 2
            return isMoE
                ? "单机 \(cards) 卡（\(dies) 逻辑 Die）：TP=\(tp) / DP+EP（vLLM-Ascend A3）"
                : "单机 \(cards) 卡（\(dies) 逻辑 Die）：TP=\(tp)"
        }
        if cards == 8 && gpu.intraNodeBandwidthGBs <= 128 {
            return isMoE
                ? "单机 8 卡：推荐 TP=4 × PP=2 (+ EP) 对齐双路 NUMA"
                : "单机 8 卡：推荐 TP=4 × PP=2（PCIe 减少跨 NUMA AllReduce）"
        }
        return isMoE
            ? "单机 \(cards) 卡：TP=\(tp) + EP（专家并行）"
            : "单机 \(cards) 卡：TP=\(tp)（张量并行）"
    }
}
