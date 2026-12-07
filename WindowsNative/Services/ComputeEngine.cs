using LLMComputeCalculator.Models;

namespace LLMComputeCalculator.Services;

public static class ComputeEngine
{
    /// <summary>10^9 Bytes / 1024^3 Bytes = 0.9313225746 GiB per decimal GB</summary>
    private const double DecimalBillionToGiB = 1_000_000_000.0 / 1_073_741_824.0;

    private static readonly int[] ValidCardCounts =
        [1, 2, 4, 8, 16, 32, 40, 64, 72, 128, 256, 512, 640];

    public static CalculationResult Calculate(ComputeInput input)
    {
        var model = input.Model;
        var quant = input.Quantization;
        var gpu = input.Gpu;
        var cTotal = Math.Max(1, input.Concurrency);
        var cardsPerNode = Math.Max(1, input.CardsPerNode);
        var memUtil = Math.Min(0.95, Math.Max(0.65, input.GpuMemoryUtilization));

        var warnings = new List<string>();
        var steps = new List<FormulaStep>();

        // 0. 硬件与量化兼容性检查
        var missingFP8 = quant.RequiresFP8Hardware && !gpu.SupportsNativeFP8;
        var missingFP4 = quant.RequiresFP4Hardware && !gpu.SupportsNativeFP4;
        var hasNativeHardwareSupport = !missingFP8 && !missingFP4;

        if (missingFP8)
        {
            warnings.Add($"{gpu.Name} 不支持原生 FP8 Tensor Core，若强行加载 FP8 将退化为反量化至 FP16/BF16 计算（建议改选 W8A8/INT8 或 BF16）。");
        }
        if (missingFP4)
        {
            warnings.Add($"{gpu.Name} 不支持原生 Blackwell FP4，部署 FP4/MXFP4 需借助 Marlin/W4A16 核函数反量化执行，已按非原生路径折损带宽与算力。");
        }
        if (input.ContextLength > model.MaxContextTokens)
        {
            warnings.Add($"设定上下文 ({input.ContextLength}) 超出 {model.Name} 原生上限 ({model.MaxContextTokens})，已按模型上限折算。");
        }

        var effectiveContext = Math.Min(input.ContextLength, model.MaxContextTokens);
        var effectiveSeqLen = input.ReserveFullContextKV
            ? effectiveContext
            : Math.Min(effectiveContext, input.InputTokens + input.OutputTokens);

        // 1. 模型权重显存（统一二进制 GiB）
        double weightGiB;
        bool weightIsVerified;
        if (model.VerifiedCheckpointGiB != null &&
            model.VerifiedCheckpointGiB.TryGetValue(quant.DisplayName, out var verifiedGiB))
        {
            weightGiB = verifiedGiB;
            weightIsVerified = true;
            var decimalGB = verifiedGiB / DecimalBillionToGiB;
            steps.Add(new FormulaStep(
                "1. 模型权重显存 (已核验权重包索引)",
                "直接采用官方 Safetensors 索引全量张量体积（统一二进制 GiB）",
                $"官方索引 {decimalGB:F2} GB ÷ 1.07374 = {verifiedGiB:F2} GiB",
                $"{weightGiB:F2} GiB"));
        }
        else
        {
            weightGiB = model.TotalParamsB * quant.BytesPerParam * DecimalBillionToGiB;
            weightIsVerified = false;
            steps.Add(new FormulaStep(
                "1. 模型权重显存 (统一二进制 GiB)",
                "V_weight(GiB) = 总参数量(B) × 10⁹ × 单参数有效字节 / 1024³",
                $"{model.TotalParamsB:F1} B × {quant.BytesPerParam:F2} B/param × 0.9313",
                $"{weightGiB:F2} GiB"));
        }

        // 2. 单副本（逻辑）每 token KV 字节数 & 基础激活开销
        var usablePerCardGiB = gpu.VramGB * memUtil;
        var baseKVBytesPerToken = model.BaseKVBytesPerTokenFP16 * input.KvPrecision.ScaleFactorRelativeToFP16;
        var singleReplicaKVPerReqGiB = (effectiveSeqLen * baseKVBytesPerToken) / 1_073_741_824.0;

        // 3. 候选拓扑迭代求解
        var baseWeightOverheadGiB = weightGiB * 1.06 + 2.5;
        var minCardsForWeightOnly = Math.Max(1, (int)Math.Ceiling(baseWeightOverheadGiB / usablePerCardGiB));

        (int tp, int kvRep, double kvGiB, double actGiB, double totalReqGiB, double peakPerCardGiB) EvalCandidate(int cards, int instConcurrency)
        {
            var tp = ComputeTPForTopology(cards, cardsPerNode, gpu);
            var kvRep = KvReplicationForTP(tp, model.NumKVHeads);
            var kvGiB = instConcurrency * singleReplicaKVPerReqGiB * kvRep;
            var chunkTokens = (double)Math.Min(input.InputTokens, 8192);
            var prefillActGiB = (Math.Min(instConcurrency, 8) * chunkTokens * model.HiddenSize * 8.0) / 1_073_741_824.0;
            var actGiB = 2.5 + weightGiB * 0.06 + prefillActGiB;
            var totalReqGiB = weightGiB + kvGiB + actGiB;
            var peakPerCardGiB = totalReqGiB / Math.Max(1, cards);
            return (tp, kvRep, kvGiB, actGiB, totalReqGiB, peakPerCardGiB);
        }

        int replicaCount;
        int concurrencyPerInstance;
        if (input.DeploymentMode == DeploymentMode.MultiNodeReplica)
        {
            var baseInstCards = NextValidCardCount(minCardsForWeightOnly, cardsPerNode);
            var baseTP = ComputeTPForTopology(baseInstCards, cardsPerNode, gpu);
            var baseKVRep = KvReplicationForTP(baseTP, model.NumKVHeads);
            var baseKVPerReq = singleReplicaKVPerReqGiB * baseKVRep;
            var instUsableVRAM = baseInstCards * usablePerCardGiB;
            var freeForKV = Math.Max(0.0, instUsableVRAM - baseWeightOverheadGiB);
            var maxCByVRAM = baseKVPerReq > 0 ? Math.Max(1, (int)Math.Floor(freeForKV / (baseKVPerReq + 0.08))) : cTotal;
            var autoReplicas = (int)Math.Ceiling((double)cTotal / maxCByVRAM);
            replicaCount = Math.Max(Math.Max(1, input.TargetReplicas), autoReplicas);
            concurrencyPerInstance = Math.Max(1, (int)Math.Ceiling((double)cTotal / replicaCount));
        }
        else
        {
            replicaCount = 1;
            concurrencyPerInstance = cTotal;
        }

        var singleNodeCandidates = ValidCardCounts
            .Where(v => v >= minCardsForWeightOnly && v <= cardsPerNode)
            .ToList();
        if (minCardsForWeightOnly <= cardsPerNode && !singleNodeCandidates.Contains(cardsPerNode))
        {
            singleNodeCandidates.Add(cardsPerNode);
        }
        singleNodeCandidates.Sort();

        int? chosenCards = null;
        var chosenEval = EvalCandidate(Math.Max(1, cardsPerNode), concurrencyPerInstance);
        var fitsInSingleNode = false;

        foreach (var cand in singleNodeCandidates)
        {
            var ev = EvalCandidate(cand, concurrencyPerInstance);
            if (ev.peakPerCardGiB <= usablePerCardGiB + 1e-6)
            {
                chosenCards = cand;
                chosenEval = ev;
                fitsInSingleNode = true;
                break;
            }
        }

        if (chosenCards == null)
        {
            fitsInSingleNode = false;
            const int maxNodesSearch = 64;
            int? foundMulti = null;
            for (var nodes = 2; nodes <= maxNodesSearch; nodes++)
            {
                var cand = nodes * cardsPerNode;
                var ev = EvalCandidate(cand, concurrencyPerInstance);
                if (ev.peakPerCardGiB <= usablePerCardGiB + 1e-6)
                {
                    foundMulti = cand;
                    chosenEval = ev;
                    break;
                }
            }

            if (foundMulti.HasValue)
            {
                chosenCards = foundMulti.Value;
            }
            else
            {
                var fallbackCards = maxNodesSearch * cardsPerNode;
                chosenCards = fallbackCards;
                chosenEval = EvalCandidate(fallbackCards, concurrencyPerInstance);
            }
        }

        var recommendedCardsPerInstance = chosenCards.Value;
        var effectiveTP = chosenEval.tp;
        var kvReplicationFactor = chosenEval.kvRep;
        var kvCacheGiB = chosenEval.kvGiB;
        var activationAndOverheadGiB = chosenEval.actGiB;
        var totalRequiredVRAMGiB = chosenEval.totalReqGiB;
        var peakPerCardVRAMGiB = chosenEval.peakPerCardGiB;
        var minCardsByVRAM = Math.Max(1, (int)Math.Ceiling(totalRequiredVRAMGiB / usablePerCardGiB));

        // 4. 写入公式步骤
        var kvFormulaText = model.CompressedKVBytesPerTokenFP16 == null
            ? $"V_KV(GiB) = C_inst × L_eff × (2×{model.NumLayers}层×{model.NumKVHeads}头×{model.HeadDim}维×2B×S_kv) × 最终TP复制({kvReplicationFactor}x) / 1024³"
            : $"V_KV(GiB) = C_inst × L_eff × 单副本压缩KV × S_kv × 最终TP复制({kvReplicationFactor}x) / 1024³ [{model.AttentionType}]";
        var effectiveKVPerReqGiB = singleReplicaKVPerReqGiB * kvReplicationFactor;
        steps.Add(new FormulaStep(
            $"2. 单实例 KV Cache 显存 (按最终 TP={effectiveTP} 复算)",
            kvFormulaText,
            $"{concurrencyPerInstance} 并发 × {effectiveSeqLen} tok × {baseKVBytesPerToken:F0} B/tok × {kvReplicationFactor}x副本 / 1024³",
            $"{kvCacheGiB:F2} GiB (单请求 {effectiveKVPerReqGiB * 1024.0:F2} MiB)"));

        var chunkTokensVal = (double)Math.Min(input.InputTokens, 8192);
        var prefillActGiBVal = (Math.Min(concurrencyPerInstance, 8) * chunkTokensVal * model.HiddenSize * 8.0) / 1_073_741_824.0;
        steps.Add(new FormulaStep(
            "3. 激活值与框架/Graph 开销 (GiB)",
            "V_act(GiB) = 2.5 GiB(运行时) + 0.06 × V_weight + Chunked Prefill 峰值激活",
            $"2.50 + {weightGiB * 0.06:F2} + {prefillActGiBVal:F2} GiB",
            $"{activationAndOverheadGiB:F2} GiB"));

        var totalCards = recommendedCardsPerInstance * replicaCount;
        var totalNodes = Math.Max(1, (int)Math.Ceiling((double)totalCards / cardsPerNode));
        var totalAvailableVRAMPerInstance = recommendedCardsPerInstance * gpu.VramGB;
        var budgetAvailableVRAMPerInstance = totalAvailableVRAMPerInstance * memUtil;
        var budgetRemainingVRAMPerInstance = budgetAvailableVRAMPerInstance - totalRequiredVRAMGiB;
        var physicalRemainingVRAMPerInstance = totalAvailableVRAMPerInstance - totalRequiredVRAMGiB;
        var vramUtilPercent = Math.Min(999.0, (totalRequiredVRAMGiB / Math.Max(1.0, totalAvailableVRAMPerInstance)) * 100.0);
        var isTightBudget = fitsInSingleNode &&
            budgetRemainingVRAMPerInstance >= 0 &&
            budgetRemainingVRAMPerInstance < Math.Max(2.0, budgetAvailableVRAMPerInstance * 0.05);

        if (isTightBudget)
        {
            warnings.Add($"临界显存配置：在 {(int)(memUtil * 100)}% 显存利用率预算内仅余 {budgetRemainingVRAMPerInstance:F2} GiB（物理余量 {physicalRemainingVRAMPerInstance:F2} GiB），实际推理引擎（vLLM/SGLang）加载后权重重排或 CUDA Graph 波动可能触发 OOM，建议适当留出余量或升级卡数。");
        }

        steps.Add(new FormulaStep(
            "4. 单实例最低卡数与最终拓扑收敛",
            "逐档评估候选卡数，确保 单卡峰值(Total / N) ≤ 单卡预算(V_card × 利用率上限)",
            $"最终 TP={effectiveTP} · 总需求 {totalRequiredVRAMGiB:F2} GiB / 单卡峰值 {peakPerCardVRAMGiB:F2} GiB ≤ 预算 {usablePerCardGiB:F2} GiB → {recommendedCardsPerInstance} 卡/实例",
            $"{totalNodes} 台服务器 · 共 {totalCards} 张卡"));

        // 5. 并行拓扑建议与硬件差异化并行效率
        var isCrossNodeSingleModel = recommendedCardsPerInstance > cardsPerNode;
        string topologyRecommendation;
        double parallelEfficiency;
        var commOverheadMsPerToken = 0.0;
        var logicalRanksPerInstance = gpu.IsDualDiePackage ? recommendedCardsPerInstance * 2 : recommendedCardsPerInstance;

        if (input.DeploymentMode == DeploymentMode.SingleNode && !fitsInSingleNode)
        {
            var singleNodeMaxEval = EvalCandidate(cardsPerNode, concurrencyPerInstance);
            var singleNodeBudget = cardsPerNode * usablePerCardGiB;
            warnings.Add($"单台 {cardsPerNode} 卡 {gpu.Name}（物理显存 {cardsPerNode * gpu.VramGB:F0} GiB，{(int)(memUtil * 100)}% 预算上限 {singleNodeBudget:F2} GiB）无法放下当前配置：按单机最大 TP={singleNodeMaxEval.tp}（KV {singleNodeMaxEval.kvRep}x 副本）复算共需 {singleNodeMaxEval.totalReqGiB:F2} GiB（单卡峰值 {singleNodeMaxEval.peakPerCardGiB:F2} GiB > 上限 {usablePerCardGiB:F2} GiB，超预算 {singleNodeMaxEval.totalReqGiB - singleNodeBudget:F2} GiB）。请降低量化精度、缩减并发/上下文，或切换为「多机分布式」模式（跨机需 {totalNodes} 台 / {totalCards} 卡）。");
            topologyRecommendation = $"单机显存不足（需跨机 {totalNodes} 台 · {totalCards} 卡）";
            parallelEfficiency = 0.68;
        }
        else if (isCrossNodeSingleModel)
        {
            var nodesPerInstance = (int)Math.Ceiling((double)recommendedCardsPerInstance / cardsPerNode);
            var tp = effectiveTP;
            var pp = Math.Max(2, recommendedCardsPerInstance / Math.Max(1, tp));
            topologyRecommendation = model.IsMoE
                ? $"{nodesPerInstance} 机 × {cardsPerNode} 卡：机内 TP={tp} + EP，跨机 PP={pp}（{input.Interconnect.DisplayName}）"
                : $"{nodesPerInstance} 机 × {cardsPerNode} 卡：机内 TP={tp}，跨机 PP={pp}（{input.Interconnect.DisplayName}）";
            var intraEff = IntraNodeParallelEfficiency(cardsPerNode, gpu);
            parallelEfficiency = intraEff * input.Interconnect.CrossNodeEfficiency;
            var activationMsgMB = (concurrencyPerInstance * model.HiddenSize * 2.0) / 1_048_576.0;
            var hopLatencyMs = (activationMsgMB / (input.Interconnect.EffectiveBandwidthGBs * 1024.0)) * 1000.0 + (input.Interconnect.Id == "eth25" ? 2.5 : 0.15);
            commOverheadMsPerToken = (pp - 1) * hopLatencyMs * 2.0;

            if (input.Interconnect.Id == "eth25")
            {
                warnings.Add("25GbE 普通以太网跨机带宽过低且无 RDMA，跨机运行单模型通信开销极高，强烈建议升级至 200G/400G RoCE v2 或 InfiniBand。");
            }
        }
        else if (input.DeploymentMode == DeploymentMode.MultiNodeReplica)
        {
            var instTopo = SingleNodeTopologyLabel(recommendedCardsPerInstance, effectiveTP, gpu, model.IsMoE);
            topologyRecommendation = $"{replicaCount} 副本 × ({instTopo}) · 共 {totalNodes} 台节点，网关负载均衡";
            parallelEfficiency = IntraNodeParallelEfficiency(recommendedCardsPerInstance, gpu) * 0.96;
        }
        else
        {
            topologyRecommendation = SingleNodeTopologyLabel(recommendedCardsPerInstance, effectiveTP, gpu, model.IsMoE);
            parallelEfficiency = IntraNodeParallelEfficiency(recommendedCardsPerInstance, gpu);
            if (recommendedCardsPerInstance > 1)
            {
                if (gpu.IntraNodeBandwidthGBs >= 300)
                {
                    commOverheadMsPerToken = 0.25 + 0.04 * logicalRanksPerInstance;
                }
                else
                {
                    commOverheadMsPerToken = recommendedCardsPerInstance >= 8 ? 2.4 : 1.1;
                }
            }
        }

        // 6. 芯片 × 量化执行路径校准
        double pathComputeFactor;
        double pathBandwidthFactor;
        string executionPathNote;

        if (quant.RequiresFP4Hardware)
        {
            if (gpu.SupportsNativeFP4)
            {
                pathComputeFactor = 1.65;
                pathBandwidthFactor = 1.00;
                executionPathNote = "原生 FP4 Tensor Core 路径（Blackwell / 昇腾 950 原生）";
            }
            else if (gpu.Vendor == "NVIDIA")
            {
                pathComputeFactor = 0.78;
                pathBandwidthFactor = 0.86;
                executionPathNote = "非原生 FP4 反量化路径（Marlin / W4A16 核函数）";
            }
            else
            {
                pathComputeFactor = 0.62;
                pathBandwidthFactor = 0.75;
                executionPathNote = "非原生 FP4 软件反量化路径（建议国产卡改用 W8A8）";
            }
        }
        else if (quant.Id == "fp8")
        {
            if (gpu.SupportsNativeFP8)
            {
                pathComputeFactor = 1.00;
                pathBandwidthFactor = 1.00;
                executionPathNote = "原生 FP8 Tensor Core 路径";
            }
            else
            {
                pathComputeFactor = 0.68;
                pathBandwidthFactor = 0.80;
                executionPathNote = "非原生 FP8 反量化至 FP16 路径";
            }
        }
        else if (quant.Id == "int8" || quant.Id == "ggufQ8")
        {
            pathComputeFactor = 1.00;
            pathBandwidthFactor = 0.96;
            executionPathNote = gpu.Vendor == "华为昇腾 (Ascend)"
                ? "昇腾原生 W8A8 / CANN 加速路径"
                : "W8A8 / INT8 量化执行路径";
        }
        else if (quant.Id == "bf16")
        {
            pathComputeFactor = 1.00;
            pathBandwidthFactor = 1.00;
            executionPathNote = "原生 BF16 / FP16 标准路径";
        }
        else
        {
            pathComputeFactor = 0.82;
            pathBandwidthFactor = 0.88;
            executionPathNote = "W4A16 权重量化反量化路径";
        }

        double baseCardTFLOPS;
        if ((quant.RequiresFP4Hardware && gpu.SupportsNativeFP4) ||
            (quant.RequiresFP8Hardware && gpu.SupportsNativeFP8) ||
            quant.Id == "int8" || quant.Id == "ggufQ8")
        {
            baseCardTFLOPS = gpu.Fp8OrInt8TOPS;
        }
        else
        {
            baseCardTFLOPS = gpu.Fp16TFLOPS;
        }

        var effectiveCardTFLOPS = baseCardTFLOPS * pathComputeFactor;
        var instancePrefillTFLOPS = recommendedCardsPerInstance * effectiveCardTFLOPS * gpu.PrefillMFU * parallelEfficiency;
        var prefillFlopsPerTokenG = 2.0 * model.ActivePrefillParamsB;
        var prefillTokPerSec = Math.Max(1.0, (instancePrefillTFLOPS * 1000.0) / prefillFlopsPerTokenG);

        var basePrefillSec = input.InputTokens / prefillTokPerSec;
        var queueFactor = 1.0 + 0.30 * Math.Max(0, concurrencyPerInstance - 1);
        var ttftMs = (basePrefillSec * queueFactor) * 1000.0 + 18.0 + commOverheadMsPerToken * 2.0;

        steps.Add(new FormulaStep(
            "5. Prefill 吞吐与首字延迟 (TTFT · 理论估算)",
            $"TTFT ≈ (L_in × 2 × P_active,P) / (N_inst × TFLOPS_eff × MFU({gpu.PrefillMFU:F2}) × η({parallelEfficiency:F2})) × 排队系数",
            $"({input.InputTokens} × 2 × {model.ActivePrefillParamsB:F1}B) / ({instancePrefillTFLOPS:F1} TFLOPS 有效) × {queueFactor:F2}",
            $"Prefill {prefillTokPerSec:F0} tok/s · TTFT {ttftMs:F0} ms"));

        // 7. Decode 阶段
        double moeBatchWeightFraction;
        if (model.IsMoE)
        {
            var activeRatio = model.ActiveDecodeParamsB / Math.Max(1.0, model.TotalParamsB);
            var effectiveRatio = Math.Min(1.0, 1.0 - Math.Pow(1.0 - activeRatio, Math.Min(concurrencyPerInstance, 32)));
            moeBatchWeightFraction = Math.Max(activeRatio, effectiveRatio);
        }
        else
        {
            moeBatchWeightFraction = 1.0;
        }

        var weightReadGiBPerStep = weightGiB * moeBatchWeightFraction;
        var avgSeqLenDuringDecode = input.InputTokens + input.OutputTokens * 0.5;
        var kvReadGiBPerStep = (concurrencyPerInstance * avgSeqLenDuringDecode * baseKVBytesPerToken * kvReplicationFactor) / 1_073_741_824.0;
        var totalReadGiBPerStep = weightReadGiBPerStep + kvReadGiBPerStep;

        var instanceEffectiveBWGiBs = recommendedCardsPerInstance * (gpu.MemoryBandwidthGBs * DecimalBillionToGiB) * gpu.DecodeBandwidthEfficiency * pathBandwidthFactor * parallelEfficiency;
        var tpotBwMs = (totalReadGiBPerStep / Math.Max(1.0, instanceEffectiveBWGiBs)) * 1000.0;

        var decodeFlopsPerStepG = 2.0 * concurrencyPerInstance * model.ActiveDecodeParamsB;
        var tpotCompMs = (decodeFlopsPerStepG / Math.Max(1.0, instancePrefillTFLOPS * 1000.0)) * 1000.0;

        var baseTpotMs = Math.Max(tpotBwMs, tpotCompMs) + commOverheadMsPerToken;

        double effectiveSpecSpeedup;
        if (input.EnableSpeculativeDecoding && model.SupportsSpeculativeDecoding)
        {
            effectiveSpecSpeedup = Math.Max(1.0, 1.0 + (input.SpeculativeSpeedup - 1.0) / (1.0 + 0.04 * Math.Max(0, concurrencyPerInstance - 1)));
        }
        else
        {
            effectiveSpecSpeedup = 1.0;
        }

        var tpotMs = baseTpotMs / effectiveSpecSpeedup;
        var perUserTokPerSec = 1000.0 / Math.Max(0.5, tpotMs);
        var systemOutputTokPerSec = perUserTokPerSec * concurrencyPerInstance * replicaCount * (replicaCount > 1 ? 0.96 : 1.0);

        var specNote = effectiveSpecSpeedup > 1.01 ? $" ÷ {effectiveSpecSpeedup:F2}x(DSpark)" : "";
        steps.Add(new FormulaStep(
            "6. Decode 单字延迟 (TPOT) 与双列吞吐 (理论估算)",
            $"TPOT = [max((权重读取 + KV读取) / BW_eff(GiB/s), 算力耗时) + 通信延迟]{specNote}",
            $"({weightReadGiBPerStep:F1} + {kvReadGiBPerStep:F2} GiB) / {instanceEffectiveBWGiBs:F0} GiB/s + {commOverheadMsPerToken:F2} ms (芯片带宽效率 {gpu.DecodeBandwidthEfficiency * 100:F0}% × 路径 {pathBandwidthFactor * 100:F0}%)",
            $"TPOT {tpotMs:F1} ms · 单路 {perUserTokPerSec:F1} / 并发 {systemOutputTokPerSec:F0} tok/s"));

        // 8. 功耗与 TCO 成本测算
        const double serverBasePowerKW = 0.65;
        var gpuPeakPowerKW = (totalCards * gpu.TdpWatts) / 1000.0;
        var totalITPowerKW = gpuPeakPowerKW + totalNodes * serverBasePowerKW;
        var safePUE = Math.Max(1.0, input.Pue);
        var facilityPowerKW = totalITPowerKW * safePUE;

        var loadRatio = Math.Min(1.0, Math.Max(0.05, input.AvgLoadRatio));
        var avgPowerKW = (gpuPeakPowerKW * (0.30 + 0.70 * loadRatio) + totalNodes * serverBasePowerKW * 0.85) * safePUE;
        var dailyHours = Math.Min(24.0, Math.Max(1.0, input.DailyHours));
        var monthlyElectricityRMB = avgPowerKW * dailyHours * 30.0 * Math.Max(0.0, input.ElectricityPricePerKWh);
        var annualElectricityRMB = avgPowerKW * dailyHours * 365.0 * Math.Max(0.0, input.ElectricityPricePerKWh);

        var hardwareCapexWanRMB = totalCards * Math.Max(0.0, input.CardUnitPriceWanRMB) + totalNodes * Math.Max(0.0, input.ServerBasePriceWanRMB);
        var depMonths = Math.Max(1.0, input.DepreciationYears * 12.0);
        var monthlyDepreciationWanRMB = hardwareCapexWanRMB / depMonths;
        var monthlyTotalTCOWanRMB = monthlyDepreciationWanRMB + (monthlyElectricityRMB / 10000.0);

        var monthlyMillionOutputTokens = Math.Max(0.001, (systemOutputTokPerSec * 3600.0 * dailyHours * 30.0 * loadRatio) / 1_000_000.0);
        var costPerMillionOutputTokensRMB = (monthlyTotalTCOWanRMB * 10000.0) / monthlyMillionOutputTokens;

        steps.Add(new FormulaStep(
            "7. 功耗、电费与月度综合 TCO 成本",
            "月度 TCO = (硬件总价 / 折旧月数) + (平均机房功耗 kW × 每日时长 × 30 × 电价)",
            $"({hardwareCapexWanRMB:F1}万 / {depMonths:F0}月) + ({avgPowerKW:F2}kW × {dailyHours:F0}h × 30 × ¥{input.ElectricityPricePerKWh:F2})",
            $"月 TCO {monthlyTotalTCOWanRMB:F2} 万元 · 约 ¥{costPerMillionOutputTokensRMB:F2} / 百万输出Token"));

        // 9. 瓶颈诊断
        string bottleneck;
        if (!fitsInSingleNode && input.DeploymentMode == DeploymentMode.SingleNode)
        {
            bottleneck = "显存容量受限 (OOM)：单台显存预算不足以容纳权重与最终 TP 下的 KV Cache";
        }
        else if (isCrossNodeSingleModel && input.Interconnect.CrossNodeEfficiency < 0.70)
        {
            bottleneck = "跨机互联受限：网络带宽与通信延迟成为主要瓶颈";
        }
        else if (tpotCompMs >= tpotBwMs)
        {
            bottleneck = "计算算力受限 (Compute-Bound)：高并发下矩阵算力打满";
        }
        else if (kvReadGiBPerStep > weightReadGiBPerStep)
        {
            bottleneck = "长上下文 KV 带宽受限：KV Cache 读取流量超过模型权重";
        }
        else
        {
            bottleneck = "显存带宽受限 (Memory-Bound)：典型 LLM Decode 访存瓶颈";
        }

        return new CalculationResult
        {
            WeightMemoryGB = weightGiB,
            WeightIsVerifiedIndex = weightIsVerified,
            KvCacheMemoryGB = kvCacheGiB,
            KvReplicationFactor = kvReplicationFactor,
            EffectiveTP = effectiveTP,
            EffectiveSeqLen = effectiveSeqLen,
            ActivationAndOverheadGB = activationAndOverheadGiB,
            TotalRequiredVRAMGB = totalRequiredVRAMGiB,
            CardsPerNode = cardsPerNode,
            MinCardsByVRAM = minCardsByVRAM,
            RecommendedCardsPerInstance = recommendedCardsPerInstance,
            ReplicaCount = replicaCount,
            TotalCards = totalCards,
            TotalNodes = totalNodes,
            TotalAvailableVRAMGB = totalAvailableVRAMPerInstance,
            BudgetAvailableVRAMGB = budgetAvailableVRAMPerInstance,
            BudgetRemainingVRAMGB = budgetRemainingVRAMPerInstance,
            PhysicalRemainingVRAMGB = physicalRemainingVRAMPerInstance,
            PeakPerCardVRAMGB = peakPerCardVRAMGiB,
            UsablePerCardVRAMGB = usablePerCardGiB,
            IsTightBudget = isTightBudget,
            HasNativeHardwareSupport = hasNativeHardwareSupport,
            VramUtilizationPercent = vramUtilPercent,
            FitsInSingleNode = fitsInSingleNode,
            TopologyRecommendation = topologyRecommendation,
            EstimatedPrefillTokPerSec = prefillTokPerSec,
            EstimatedTTFTms = ttftMs,
            EstimatedDecodePerUserTokPerSec = perUserTokPerSec,
            EstimatedTPOTms = tpotMs,
            EstimatedSystemOutputTokPerSec = systemOutputTokPerSec,
            BottleneckDescription = bottleneck,
            ExecutionPathNote = executionPathNote,
            Warnings = warnings,
            FormulaSteps = steps,
            GpuPeakPowerKW = gpuPeakPowerKW,
            TotalITPowerKW = totalITPowerKW,
            FacilityPowerKW = facilityPowerKW,
            MonthlyElectricityRMB = monthlyElectricityRMB,
            AnnualElectricityRMB = annualElectricityRMB,
            HardwareCapexWanRMB = hardwareCapexWanRMB,
            MonthlyDepreciationWanRMB = monthlyDepreciationWanRMB,
            MonthlyTotalTCOWanRMB = monthlyTotalTCOWanRMB,
            CostPerMillionOutputTokensRMB = costPerMillionOutputTokensRMB
        };
    }

    private static int ComputeTPForTopology(int cards, int cardsPerNode, GPUCardSpec gpu)
    {
        if (cards <= 1) return 1;
        if (cards > cardsPerNode)
        {
            if (cardsPerNode == 8 && gpu.IntraNodeBandwidthGBs <= 128) return 4;
            return Math.Min(cardsPerNode, 16);
        }
        if (cards == 8 && gpu.IntraNodeBandwidthGBs <= 128) return 4;
        if (gpu.DefaultCardsPerNode >= 32) return Math.Min(cards, 16);
        return cards;
    }

    private static int KvReplicationForTP(int tp, int numKVHeads)
    {
        var heads = Math.Max(1, numKVHeads);
        return tp > heads ? (int)Math.Ceiling((double)tp / heads) : 1;
    }

    private static double IntraNodeParallelEfficiency(int cards, GPUCardSpec gpu)
    {
        if (cards <= 1) return gpu.IsDualDiePackage ? 0.94 : 1.0;
        var logicalRanks = gpu.IsDualDiePackage ? cards * 2 : cards;
        if (gpu.IntraNodeBandwidthGBs >= 1200)
            return Math.Max(0.80, 0.97 - 0.003 * (logicalRanks - 1));
        if (gpu.IntraNodeBandwidthGBs >= 700)
            return Math.Max(0.78, 0.96 - 0.008 * (Math.Min(logicalRanks, 32) - 1));
        if (gpu.IntraNodeBandwidthGBs >= 300)
            return Math.Max(0.75, 0.92 - 0.015 * (Math.Min(logicalRanks, 16) - 1));
        return cards >= 8 ? 0.70 : (cards >= 4 ? 0.78 : 0.85);
    }

    private static int NextValidCardCount(int minCards, int cardsPerNode)
    {
        foreach (var v in ValidCardCounts)
        {
            if (v >= minCards && v <= cardsPerNode) return v;
        }
        if (minCards <= cardsPerNode) return cardsPerNode;
        var nodes = (int)Math.Ceiling((double)minCards / cardsPerNode);
        return nodes * cardsPerNode;
    }

    private static string SingleNodeTopologyLabel(int cards, int tp, GPUCardSpec gpu, bool isMoE)
    {
        if (cards == 1)
            return gpu.IsDualDiePackage ? "单机单卡（双 Die · TP=2）" : "单机单卡 (TP=1)";
        if (gpu.DefaultCardsPerNode >= 32)
        {
            var pp = Math.Max(1, cards / Math.Max(1, tp));
            return isMoE
                ? $"超节点单域 {cards} 卡：TP={tp} + EP（柜内全对等高速互联）"
                : $"超节点单域 {cards} 卡：TP={tp} × PP={pp}（柜内高速互联）";
        }
        if (gpu.IsDualDiePackage)
        {
            var dies = cards * 2;
            return isMoE
                ? $"单机 {cards} 卡（{dies} 逻辑 Die）：TP={tp} / DP+EP（vLLM-Ascend A3）"
                : $"单机 {cards} 卡（{dies} 逻辑 Die）：TP={tp}";
        }
        if (cards == 8 && gpu.IntraNodeBandwidthGBs <= 128)
        {
            return isMoE
                ? "单机 8 卡：推荐 TP=4 × PP=2 (+ EP) 对齐双路 NUMA"
                : "单机 8 卡：推荐 TP=4 × PP=2（PCIe 减少跨 NUMA AllReduce）";
        }
        return isMoE
            ? $"单机 {cards} 卡：TP={tp} + EP（专家并行）"
            : $"单机 {cards} 卡：TP={tp}（张量并行）";
    }
}
