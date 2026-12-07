import SwiftUI

enum WorkloadScenario: String, CaseIterable, Identifiable {
    case qaChat = "智能问答 / 对话"
    case ragDify = "RAG / Dify 工作流"
    case codingAgent = "编程 Agent"
    case longDoc = "长文档 / 合同分析"
    case deepThinking = "深度思考推理"
    case ultraLongAgent = "超长多轮 Agent"
    case custom = "自定义参数"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .qaChat: return "bubble.left.and.bubble.right"
        case .ragDify: return "doc.text.magnifyingglass"
        case .codingAgent: return "chevron.left.forwardslash.chevron.right"
        case .longDoc: return "doc.richtext"
        case .deepThinking: return "brain"
        case .ultraLongAgent: return "infinity"
        case .custom: return "slider.horizontal.3"
        }
    }

    var presetValues: (context: Int, input: Int, output: Int, desc: String)? {
        switch self {
        case .qaChat:
            return (16384, 1024, 512, "16K 上下文 · 1K 输入 / 0.5K 输出")
        case .ragDify:
            return (32768, 8192, 1024, "32K 上下文 · 8K 检索上下文输入 / 1K 输出")
        case .codingAgent:
            return (131072, 32768, 4096, "128K 上下文 · 32K 代码仓输入 / 4K 代码生成")
        case .longDoc:
            return (131072, 65536, 2048, "128K 上下文 · 64K 文档输入 / 2K 摘要输出")
        case .deepThinking:
            return (65536, 4096, 8192, "64K 上下文 · 4K 提问 / 8K 思维链长输出")
        case .ultraLongAgent:
            return (524288, 131072, 4096, "512K 上下文 · 128K 多轮轨迹 / 4K 输出")
        case .custom:
            return nil
        }
    }
}

enum TokenUnit: String, CaseIterable, Identifiable {
    case k = "K"
    case tok = "tok"
    var id: String { rawValue }
}

struct CalculatorView: View {
    @Binding var selectedModelID: String
    @Binding var selectedGPUID: String
    @Binding var selectedQuant: QuantizationType
    @Binding var selectedKVPrecision: KVCachePrecision
    @Binding var concurrency: Int
    @Binding var contextLength: Int
    @Binding var inputTokens: Int
    @Binding var outputTokens: Int
    @Binding var reserveFullContextKV: Bool
    @Binding var cardsPerNode: Int
    @Binding var deploymentMode: DeploymentMode
    @Binding var interconnect: InterconnectNetwork
    @Binding var targetReplicas: Int
    @Binding var gpuMemUtil: Double
    @Binding var importedModels: [LLMModelSpec]

    @State private var selectedFamilyFilter: ModelFamily? = nil
    @State private var selectedVendorFilter: GPUVendor? = nil
    @State private var showFormulaTrace: Bool = true
    @State private var showModelHubSheet: Bool = false

    // 场景预设与输入输出单位
    @State private var selectedScenario: WorkloadScenario = .ragDify
    @State private var inputUnit: TokenUnit = .k
    @State private var outputUnit: TokenUnit = .k

    // 成本与功耗参数
    @State private var cardUnitPriceWanRMB: Double = 9.5
    @State private var serverBasePriceWanRMB: Double = 12.0
    @State private var depreciationYears: Double = 3.0
    @State private var electricityPricePerKWh: Double = 0.85
    @State private var pue: Double = 1.35
    @State private var avgLoadRatio: Double = 0.65
    @State private var dailyHours: Double = 24.0

    // 投机解码 (DSpark / MTP) 开关
    @State private var enableSpeculativeDecoding: Bool = false
    @State private var speculativeSpeedup: Double = 2.2

    // 导出反馈提示
    @State private var exportNotice: String? = nil

    private var allModels: [LLMModelSpec] {
        importedModels + CatalogData.models
    }

    private var currentModel: LLMModelSpec {
        allModels.first(where: { $0.id == selectedModelID }) ?? CatalogData.models[0]
    }

    private var currentGPU: GPUCardSpec {
        CatalogData.gpus.first(where: { $0.id == selectedGPUID }) ?? CatalogData.gpus[0]
    }

    private var filteredModels: [LLMModelSpec] {
        if let fam = selectedFamilyFilter {
            return allModels.filter { $0.family == fam }
        }
        return allModels
    }

    private var filteredGPUs: [GPUCardSpec] {
        if let ven = selectedVendorFilter {
            return CatalogData.gpus.filter { $0.vendor == ven }
        }
        return CatalogData.gpus
    }

    private var currentInput: ComputeInput {
        ComputeInput(
            model: currentModel,
            quantization: selectedQuant,
            kvPrecision: selectedKVPrecision,
            gpu: currentGPU,
            concurrency: concurrency,
            contextLength: contextLength,
            inputTokens: inputTokens,
            outputTokens: outputTokens,
            reserveFullContextKV: reserveFullContextKV,
            cardsPerNode: cardsPerNode,
            deploymentMode: deploymentMode,
            interconnect: interconnect,
            targetReplicas: targetReplicas,
            gpuMemoryUtilization: gpuMemUtil,
            enableSpeculativeDecoding: enableSpeculativeDecoding,
            speculativeSpeedup: speculativeSpeedup,
            cardUnitPriceWanRMB: cardUnitPriceWanRMB,
            serverBasePriceWanRMB: serverBasePriceWanRMB,
            depreciationYears: depreciationYears,
            electricityPricePerKWh: electricityPricePerKWh,
            pue: pue,
            avgLoadRatio: avgLoadRatio,
            dailyHours: dailyHours
        )
    }

    private var result: CalculationResult {
        ComputeEngine.calculate(currentInput)
    }

    private let contextPresets: [(String, Int)] = [
        ("4K", 4096), ("8K", 8192), ("16K", 16384),
        ("32K", 32768), ("64K", 65536), ("128K", 131072),
        ("256K", 262144), ("512K", 524288), ("1M", 1048576)
    ]

    private var inputDisplayValue: Binding<Double> {
        Binding(
            get: {
                inputUnit == .k ? Double(inputTokens) / 1024.0 : Double(inputTokens)
            },
            set: { newVal in
                let clamped = max(0.0625, newVal)
                let raw = inputUnit == .k ? Int(round(clamped * 1024.0)) : Int(round(clamped))
                inputTokens = max(16, min(1_048_576, raw))
                selectedScenario = .custom
            }
        )
    }

    private var outputDisplayValue: Binding<Double> {
        Binding(
            get: {
                outputUnit == .k ? Double(outputTokens) / 1024.0 : Double(outputTokens)
            },
            set: { newVal in
                let clamped = max(0.0625, newVal)
                let raw = outputUnit == .k ? Int(round(clamped * 1024.0)) : Int(round(clamped))
                outputTokens = max(16, min(262_144, raw))
                selectedScenario = .custom
            }
        )
    }

    var body: some View {
        HSplitView {
            // 左侧：参数配置面板（严格约束水平宽度，防止溢出裁切）
            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 14) {
                    modelConfigSection
                    quantConfigSection
                    workloadConfigSection
                    hardwareConfigSection
                    deploymentConfigSection
                    tcoConfigSection
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minWidth: 390, idealWidth: 430, maxWidth: 500)
            .background(Color(nsColor: .windowBackgroundColor))

            // 右侧：实时计算结果看板
            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 16) {
                    if let notice = exportNotice {
                        HStack {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundColor(.green)
                            Text(notice)
                                .font(.caption)
                                .lineLimit(2)
                            Spacer()
                            Button("关闭") { exportNotice = nil }
                                .buttonStyle(.plain)
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        .padding(10)
                        .background(Color.green.opacity(0.12))
                        .cornerRadius(8)
                    }

                    summaryHeroCard
                    if !result.warnings.isEmpty {
                        warningsCard
                    }
                    vramBreakdownCard
                    performanceEstimateCard
                    tcoAndPowerCard
                    formulaTraceCard
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minWidth: 520)
            .background(Color(nsColor: .underPageBackgroundColor))
        }
        .onChange(of: selectedGPUID) { _, newID in
            if let gpu = CatalogData.gpus.first(where: { $0.id == newID }) {
                cardUnitPriceWanRMB = gpu.defaultReferencePriceWanRMB
                // 切换卡型时始终同步为该卡型的默认节点卡数（如从 4 卡工作站切回 8 卡 H20 自动恢复 8 卡）
                cardsPerNode = gpu.defaultCardsPerNode
                // 若当前量化不被新卡原生支持，且当前模型有新卡原生支持的已核验权重包（如昇腾 910B/C 的 W8A8），自动切换
                if (selectedQuant.requiresFP4Hardware && !gpu.supportsNativeFP4) || (selectedQuant.requiresFP8Hardware && !gpu.supportsNativeFP8) {
                    if gpu.vendor == .huawei && !gpu.supportsNativeFP8 && currentModel.verifiedCheckpointGiB[.int8] != nil {
                        selectedQuant = .int8
                    }
                }
            }
        }
        .onChange(of: selectedModelID) { _, newID in
            if let model = allModels.first(where: { $0.id == newID }) {
                if let prefQuant = model.preferredQuant {
                    selectedQuant = prefQuant
                } else if let matchedVerified = bestVerifiedQuant(for: model, gpu: currentGPU) {
                    selectedQuant = matchedVerified
                } else if selectedQuant == .fp4fp8Mixed {
                    // 切出 DeepSeek-V4 系列时，不沿用 DS-V4 专属混合精度
                    selectedQuant = currentGPU.supportsNativeFP8 ? .fp8 : .int8
                }
            }
        }
        .sheet(isPresented: $showModelHubSheet) {
            ModelHubPickerView { spec, detectedQuant in
                importedModels.removeAll { $0.id == spec.id }
                importedModels.insert(spec, at: 0)
                selectedFamilyFilter = nil
                selectedModelID = spec.id
                selectedQuant = detectedQuant
                exportNotice = "已导入官方模型「\(spec.name)」，并自动锁定其官方真实权重 (\(detectedQuant.shortLabel)) 计算卡数"
            }
        }
    }

    // MARK: - Left Panel Sections

    private var modelConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                // 从 Hugging Face / ModelScope 在线选模型入口
                Button {
                    showModelHubSheet = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "globe.asia.australia.fill")
                        Text("从 Hugging Face / ModelScope 选模型")
                            .font(.caption.bold())
                        Spacer()
                        Text("实测权重")
                            .font(.caption2)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.white.opacity(0.22))
                            .cornerRadius(4)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 5)
                    .padding(.horizontal, 8)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)

                HStack {
                    Text("模型系列筛选")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Spacer()
                    Picker("", selection: $selectedFamilyFilter) {
                        Text("全部系列").tag(ModelFamily?.none)
                        ForEach(ModelFamily.allCases) { fam in
                            Text(fam.rawValue).tag(Optional(fam))
                        }
                    }
                    .labelsHidden()
                    .frame(width: 175)
                    .onChange(of: selectedFamilyFilter) { _, _ in
                        if !filteredModels.contains(where: { $0.id == selectedModelID }),
                           let first = filteredModels.first {
                            selectedModelID = first.id
                        }
                    }
                }

                Picker("部署模型", selection: $selectedModelID) {
                    ForEach(filteredModels) { m in
                        Text("\(m.name)").tag(m.id)
                    }
                }
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)

                VStack(alignment: .leading, spacing: 5) {
                    HStack {
                        Label(currentModel.architectureSummary, systemImage: "cpu")
                            .font(.caption)
                            .foregroundColor(.accentColor)
                            .lineLimit(2)
                        Spacer(minLength: 4)
                        Text("上限 \(formatTokens(currentModel.maxContextTokens))")
                            .font(.caption2)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.12))
                            .cornerRadius(4)
                    }
                    Text("注意力机制：\(currentModel.attentionType.rawValue)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Text(currentModel.nativeQuantNote)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    if currentModel.family == .remote {
                        HStack(spacing: 8) {
                            if let url = URL(string: currentModel.sourceURL) {
                                Link(destination: url) {
                                    Label("查看官方仓库", systemImage: "arrow.up.right.square")
                                        .font(.caption2)
                                }
                            }
                            Spacer()
                            Button(role: .destructive) {
                                let removingID = currentModel.id
                                importedModels.removeAll { $0.id == removingID }
                                selectedModelID = allModels.first?.id ?? CatalogData.models[0].id
                            } label: {
                                Label("移除此导入模型", systemImage: "trash")
                                    .font(.caption2)
                            }
                            .buttonStyle(.plain)
                            .foregroundColor(.red)
                        }
                        .padding(.top, 2)
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color(nsColor: .controlBackgroundColor))
                .cornerRadius(6)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("1. 主流大模型选型", systemImage: "brain.head.profile")
                .font(.headline)
        }
    }

    private var quantConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                Picker("权重量化", selection: $selectedQuant) {
                    ForEach(QuantizationType.allCases) { q in
                        Text(q.rawValue).tag(q)
                    }
                }
                .pickerStyle(.menu)

                Picker("KV Cache 精度", selection: $selectedKVPrecision) {
                    ForEach(KVCachePrecision.allCases) { kv in
                        Text(kv.rawValue).tag(kv)
                    }
                }
                .pickerStyle(.menu)

                HStack {
                    Text("单卡显存利用率上限")
                        .font(.caption)
                    Spacer()
                    Text("\(Int(gpuMemUtil * 100))%")
                        .font(.caption.monospacedDigit())
                        .bold()
                }
                Slider(value: $gpuMemUtil, in: 0.70...0.95, step: 0.01)

                if currentModel.supportsSpeculativeDecoding {
                    Divider()
                    Toggle("启用投机解码加速 (DSpark / MTP)", isOn: $enableSpeculativeDecoding)
                        .font(.caption)
                    if enableSpeculativeDecoding {
                        HStack {
                            Text("单路预期解码提速")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                            Spacer()
                            Text(String(format: "%.1f× (随并发自动衰减)", speculativeSpeedup))
                                .font(.caption2.monospacedDigit())
                                .bold()
                        }
                        Slider(value: $speculativeSpeedup, in: 1.4...3.5, step: 0.1)
                    }
                }
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("2. 量化与显存策略", systemImage: "slider.horizontal.3")
                .font(.headline)
        }
    }

    private var workloadConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                // 场景预设网格（自适应换行，不撑宽面板）
                VStack(alignment: .leading, spacing: 6) {
                    Text("业务场景快速预设")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)], spacing: 6) {
                        ForEach(WorkloadScenario.allCases.filter { $0 != .custom }) { scenario in
                            let isSelected = (selectedScenario == scenario)
                            Button {
                                applyScenario(scenario)
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: scenario.icon)
                                        .font(.caption2)
                                    Text(scenario.rawValue)
                                        .font(.caption)
                                        .lineLimit(1)
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 6)
                                .frame(maxWidth: .infinity)
                                .background(isSelected ? Color.accentColor.opacity(0.20) : Color(nsColor: .controlBackgroundColor))
                                .foregroundColor(isSelected ? .accentColor : .primary)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6)
                                        .stroke(isSelected ? Color.accentColor : Color.gray.opacity(0.25), lineWidth: 1)
                                )
                                .cornerRadius(6)
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    if let preset = selectedScenario.presetValues {
                        Text("当前预设：\(preset.desc)")
                            .font(.caption2)
                            .foregroundColor(.accentColor)
                    } else {
                        Text("当前模式：自定义上下文与输入输出长度")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                }

                Divider()

                // 并发数（支持直接输入数字 + 步进器 + 滑块）
                HStack(spacing: 8) {
                    Text("并发访问数量")
                        .font(.subheadline)
                    Spacer()
                    TextField(
                        "并发",
                        value: Binding(
                            get: { concurrency },
                            set: { concurrency = max(1, min(4096, $0)) }
                        ),
                        format: .number
                    )
                    .textFieldStyle(.roundedBorder)
                    .multilineTextAlignment(.trailing)
                    .frame(width: 68)
                    Text("路")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                    Stepper("", value: $concurrency, in: 1...4096)
                        .labelsHidden()
                }
                Slider(
                    value: Binding(
                        get: { Double(min(concurrency, 256)) },
                        set: { concurrency = Int($0) }
                    ),
                    in: 1...256,
                    step: 1
                )

                // 上下文窗口上限：改用 3×3 网格按钮，彻底解决撑宽裁切问题
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("上下文窗口上限")
                            .font(.subheadline)
                        Spacer()
                        Text("\(formatTokens(contextLength)) (\(contextLength) tok)")
                            .font(.caption.monospacedDigit())
                            .foregroundColor(.secondary)
                    }

                    LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 5), count: 5), spacing: 5) {
                        ForEach(contextPresets, id: \.1) { item in
                            let active = (contextLength == item.1)
                            Button {
                                contextLength = item.1
                                selectedScenario = .custom
                            } label: {
                                Text(item.0)
                                    .font(.caption.monospacedDigit().weight(active ? .semibold : .regular))
                                    .frame(maxWidth: .infinity)
                                    .padding(.vertical, 5)
                                    .background(active ? Color.accentColor : Color(nsColor: .controlBackgroundColor))
                                    .foregroundColor(active ? .white : .primary)
                                    .cornerRadius(5)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }

                // 输入/输出长度（支持 K 与 tok 单位切换）
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("平均输入 (Input)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            Spacer()
                            Picker("", selection: $inputUnit) {
                                ForEach(TokenUnit.allCases) { u in
                                    Text(u.rawValue).tag(u)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 72)
                        }
                        HStack(spacing: 4) {
                            TextField("输入", value: inputDisplayValue, format: .number.precision(.fractionLength(inputUnit == .k ? 1 : 0)))
                                .textFieldStyle(.roundedBorder)
                            Text(inputUnit.rawValue)
                                .font(.caption.bold())
                                .foregroundColor(.secondary)
                                .frame(width: 24, alignment: .leading)
                        }
                        Text("= \(inputTokens) tokens")
                            .font(.caption2.monospacedDigit())
                            .foregroundColor(.secondary)
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("平均输出 (Output)")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            Spacer()
                            Picker("", selection: $outputUnit) {
                                ForEach(TokenUnit.allCases) { u in
                                    Text(u.rawValue).tag(u)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.segmented)
                            .frame(width: 72)
                        }
                        HStack(spacing: 4) {
                            TextField("输出", value: outputDisplayValue, format: .number.precision(.fractionLength(outputUnit == .k ? 1 : 0)))
                                .textFieldStyle(.roundedBorder)
                            Text(outputUnit.rawValue)
                                .font(.caption.bold())
                                .foregroundColor(.secondary)
                                .frame(width: 24, alignment: .leading)
                        }
                        Text("= \(outputTokens) tokens")
                            .font(.caption2.monospacedDigit())
                            .foregroundColor(.secondary)
                    }
                }

                Toggle("按满上下文窗口预留 KV 显存（更保守）", isOn: Binding(
                    get: { reserveFullContextKV },
                    set: { reserveFullContextKV = $0; selectedScenario = .custom }
                ))
                    .font(.caption)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("3. 业务场景、并发与输入输出", systemImage: "waveform.path.ecg")
                .font(.headline)
        }
    }

    private var hardwareConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("厂商筛选 (共 \(CatalogData.gpus.count) 款)")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Spacer()
                    Picker("", selection: $selectedVendorFilter) {
                        Text("全部厂商 (\(CatalogData.gpus.count))").tag(GPUVendor?.none)
                        ForEach(GPUVendor.allCases) { v in
                            Text(v.rawValue).tag(Optional(v))
                        }
                    }
                    .labelsHidden()
                    .frame(width: 185)
                    .onChange(of: selectedVendorFilter) { _, _ in
                        if !filteredGPUs.contains(where: { $0.id == selectedGPUID }),
                           let first = filteredGPUs.first {
                            selectedGPUID = first.id
                        }
                    }
                }

                Picker("算力卡型号", selection: $selectedGPUID) {
                    ForEach(filteredGPUs) { g in
                        Text("\(g.name)").tag(g.id)
                    }
                }
                .pickerStyle(.menu)

                HStack(spacing: 8) {
                    specPill(title: "单卡显存", value: "\(Int(currentGPU.vramGB)) GB")
                    specPill(title: "显存带宽", value: "\(Int(currentGPU.memoryBandwidthGBs)) GB/s")
                    specPill(title: "FP16 算力", value: "\(Int(currentGPU.fp16TFLOPS)) T")
                }

                Text("机内互联：\(currentGPU.intraNodeInterconnect) · TDP \(currentGPU.tdpWatts)W")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("4. 加速卡 / GPU 选型", systemImage: "memorychip")
                .font(.headline)
        }
    }

    private var deploymentConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                Picker("部署模式", selection: $deploymentMode) {
                    ForEach(DeploymentMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.radioGroup)

                HStack {
                    Text("单台 / 单超节点卡数")
                        .font(.caption)
                    Spacer()
                    Picker("", selection: $cardsPerNode) {
                        Text("4 卡机").tag(4)
                        Text("8 卡机").tag(8)
                        Text("16 卡机").tag(16)
                        Text("40 卡超节点").tag(40)
                        Text("64 卡超节点").tag(64)
                        Text("72 卡超节点").tag(72)
                        Text("640 卡整柜").tag(640)
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(width: 150)
                }

                if deploymentMode == .multiNodeDistributed {
                    Divider()
                    Picker("跨机互联网络", selection: $interconnect) {
                        ForEach(InterconnectNetwork.allCases) { net in
                            Text(net.rawValue).tag(net)
                        }
                    }
                    .pickerStyle(.menu)
                    Text(interconnect.protocolSummary)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }

                if deploymentMode == .multiNodeReplica {
                    Divider()
                    HStack {
                        Text("目标副本数量（最低）")
                            .font(.caption)
                        Spacer()
                        Stepper("\(targetReplicas) 个副本", value: $targetReplicas, in: 1...32)
                            .font(.caption.monospacedDigit())
                    }
                    Text("多副本模式按单台（或单实例）独立承载模型，通过网关负载均衡实现高并发线性扩展，无跨机模型切分通信损耗。")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("5. 单机 / 多机与互联配置", systemImage: "server.rack")
                .font(.headline)
        }
    }

    private var tcoConfigSection: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("单卡参考价 (万元)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        TextField("单卡价", value: $cardUnitPriceWanRMB, format: .number.precision(.fractionLength(1)))
                            .textFieldStyle(.roundedBorder)
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        Text("整机底座价 (万元/台)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        TextField("底座价", value: $serverBasePriceWanRMB, format: .number.precision(.fractionLength(1)))
                            .textFieldStyle(.roundedBorder)
                    }
                }

                HStack(spacing: 10) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text("工业电价 (元/度)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        TextField("电价", value: $electricityPricePerKWh, format: .number.precision(.fractionLength(2)))
                            .textFieldStyle(.roundedBorder)
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        Text("机房 PUE")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        TextField("PUE", value: $pue, format: .number.precision(.fractionLength(2)))
                            .textFieldStyle(.roundedBorder)
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        Text("折旧 (年)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        TextField("折旧", value: $depreciationYears, format: .number.precision(.fractionLength(0)))
                            .textFieldStyle(.roundedBorder)
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("平均业务负载率")
                            .font(.caption)
                        Spacer()
                        Text("\(Int(avgLoadRatio * 100))% · 每日 \(Int(dailyHours))h")
                            .font(.caption.monospacedDigit())
                            .bold()
                    }
                    Slider(value: $avgLoadRatio, in: 0.15...1.0, step: 0.05)
                }

                Text("提示：单卡价格已按所选型号预填市场参考估值，可根据实际采购报价修改。")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            Label("6. 成本、功耗与电费参数", systemImage: "bolt.badge.clock")
                .font(.headline)
        }
    }

    // MARK: - Right Panel Cards

    private var summaryHeroCard: some View {
        let isOOM = (deploymentMode == .singleNode && !result.fitsInSingleNode)
        let highlightAccent: Color = isOOM ? .red : .blue
        return VStack(alignment: .leading, spacing: 14) {
            // 顶部：模型标题 + 操作按钮 + 状态标签
            HStack(alignment: .center, spacing: 8) {
                Text(currentModel.name)
                    .font(.title2.bold())
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                Spacer(minLength: 8)
                HStack(spacing: 6) {
                    Button {
                        exportMarkdown()
                    } label: {
                        Label("Markdown", systemImage: "doc.text")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .fixedSize()

                    Button {
                        exportCSV()
                    } label: {
                        Label("CSV", systemImage: "tablecells")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .fixedSize()

                    Text(isOOM ? "单机显存不足" : (result.isTightBudget ? "显存临界可行" : "显存预算满足"))
                        .font(.caption.bold())
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(isOOM ? Color.red.opacity(0.16) : (result.isTightBudget ? Color.orange.opacity(0.18) : Color.green.opacity(0.16)))
                        .foregroundColor(isOOM ? .red : (result.isTightBudget ? .orange : .green))
                        .cornerRadius(6)
                        .fixedSize()
                }
            }

            // 高亮显卡与推荐卡数横幅（一眼看清“需要几张 + 什么显卡”）
            HStack(alignment: .center, spacing: 12) {
                ZStack {
                    RoundedRectangle(cornerRadius: 10)
                        .fill(highlightAccent.opacity(0.18))
                        .frame(width: 44, height: 44)
                    Image(systemName: "memorychip.fill")
                        .font(.title2)
                        .foregroundColor(highlightAccent)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text("\(result.totalCards) 张 ×")
                            .font(.title2.bold().monospacedDigit())
                            .foregroundColor(highlightAccent)
                        Text(currentGPU.name)
                            .font(.title3.bold())
                            .foregroundColor(.primary)
                            .lineLimit(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    HStack(spacing: 6) {
                        heroTag(text: "\(Int(currentGPU.vramGB)) GiB \(currentGPU.memoryType)", color: highlightAccent)
                        heroTag(text: selectedQuant.shortLabel, color: .purple)
                        heroTag(text: result.hasNativeHardwareSupport ? "硬件原生路径" : "反量化兼容路径", color: result.hasNativeHardwareSupport ? .green : .orange)
                        heroTag(text: "理论估算 · 待实机验证", color: .secondary)
                    }
                    Text("窗口 \(formatTokens(contextLength)) · 每路预留 \(result.effectiveSeqLen) tok\(reserveFullContextKV ? "（满窗预留）" : "") · 共 \(concurrency) 路并发")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                LinearGradient(
                    colors: [highlightAccent.opacity(0.14), highlightAccent.opacity(0.05)],
                    startPoint: .leading,
                    endPoint: .trailing
                )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(highlightAccent.opacity(0.45), lineWidth: 1.5)
            )
            .cornerRadius(10)

            // 核心指标网格（采用自适应列宽，防止数值被截断）
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                heroMetricBox(
                    title: "推荐总卡数",
                    value: "\(result.totalCards) 张",
                    sub: "显存下限 \(result.minCardsByVRAM) 张/实例",
                    accent: highlightAccent
                )
                heroMetricBox(
                    title: "服务器台数",
                    value: "\(result.totalNodes) 台",
                    sub: "每台 \(result.cardsPerNode) 卡 · \(result.replicaCount) 副本",
                    accent: .indigo
                )
                heroMetricBox(
                    title: "单实例显存需求",
                    value: String(format: "%.1f GiB", result.totalRequiredVRAMGB),
                    sub: String(format: "占可用 %.1f%% (共 %.0f GiB)", result.vramUtilizationPercent, result.totalAvailableVRAMGB),
                    accent: result.vramUtilizationPercent > 90 ? .orange : .teal
                )
            }

            HStack(spacing: 10) {
                heroMetricBox(
                    title: "单路吞吐 (单用户)",
                    value: String(format: "%.1f tok/s", result.estimatedDecodePerUserTokPerSec),
                    sub: String(format: "预估 TPOT %.1f ms · 首字 TTFT %@", result.estimatedTPOTms, formatMs(result.estimatedTTFTms)),
                    accent: .cyan
                )
                heroMetricBox(
                    title: "并发总吞吐 (系统总计)",
                    value: String(format: "%.0f tok/s", result.estimatedSystemOutputTokPerSec),
                    sub: "\(concurrency) 路并发总输出 · \(currentGPU.vendor.rawValue)",
                    accent: .purple
                )
            }

            HStack(spacing: 8) {
                Image(systemName: "network")
                    .foregroundColor(.accentColor)
                Text("推荐部署拓扑：\(result.topologyRecommendation)")
                    .font(.subheadline.weight(.medium))
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.accentColor.opacity(0.08))
            .cornerRadius(8)
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
        .shadow(color: .black.opacity(0.05), radius: 4, y: 2)
    }

    private func heroTag(text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.bold())
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.14))
            .foregroundColor(color)
            .cornerRadius(4)
            .lineLimit(1)
    }

    private var warningsCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("部署兼容性与风险提示", systemImage: "exclamationmark.triangle.fill")
                .font(.subheadline.bold())
                .foregroundColor(.orange)
            ForEach(result.warnings, id: \.self) { warn in
                Text("• \(warn)")
                    .font(.caption)
                    .foregroundColor(.primary)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.orange.opacity(0.35), lineWidth: 1))
        .cornerRadius(10)
    }

    private var vramBreakdownCard: some View {
        let totalCap = max(result.totalAvailableVRAMGB, result.totalRequiredVRAMGB)
        let wRatio = result.weightMemoryGB / totalCap
        let kvRatio = result.kvCacheMemoryGB / totalCap
        let actRatio = result.activationAndOverheadGB / totalCap

        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("单实例显存拆解（统一二进制 GiB）", systemImage: "chart.bar.xaxis")
                    .font(.headline)
                if result.weightIsVerifiedIndex {
                    Text("已核验权重包索引")
                        .font(.caption2.bold())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.green.opacity(0.15))
                        .foregroundColor(.green)
                        .cornerRadius(4)
                }
                Spacer()
                Text(String(format: "%.1f / %.0f GiB", result.totalRequiredVRAMGB, result.totalAvailableVRAMGB))
                    .font(.subheadline.monospacedDigit())
                    .foregroundColor(.secondary)
            }

            GeometryReader { geo in
                HStack(spacing: 2) {
                    Rectangle()
                        .fill(Color.blue)
                        .frame(width: max(4, geo.size.width * wRatio))
                    Rectangle()
                        .fill(Color.green)
                        .frame(width: max(2, geo.size.width * kvRatio))
                    Rectangle()
                        .fill(Color.orange)
                        .frame(width: max(2, geo.size.width * actRatio))
                    Spacer(minLength: 0)
                }
                .frame(height: 22)
                .background(Color.gray.opacity(0.18))
                .cornerRadius(6)
            }
            .frame(height: 22)

            HStack(spacing: 16) {
                legendItem(color: .blue, label: "模型权重", value: String(format: "%.2f GiB", result.weightMemoryGB))
                legendItem(color: .green, label: result.kvReplicationFactor > 1 ? "KV Cache (TP=\(result.effectiveTP) · \(result.kvReplicationFactor)x)" : "KV Cache", value: String(format: "%.2f GiB", result.kvCacheMemoryGB))
                legendItem(color: .orange, label: "激活/Graph开销", value: String(format: "%.2f GiB", result.activationAndOverheadGB))
                legendItem(color: result.budgetRemainingVRAMGB < 0 ? .red : (result.isTightBudget ? .orange : .teal), label: "预算内余量(\(Int(gpuMemUtil * 100))%)", value: String(format: "%.2f GiB", result.budgetRemainingVRAMGB))
                legendItem(color: .gray.opacity(0.4), label: "物理余量", value: String(format: "%.2f GiB", max(0, result.physicalRemainingVRAMGB)))
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
    }

    private var performanceEstimateCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("理论性能估算（芯片与路径校准 Roofline）", systemImage: "speedometer")
                    .font(.headline)
                Spacer()
                Text(enableSpeculativeDecoding && currentModel.supportsSpeculativeDecoding ? "已计入 DSpark/MTP 加速" : "未含投机解码加速 · 跨芯对比请看实测卡片")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }

            // 明确拆分：TTFT | TPOT | 单路吞吐 | 并发吞吐
            HStack(spacing: 12) {
                perfBox(
                    title: "预估 TTFT (首字延迟)",
                    value: formatMs(result.estimatedTTFTms),
                    detail: String(format: "Prefill ~%.0f tok/s", result.estimatedPrefillTokPerSec)
                )
                perfBox(
                    title: "预估 TPOT (单字延迟)",
                    value: String(format: "%.1f ms", result.estimatedTPOTms),
                    detail: "每 Token 解码间隔"
                )
                perfBox(
                    title: "单路吞吐 (单用户)",
                    value: String(format: "%.1f tok/s", result.estimatedDecodePerUserTokPerSec),
                    detail: "单请求流式输出速率"
                )
                perfBox(
                    title: "并发吞吐 (总计)",
                    value: String(format: "%.0f tok/s", result.estimatedSystemOutputTokPerSec),
                    detail: "\(concurrency) 并发系统总输出"
                )
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Image(systemName: "cpu.fill")
                        .foregroundColor(.secondary)
                    Text("执行路径：\(result.executionPathNote)")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                HStack(spacing: 6) {
                    Image(systemName: "stethoscope")
                        .foregroundColor(.secondary)
                    Text("瓶颈诊断：\(result.bottleneckDescription)")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
    }

    private var tcoAndPowerCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("功耗、电费与 TCO 成本测算", systemImage: "yensign.circle")
                    .font(.headline)
                Spacer()
                Text(String(format: "PUE %.2f · 电价 ¥%.2f/度 · %d年折旧", pue, electricityPricePerKWh, Int(depreciationYears)))
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }

            HStack(spacing: 12) {
                perfBox(
                    title: "机房总供电需求 (含PUE)",
                    value: String(format: "%.2f kW", result.facilityPowerKW),
                    detail: String(format: "GPU %.1f kW · IT %.1f kW", result.gpuPeakPowerKW, result.totalITPowerKW)
                )
                perfBox(
                    title: "预估电费 (月 / 年)",
                    value: String(format: "¥%.0f / 月", result.monthlyElectricityRMB),
                    detail: String(format: "约 ¥%.1f 万 / 年", result.annualElectricityRMB / 10000.0)
                )
                perfBox(
                    title: "硬件总投入 / 月度 TCO",
                    value: String(format: "%.2f 万/月", result.monthlyTotalTCOWanRMB),
                    detail: String(format: "硬件 CapEx %.1f 万 (折旧 %.2f 万)", result.hardwareCapexWanRMB, result.monthlyDepreciationWanRMB)
                )
                perfBox(
                    title: "百万输出 Token 成本",
                    value: String(format: "¥%.2f / 1M", result.costPerMillionOutputTokensRMB),
                    detail: "按 \(Int(avgLoadRatio * 100))% 负载率折算"
                )
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
    }

    private var formulaTraceCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            DisclosureGroup(isExpanded: $showFormulaTrace) {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(result.formulaSteps) { step in
                        VStack(alignment: .leading, spacing: 3) {
                            HStack {
                                Text(step.title)
                                    .font(.caption.bold())
                                Spacer()
                                Text(step.result)
                                    .font(.caption.monospacedDigit().bold())
                                    .foregroundColor(.accentColor)
                            }
                            Text("公式：\(step.formula)")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                            Text("代入：\(step.substituted)")
                                .font(.caption2.monospaced())
                                .foregroundColor(.primary.opacity(0.85))
                        }
                        .padding(8)
                        .background(Color(nsColor: .windowBackgroundColor))
                        .cornerRadius(6)
                    }
                }
                .padding(.top, 8)
            } label: {
                Label("本次计算具体算法与公式代入（可展开/收起）", systemImage: "function")
                    .font(.headline)
            }
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(12)
    }

    // MARK: - Actions

    private func bestVerifiedQuant(for model: LLMModelSpec, gpu: GPUCardSpec) -> QuantizationType? {
        let priority: [QuantizationType] = gpu.supportsNativeFP4
            ? [.fp4fp8Mixed, .nvfp4, .fp8, .int8, .bf16]
            : (gpu.supportsNativeFP8 ? [.fp8, .fp4fp8Mixed, .int8, .bf16] : [.int8, .bf16, .fp8, .fp4fp8Mixed])
        for q in priority {
            if model.verifiedCheckpointGiB[q] != nil {
                return q
            }
        }
        return model.verifiedCheckpointGiB.keys.first
    }

    private func applyScenario(_ scenario: WorkloadScenario) {
        selectedScenario = scenario
        if let preset = scenario.presetValues {
            contextLength = preset.context
            inputTokens = preset.input
            outputTokens = preset.output
            inputUnit = .k
            outputUnit = .k
        }
    }

    private func exportMarkdown() {
        let md = ReportExporter.generateMarkdown(input: currentInput, result: result)
        let safeModel = currentModel.id
        let safeGPU = currentGPU.id
        if let url = ReportExporter.saveFile(content: md, suggestedName: "LLM选型报告_\(safeModel)_\(safeGPU).md", fileExtension: "md") {
            exportNotice = "已导出 Markdown 报告：\(url.path)"
        }
    }

    private func exportCSV() {
        let csv = ReportExporter.generateCSV(input: currentInput, result: result)
        let safeModel = currentModel.id
        let safeGPU = currentGPU.id
        if let url = ReportExporter.saveFile(content: csv, suggestedName: "LLM选型数据_\(safeModel)_\(safeGPU).csv", fileExtension: "csv") {
            exportNotice = "已导出 CSV 数据表：\(url.path)"
        }
    }

    // MARK: - Helpers

    private func specPill(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundColor(.secondary)
            Text(value)
                .font(.caption.bold().monospacedDigit())
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(7)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(6)
    }

    private func heroMetricBox(title: String, value: String, sub: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundColor(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.title3.bold().monospacedDigit())
                .foregroundColor(accent)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(sub)
                .font(.caption2)
                .foregroundColor(.secondary)
                .lineLimit(1)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .windowBackgroundColor))
        .cornerRadius(8)
    }

    private func legendItem(color: Color, label: String, value: String) -> some View {
        HStack(spacing: 6) {
            Circle().fill(color).frame(width: 9, height: 9)
            VStack(alignment: .leading, spacing: 1) {
                Text(label).font(.caption2).foregroundColor(.secondary)
                Text(value).font(.caption.bold().monospacedDigit())
            }
        }
    }

    private func perfBox(title: String, value: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundColor(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.title3.bold().monospacedDigit())
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            Text(detail)
                .font(.caption2)
                .foregroundColor(.secondary)
                .lineLimit(1)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .windowBackgroundColor))
        .cornerRadius(8)
    }

    private func formatTokens(_ count: Int) -> String {
        if count >= 1_000_000 { return "1M" }
        return "\(count / 1024)K"
    }

    private func formatMs(_ ms: Double) -> String {
        if ms >= 1000 {
            return String(format: "%.2f s", ms / 1000.0)
        }
        return String(format: "%.0f ms", ms)
    }
}
