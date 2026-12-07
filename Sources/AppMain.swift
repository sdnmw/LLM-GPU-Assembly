import SwiftUI
import AppKit

enum AppTab: String, CaseIterable, Identifiable {
    case calculator = "算力与卡数计算"
    case benchmarks = "DeepSeek V4 Flash 实测卡片"
    case hardware = "国产与 NVIDIA 显卡库"
    case algorithms = "算法与公式说明"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .calculator: return "cpu"
        case .benchmarks: return "gauge.with.dots.needle.67percent"
        case .hardware: return "memorychip"
        case .algorithms: return "function"
        }
    }
}

struct ContentView: View {
    @State private var selectedTab: AppTab = .calculator

    // 共享计算器状态，便于从“公开性能卡片”一键载入
    @State private var selectedModelID: String = "deepseek-v4-flash"
    @State private var selectedGPUID: String = "nv-h20-96"
    @State private var selectedQuant: QuantizationType = .fp4fp8Mixed
    @State private var selectedKVPrecision: KVCachePrecision = .fp8
    @State private var concurrency: Int = 8
    @State private var contextLength: Int = 65536
    @State private var inputTokens: Int = 4096
    @State private var outputTokens: Int = 1024
    @State private var reserveFullContextKV: Bool = false
    @State private var cardsPerNode: Int = 8
    @State private var deploymentMode: DeploymentMode = .singleNode
    @State private var interconnect: InterconnectNetwork = .roce400
    @State private var targetReplicas: Int = 2
    @State private var gpuMemUtil: Double = 0.88
    @State private var importedModels: [LLMModelSpec] = ImportedModelStore.load()

    var body: some View {
        NavigationSplitView {
            List(AppTab.allCases, selection: $selectedTab) { tab in
                Label(tab.rawValue, systemImage: tab.icon)
                    .padding(.vertical, 4)
                    .tag(tab)
            }
            .listStyle(.sidebar)
            .navigationSplitViewColumnWidth(min: 200, ideal: 220, max: 250)
        } detail: {
            switch selectedTab {
            case .calculator:
                CalculatorView(
                    selectedModelID: $selectedModelID,
                    selectedGPUID: $selectedGPUID,
                    selectedQuant: $selectedQuant,
                    selectedKVPrecision: $selectedKVPrecision,
                    concurrency: $concurrency,
                    contextLength: $contextLength,
                    inputTokens: $inputTokens,
                    outputTokens: $outputTokens,
                    reserveFullContextKV: $reserveFullContextKV,
                    cardsPerNode: $cardsPerNode,
                    deploymentMode: $deploymentMode,
                    interconnect: $interconnect,
                    targetReplicas: $targetReplicas,
                    gpuMemUtil: $gpuMemUtil,
                    importedModels: $importedModels
                )
            case .benchmarks:
                BenchmarkCardsView { preset in
                    selectedModelID = preset.linkedModelID
                    selectedGPUID = preset.linkedGPUID
                    selectedQuant = preset.linkedQuant
                    cardsPerNode = preset.linkedCardsPerNode
                    concurrency = preset.linkedConcurrency
                    contextLength = preset.linkedContext
                    deploymentMode = .singleNode
                    selectedTab = .calculator
                }
            case .hardware:
                HardwareCatalogView()
            case .algorithms:
                AlgorithmDocsView()
            }
        }
        .navigationTitle("LLM 算力计算")
        .frame(minWidth: 1020, minHeight: 700)
        .onChange(of: importedModels) { _, newValue in
            ImportedModelStore.save(newValue)
        }
    }
}

@main
struct LLMComputeCalculatorApp: App {
    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup("LLM 算力计算") {
            ContentView()
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1180, height: 780)
    }
}
