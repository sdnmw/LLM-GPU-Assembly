import SwiftUI

struct ModelHubPickerView: View {
    @Environment(\.dismiss) private var dismiss

    let onImport: (LLMModelSpec, QuantizationType) -> Void

    @State private var selectedSource: ModelHubSource = .modelScope
    @State private var searchText: String = ""
    @State private var isSearching: Bool = false
    @State private var searchError: String? = nil
    @State private var searchResults: [RemoteModelSearchItem] = []

    @State private var selectedRepoID: String? = nil
    @State private var isInspecting: Bool = false
    @State private var inspectError: String? = nil
    @State private var inspection: RemoteModelInspection? = nil
    @State private var selectedGGUFPath: String = ""

    private let popularRepos: [(label: String, repoID: String)] = [
        ("DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Flash-0731"),
        ("Qwen3-32B", "Qwen/Qwen3-32B"),
        ("Qwen3-235B-A22B-FP8", "Qwen/Qwen3-235B-A22B-FP8"),
        ("Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-72B-Instruct"),
        ("GLM-4.5-Air", "ZhipuAI/GLM-4.5-Air"),
        ("Kimi-K2-Instruct", "moonshotai/Kimi-K2-Instruct")
    ]

    var body: some View {
        VStack(spacing: 0) {
            headerBar
            Divider()
            searchToolbar
            Divider()
            HSplitView {
                resultsListPane
                    .frame(minWidth: 270, idealWidth: 310, maxWidth: 380)
                inspectorPane
                    .frame(minWidth: 420, idealWidth: 490)
            }
            Divider()
            footerBar
        }
        .frame(minWidth: 780, idealWidth: 860, minHeight: 580, idealHeight: 640)
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack {
            VStack(alignment: .leading, spacing: 3) {
                Label("从 Hugging Face / ModelScope 导入官方模型", systemImage: "globe.asia.australia")
                    .font(.headline)
                Text("自动拉取官方仓库真实权重体积（model.safetensors.index.json / .safetensors / .gguf）与 config.json 架构参数，精准算卡。")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            Spacer()
            Button {
                dismiss()
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.title3)
                    .foregroundColor(.secondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Search Toolbar

    private var searchToolbar: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Picker("模型源", selection: $selectedSource) {
                    ForEach(ModelHubSource.allCases) { src in
                        Text(src.rawValue).tag(src)
                    }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(width: 390)

                Spacer()

                Text("国内网络推荐 ModelScope 或 HF-Mirror")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }

            HStack(spacing: 8) {
                TextField("输入模型关键词（如 Qwen3、DeepSeek）或直接粘贴 Repo ID（如 Qwen/Qwen3-32B）", text: $searchText)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit {
                        triggerSearchOrDirectInspect()
                    }

                Button {
                    Task { await runSearch() }
                } label: {
                    Label("搜索", systemImage: "magnifyingglass")
                }
                .buttonStyle(.borderedProminent)
                .disabled(searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isSearching)

                if searchText.contains("/") {
                    Button {
                        let repo = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
                        Task { await inspectRepo(repoID: repo, ggufPath: nil) }
                    } label: {
                        Label("直接解析权重", systemImage: "arrow.down.doc")
                    }
                    .buttonStyle(.bordered)
                    .disabled(isInspecting)
                }
            }

            // 热门快捷入口
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    Text("热门快速拉取：")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    ForEach(popularRepos, id: \.repoID) { item in
                        Button {
                            searchText = item.repoID
                            Task { await inspectRepo(repoID: item.repoID, ggufPath: nil) }
                        } label: {
                            Text(item.label)
                                .font(.caption2)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(Color.accentColor.opacity(0.10))
                                .foregroundColor(.accentColor)
                                .cornerRadius(5)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(nsColor: .controlBackgroundColor))
    }

    // MARK: - Left Pane: Search Results

    private var resultsListPane: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("搜索结果（\(selectedSource.shortTag)）")
                    .font(.caption.bold())
                    .foregroundColor(.secondary)
                Spacer()
                if isSearching {
                    ProgressView()
                        .scaleEffect(0.6)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)

            Divider()

            if let err = searchError {
                VStack(alignment: .leading, spacing: 8) {
                    Label("搜索遇到问题", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption.bold())
                        .foregroundColor(.orange)
                    Text(err)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    if selectedSource == .huggingFace {
                        Button("切换到 HF-Mirror (国内镜像) 重试") {
                            selectedSource = .hfMirror
                            Task { await runSearch() }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else if selectedSource != .modelScope {
                        Button("切换到 ModelScope 魔搭重试") {
                            selectedSource = .modelScope
                            Task { await runSearch() }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
                .padding(12)
                Spacer()
            } else if searchResults.isEmpty {
                VStack(spacing: 10) {
                    Spacer()
                    Image(systemName: "magnifyingglass.circle")
                        .font(.system(size: 34))
                        .foregroundColor(.secondary.opacity(0.5))
                    Text("输入模型名称搜索，或点击上方热门快捷按钮直接拉取官方权重")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 20)
                    Spacer()
                }
                .frame(maxWidth: .infinity)
            } else {
                List(searchResults) { item in
                    let isSelected = (selectedRepoID == item.repoID)
                    Button {
                        Task { await inspectRepo(repoID: item.repoID, ggufPath: nil) }
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(item.repoID)
                                .font(.caption.bold())
                                .foregroundColor(isSelected ? .accentColor : .primary)
                                .lineLimit(2)
                            HStack(spacing: 10) {
                                if item.downloads > 0 {
                                    Label(formatCount(item.downloads), systemImage: "arrow.down.circle")
                                        .font(.caption2)
                                        .foregroundColor(.secondary)
                                }
                                if item.likes > 0 {
                                    Label(formatCount(item.likes), systemImage: "heart")
                                        .font(.caption2)
                                        .foregroundColor(.secondary)
                                }
                                Text(item.pipelineTag)
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                                    .lineLimit(1)
                            }
                        }
                        .padding(.vertical, 4)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .listRowBackground(isSelected ? Color.accentColor.opacity(0.12) : Color.clear)
                }
                .listStyle(.inset)
            }
        }
    }

    // MARK: - Right Pane: Official Weight & Config Inspector

    private var inspectorPane: some View {
        ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 14) {
                if isInspecting {
                    VStack(spacing: 12) {
                        Spacer(minLength: 80)
                        ProgressView()
                        Text("正在从 \(selectedSource.rawValue) 拉取官方权重文件清单与 config.json ...")
                            .font(.subheadline)
                            .foregroundColor(.secondary)
                        if let repo = selectedRepoID {
                            Text(repo)
                                .font(.caption.monospaced())
                                .foregroundColor(.secondary)
                        }
                        Spacer(minLength: 80)
                    }
                    .frame(maxWidth: .infinity)
                } else if let err = inspectError {
                    VStack(alignment: .leading, spacing: 10) {
                        Label("解析官方权重失败", systemImage: "xmark.octagon.fill")
                            .font(.headline)
                            .foregroundColor(.red)
                        Text(err)
                            .font(.subheadline)
                            .foregroundColor(.primary)
                            .fixedSize(horizontal: false, vertical: true)
                        if selectedSource == .huggingFace {
                            Button("改用 HF-Mirror (国内镜像) 拉取此仓库") {
                                selectedSource = .hfMirror
                                if let repo = selectedRepoID {
                                    Task { await inspectRepo(repoID: repo, ggufPath: nil) }
                                }
                            }
                            .buttonStyle(.borderedProminent)
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.red.opacity(0.08))
                    .cornerRadius(10)
                } else if let info = inspection {
                    inspectionDetailView(info)
                } else {
                    VStack(spacing: 10) {
                        Spacer(minLength: 90)
                        Image(systemName: "externaldrive.badge.checkmark")
                            .font(.system(size: 38))
                            .foregroundColor(.accentColor.opacity(0.6))
                        Text("选择左侧模型以核验官方真实权重")
                            .font(.headline)
                        Text("系统将读取官方仓库的 safetensors 索引、权重分片精确字节数和 config.json，\n自动换算为二进制 GiB 并锁定权重显存，避免参数量粗算误差。")
                            .font(.caption)
                            .foregroundColor(.secondary)
                            .multilineTextAlignment(.center)
                        Spacer(minLength: 90)
                    }
                    .frame(maxWidth: .infinity)
                }
            }
            .padding(16)
        }
        .background(Color(nsColor: .underPageBackgroundColor))
    }

    @ViewBuilder
    private func inspectionDetailView(_ info: RemoteModelInspection) -> some View {
        // 顶部标题与官方仓库链接
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(info.repoID)
                    .font(.title3.bold())
                    .textSelection(.enabled)
                Spacer()
                if let url = URL(string: info.webURL) {
                    Link(destination: url) {
                        Label("打开官方主页", systemImage: "arrow.up.right.square")
                            .font(.caption)
                    }
                }
            }
            HStack(spacing: 8) {
                badge(text: info.source.shortTag, color: .blue)
                badge(text: "识别精度：\(info.detectedQuant.shortLabel)", color: .purple)
                badge(text: info.configParsed ? "已解析 config.json" : "无 config.json", color: info.configParsed ? .green : .orange)
            }
        }

        // 官方真实权重核心卡片
        VStack(alignment: .leading, spacing: 10) {
            Label("官方真实权重体积核验", systemImage: "checkmark.seal.fill")
                .font(.subheadline.bold())
                .foregroundColor(.green)

            HStack(spacing: 12) {
                metricBox(
                    title: "显存基准体积 (GiB)",
                    value: String(format: "%.2f GiB", info.weightGiBBinary),
                    sub: "二进制 ÷ 1024³（用于算卡）",
                    accent: .blue
                )
                metricBox(
                    title: "文件标称体积 (GB)",
                    value: String(format: "%.2f GB", info.weightGBDecimal),
                    sub: "十进制 ÷ 10⁹（仓库显示）",
                    accent: .indigo
                )
                metricBox(
                    title: "权重分片数",
                    value: "\(info.weightFileCount) 个",
                    sub: "\(info.totalWeightBytes) Bytes",
                    accent: .teal
                )
            }

            Text("数据来源：\(info.weightSourceDescription)")
                .font(.caption)
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(10)

        // 若仓库含多个 GGUF 量化版本，允许用户选择具体哪一个 .gguf 文件
        if info.availableGGUFFiles.count > 1 && info.selectedGGUFFile != nil {
            VStack(alignment: .leading, spacing: 8) {
                Label("选择具体的 GGUF 量化权重文件", systemImage: "doc.badge.gearshape")
                    .font(.subheadline.bold())
                Picker("GGUF 文件", selection: $selectedGGUFPath) {
                    ForEach(info.availableGGUFFiles) { file in
                        Text(String(format: "%@ (%.2f GiB)", file.fileName, file.sizeGiB))
                            .tag(file.path)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .onChange(of: selectedGGUFPath) { _, newPath in
                    guard !newPath.isEmpty, newPath != info.selectedGGUFFile?.path else { return }
                    Task { await inspectRepo(repoID: info.repoID, ggufPath: newPath) }
                }
            }
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor))
            .cornerRadius(10)
        }

        // 架构参数解析卡片
        VStack(alignment: .leading, spacing: 8) {
            Label("模型架构与 KV 参数", systemImage: "cpu")
                .font(.subheadline.bold())
            Text(info.spec.architectureSummary)
                .font(.subheadline.weight(.medium))
                .foregroundColor(.accentColor)
            Text(info.parsedConfigSummary)
                .font(.caption)
                .foregroundColor(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text(String(format: "单 Token FP16 逻辑 KV 占用：%.0f Bytes/tok", info.spec.baseKVBytesPerTokenFP16))
                .font(.caption.monospacedDigit())
                .foregroundColor(.secondary)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(nsColor: .controlBackgroundColor))
        .cornerRadius(10)
    }

    // MARK: - Footer

    private var footerBar: some View {
        HStack {
            if let info = inspection {
                Text(String(format: "将锁定官方真实权重 %.2f GiB (%@) 导入计算器并自动算卡", info.weightGiBBinary, info.detectedQuant.shortLabel))
                    .font(.caption)
                    .foregroundColor(.secondary)
            } else {
                Text("支持 Hugging Face、HF-Mirror 及 ModelScope 公开模型仓库")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            Spacer()
            Button("取消") {
                dismiss()
            }
            .keyboardShortcut(.cancelAction)

            Button {
                if let info = inspection {
                    onImport(info.spec, info.detectedQuant)
                    dismiss()
                }
            } label: {
                Label("导入并按真实权重计算卡数", systemImage: "checkmark.circle.fill")
            }
            .buttonStyle(.borderedProminent)
            .disabled(inspection == nil || isInspecting)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    // MARK: - Actions

    private func triggerSearchOrDirectInspect() {
        let trimmed = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if trimmed.contains("/") {
            Task { await inspectRepo(repoID: trimmed, ggufPath: nil) }
        } else {
            Task { await runSearch() }
        }
    }

    private func runSearch() async {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        isSearching = true
        searchError = nil
        do {
            let items = try await ModelHubService.shared.searchModels(query: q, source: selectedSource)
            searchResults = items
            if items.isEmpty {
                searchError = "未找到匹配「\(q)」的公开模型。如果知道完整 Repo ID（如 owner/model），可直接输入并点击「直接解析权重」。"
            }
        } catch {
            searchError = error.localizedDescription
            searchResults = []
        }
        isSearching = false
    }

    private func inspectRepo(repoID: String, ggufPath: String?) async {
        selectedRepoID = repoID
        isInspecting = true
        inspectError = nil
        do {
            let result = try await ModelHubService.shared.inspectModel(
                repoID: repoID,
                source: selectedSource,
                selectedGGUFPath: ggufPath
            )
            inspection = result
            if let gguf = result.selectedGGUFFile {
                selectedGGUFPath = gguf.path
            } else {
                selectedGGUFPath = ""
            }
        } catch {
            inspectError = error.localizedDescription
            inspection = nil
        }
        isInspecting = false
    }

    // MARK: - UI Helpers

    private func badge(text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.bold())
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(color.opacity(0.14))
            .foregroundColor(color)
            .cornerRadius(5)
    }

    private func metricBox(title: String, value: String, sub: String, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundColor(.secondary)
            Text(value)
                .font(.headline.bold().monospacedDigit())
                .foregroundColor(accent)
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

    private func formatCount(_ n: Int) -> String {
        if n >= 1_000_000 { return String(format: "%.1fM", Double(n) / 1_000_000.0) }
        if n >= 1_000 { return String(format: "%.1fK", Double(n) / 1_000.0) }
        return "\(n)"
    }
}
