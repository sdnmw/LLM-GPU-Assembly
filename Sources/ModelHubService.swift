import Foundation

// MARK: - Hub Source & Data Types

enum ModelHubSource: String, CaseIterable, Identifiable, Codable {
    case huggingFace = "Hugging Face"
    case hfMirror = "HF-Mirror (国内镜像)"
    case modelScope = "ModelScope 魔搭"

    var id: String { rawValue }

    var host: String {
        switch self {
        case .huggingFace: return "huggingface.co"
        case .hfMirror: return "hf-mirror.com"
        case .modelScope: return "modelscope.cn"
        }
    }

    var shortTag: String {
        switch self {
        case .huggingFace: return "HF"
        case .hfMirror: return "HF-Mirror"
        case .modelScope: return "ModelScope"
        }
    }

    func repoWebURL(repoID: String) -> String {
        switch self {
        case .huggingFace, .hfMirror:
            return "https://\(host)/\(repoID)"
        case .modelScope:
            return "https://modelscope.cn/models/\(repoID)"
        }
    }
}

struct RemoteModelSearchItem: Identifiable, Hashable {
    let id: String
    let repoID: String
    let downloads: Int
    let likes: Int
    let pipelineTag: String
    let source: ModelHubSource
}

struct RemoteRepoFile: Identifiable, Hashable {
    var id: String { path }
    let path: String
    let size: Int64

    var fileName: String {
        (path as NSString).lastPathComponent
    }

    var lowerPath: String {
        path.lowercased()
    }

    var isSafetensors: Bool {
        lowerPath.hasSuffix(".safetensors")
    }

    var isGGUF: Bool {
        lowerPath.hasSuffix(".gguf")
    }

    var isPyTorchBin: Bool {
        lowerPath.hasSuffix(".bin") && (lowerPath.contains("pytorch_model") || lowerPath.contains("model") || lowerPath.contains("consolidated"))
    }

    var sizeGiB: Double {
        Double(size) / 1_073_741_824.0
    }

    var sizeGBDecimal: Double {
        Double(size) / 1_000_000_000.0
    }
}

struct ParsedModelConfig {
    let numLayers: Int
    let hiddenSize: Int
    let numAttentionHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let maxContextTokens: Int
    let isMoE: Bool
    let numExperts: Int
    let numExpertsPerTok: Int
    let numSharedExperts: Int
    let attentionType: AttentionArchitecture
    let compressedKVBytesPerTokenFP16: Double?
    let supportsSpeculativeDecoding: Bool
    let configQuantHint: QuantizationType?
    let modelType: String
}

struct RemoteModelInspection {
    let repoID: String
    let source: ModelHubSource
    let webURL: String
    let totalWeightBytes: Int64
    let weightGBDecimal: Double
    let weightGiBBinary: Double
    let weightSourceDescription: String
    let weightFileCount: Int
    let availableGGUFFiles: [RemoteRepoFile]
    let selectedGGUFFile: RemoteRepoFile?
    let detectedQuant: QuantizationType
    let configParsed: Bool
    let parsedConfigSummary: String
    let spec: LLMModelSpec
}

enum ModelHubError: LocalizedError {
    case invalidRepoID
    case networkError(String)
    case httpError(Int, String)
    case noWeightFilesFound(String)
    case decodeError(String)

    var errorDescription: String? {
        switch self {
        case .invalidRepoID:
            return "仓库 ID 格式不正确，请输入形如 owner/model-name 的完整名称（例如 Qwen/Qwen3-32B）。"
        case .networkError(let msg):
            return "网络请求失败：\(msg)"
        case .httpError(let code, let msg):
            return "接口返回错误 (HTTP \(code))：\(msg)"
        case .noWeightFilesFound(let repo):
            return "在仓库 \(repo) 中未找到公开的权重文件（.safetensors / .gguf / .bin）或该仓库需要登录授权（Gated Repo）。"
        case .decodeError(let msg):
            return "响应数据解析失败：\(msg)"
        }
    }
}

// MARK: - Persistence for Imported Models

struct ImportedModelStore {
    private static let storageKey = "llm_calc_imported_hub_models_v1"

    static func load() -> [LLMModelSpec] {
        guard let data = UserDefaults.standard.data(forKey: storageKey) else { return [] }
        return (try? JSONDecoder().decode([LLMModelSpec].self, from: data)) ?? []
    }

    static func save(_ models: [LLMModelSpec]) {
        if let data = try? JSONEncoder().encode(models) {
            UserDefaults.standard.set(data, forKey: storageKey)
        }
    }
}

// MARK: - ModelHubService

final class ModelHubService {
    static let shared = ModelHubService()

    private let session: URLSession

    init() {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 18
        config.timeoutIntervalForResource = 35
        config.httpAdditionalHeaders = [
            "User-Agent": "LLMComputeCalculator/1.2 (macOS)",
            "Accept": "application/json"
        ]
        self.session = URLSession(configuration: config)
    }

    // MARK: Search

    func searchModels(query: String, source: ModelHubSource) async throws -> [RemoteModelSearchItem] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }

        switch source {
        case .huggingFace, .hfMirror:
            return try await searchHuggingFace(query: trimmed, source: source)
        case .modelScope:
            return try await searchModelScope(query: trimmed)
        }
    }

    private func searchHuggingFace(query: String, source: ModelHubSource) async throws -> [RemoteModelSearchItem] {
        var components = URLComponents()
        components.scheme = "https"
        components.host = source.host
        components.path = "/api/models"
        components.queryItems = [
            URLQueryItem(name: "search", value: query),
            URLQueryItem(name: "limit", value: "25"),
            URLQueryItem(name: "sort", value: "downloads"),
            URLQueryItem(name: "direction", value: "-1")
        ]
        guard let url = components.url else { throw ModelHubError.invalidRepoID }

        let (data, response) = try await performDataRequest(URLRequest(url: url))
        try validateHTTP(response, data: data)

        guard let arr = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw ModelHubError.decodeError("Hugging Face 返回格式异常")
        }

        return arr.compactMap { obj -> RemoteModelSearchItem? in
            guard let repoID = (obj["id"] as? String) ?? (obj["modelId"] as? String), !repoID.isEmpty else {
                return nil
            }
            let downloads = obj["downloads"] as? Int ?? 0
            let likes = obj["likes"] as? Int ?? 0
            let pipeline = obj["pipeline_tag"] as? String ?? "text-generation"
            return RemoteModelSearchItem(
                id: "\(source.shortTag):\(repoID)",
                repoID: repoID,
                downloads: downloads,
                likes: likes,
                pipelineTag: pipeline,
                source: source
            )
        }
    }

    private func searchModelScope(query: String) async throws -> [RemoteModelSearchItem] {
        if let dolphinURL = URL(string: "https://modelscope.cn/api/v1/dolphin/models") {
            var req = URLRequest(url: dolphinURL)
            req.httpMethod = "PUT"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let body: [String: Any] = [
                "PageSize": 25,
                "PageNumber": 1,
                "SortBy": "Default",
                "Target": "",
                "SingleCriterion": [],
                "Name": query
            ]
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
            if let (data, resp) = try? await performDataRequest(req),
               let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) {
                let items = Self.parseModelScopeSearchResponse(data: data)
                if !items.isEmpty {
                    return items
                }
            }
        }

        var components = URLComponents(string: "https://modelscope.cn/api/v1/models")
        components?.queryItems = [
            URLQueryItem(name: "PageNumber", value: "1"),
            URLQueryItem(name: "PageSize", value: "25"),
            URLQueryItem(name: "Name", value: query)
        ]
        if let url = components?.url {
            let (data, resp) = try await performDataRequest(URLRequest(url: url))
            try validateHTTP(resp, data: data)
            let items = Self.parseModelScopeSearchResponse(data: data)
            if !items.isEmpty {
                return items
            }
        }

        if query.contains("/") {
            return [
                RemoteModelSearchItem(
                    id: "ModelScope:\(query)",
                    repoID: query,
                    downloads: 0,
                    likes: 0,
                    pipelineTag: "direct-repo",
                    source: .modelScope
                )
            ]
        }
        return []
    }

    static func parseModelScopeSearchResponse(data: Data) -> [RemoteModelSearchItem] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [] }
        let dataObj = root["Data"] as? [String: Any]
        let modelObj = dataObj?["Model"] as? [String: Any]
        let rawList: [[String: Any]] =
            (modelObj?["Models"] as? [[String: Any]]) ??
            (dataObj?["Models"] as? [[String: Any]]) ??
            (root["Models"] as? [[String: Any]]) ??
            []

        return rawList.compactMap { item -> RemoteModelSearchItem? in
            let owner = (item["Path"] as? String) ?? (item["Organization"] as? [String: Any])?["Name"] as? String ?? ""
            let name = (item["Name"] as? String) ?? ""
            let repoID: String
            if name.contains("/") {
                repoID = name
            } else if !owner.isEmpty && !name.isEmpty {
                repoID = "\(owner)/\(name)"
            } else {
                return nil
            }
            let downloads = (item["Downloads"] as? Int) ?? (item["DownloadCount"] as? Int) ?? 0
            let likes = (item["Stars"] as? Int) ?? (item["Likes"] as? Int) ?? 0
            let tasks = (item["Tasks"] as? [[String: Any]])?.first?["Name"] as? String ?? "text-generation"
            return RemoteModelSearchItem(
                id: "ModelScope:\(repoID)",
                repoID: repoID,
                downloads: downloads,
                likes: likes,
                pipelineTag: tasks,
                source: .modelScope
            )
        }
    }

    // MARK: Inspect Official Real Weights & Config

    func inspectModel(
        repoID rawRepoID: String,
        source: ModelHubSource,
        selectedGGUFPath: String? = nil
    ) async throws -> RemoteModelInspection {
        let repoID = sanitizeRepoID(rawRepoID)
        guard repoID.contains("/"), repoID.split(separator: "/").count >= 2 else {
            throw ModelHubError.invalidRepoID
        }

        let files: [RemoteRepoFile]
        var hfTotalParams: Int64? = nil
        var hfSafetensorsParams: [String: Int64] = [:]

        switch source {
        case .huggingFace, .hfMirror:
            let meta = try await fetchHuggingFaceRepoMeta(repoID: repoID, source: source)
            files = meta.files
            hfTotalParams = meta.totalParams
            hfSafetensorsParams = meta.safetensorsParams
        case .modelScope:
            files = try await fetchModelScopeFiles(repoID: repoID)
        }

        let hasIndexJSON = files.contains(where: { $0.fileName == "model.safetensors.index.json" })
        let hasConfigJSON = files.contains(where: { $0.fileName == "config.json" }) || files.isEmpty

        async let configDataTask: Data? = hasConfigJSON ? (try? await fetchRawFile(repoID: repoID, filePath: "config.json", source: source)) : nil
        async let indexDataTask: Data? = hasIndexJSON ? (try? await fetchRawFile(repoID: repoID, filePath: "model.safetensors.index.json", source: source)) : nil

        let configData = await configDataTask
        let indexData = await indexDataTask

        let indexTotalSize: Int64? = indexData.flatMap { Self.parseSafetensorsIndexTotalSize(data: $0) }
        let parsedConfig: ParsedModelConfig? = configData.flatMap { Self.parseConfigJSON(data: $0) }

        return try Self.buildInspection(
            repoID: repoID,
            source: source,
            files: files,
            indexTotalSize: indexTotalSize,
            hfTotalParams: hfTotalParams,
            hfSafetensorsParams: hfSafetensorsParams,
            parsedConfig: parsedConfig,
            selectedGGUFPath: selectedGGUFPath
        )
    }

    private func fetchHuggingFaceRepoMeta(
        repoID: String,
        source: ModelHubSource
    ) async throws -> (files: [RemoteRepoFile], totalParams: Int64?, safetensorsParams: [String: Int64]) {
        guard let encodedPath = repoID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let url = URL(string: "https://\(source.host)/api/models/\(encodedPath)?blobs=true") else {
            throw ModelHubError.invalidRepoID
        }
        let (data, resp) = try await performDataRequest(URLRequest(url: url))
        try validateHTTP(resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ModelHubError.decodeError("无法解析 Hugging Face 仓库元数据")
        }

        var files: [RemoteRepoFile] = []
        if let siblings = obj["siblings"] as? [[String: Any]] {
            for s in siblings {
                guard let path = s["rfilename"] as? String else { continue }
                let lfsSize = (s["lfs"] as? [String: Any])?["size"] as? Int64
                    ?? ((s["lfs"] as? [String: Any])?["size"] as? NSNumber)?.int64Value
                let directSize = (s["size"] as? Int64)
                    ?? (s["size"] as? NSNumber)?.int64Value
                let size = lfsSize ?? directSize ?? 0
                files.append(RemoteRepoFile(path: path, size: size))
            }
        }

        var totalParams: Int64? = nil
        var stParams: [String: Int64] = [:]
        if let st = obj["safetensors"] as? [String: Any] {
            if let total = (st["total"] as? NSNumber)?.int64Value {
                totalParams = total
            }
            if let params = st["parameters"] as? [String: Any] {
                for (dtype, val) in params {
                    if let num = (val as? NSNumber)?.int64Value {
                        stParams[dtype] = num
                    }
                }
            }
        }

        return (files, totalParams, stParams)
    }

    private func fetchModelScopeFiles(repoID: String) async throws -> [RemoteRepoFile] {
        guard let encodedPath = repoID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let url = URL(string: "https://modelscope.cn/api/v1/models/\(encodedPath)/repo/files?Revision=master&Recursive=True") else {
            throw ModelHubError.invalidRepoID
        }
        let (data, resp) = try await performDataRequest(URLRequest(url: url))
        try validateHTTP(resp, data: data)
        return Self.parseModelScopeFilesResponse(data: data)
    }

    static func parseModelScopeFilesResponse(data: Data) -> [RemoteRepoFile] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let dataObj = root["Data"] as? [String: Any],
              let filesArr = dataObj["Files"] as? [[String: Any]] else {
            return []
        }

        return filesArr.compactMap { f -> RemoteRepoFile? in
            let type = (f["Type"] as? String) ?? "blob"
            if type == "tree" { return nil }
            let path = (f["Path"] as? String) ?? (f["Name"] as? String) ?? ""
            guard !path.isEmpty else { return nil }
            let size = (f["Size"] as? NSNumber)?.int64Value ?? 0
            return RemoteRepoFile(path: path, size: size)
        }
    }

    private func fetchRawFile(repoID: String, filePath: String, source: ModelHubSource) async throws -> Data {
        guard let encodedRepo = repoID.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let encodedFile = filePath.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) else {
            throw ModelHubError.invalidRepoID
        }

        let primaryURLString: String
        switch source {
        case .huggingFace, .hfMirror:
            primaryURLString = "https://\(source.host)/\(encodedRepo)/resolve/main/\(encodedFile)"
        case .modelScope:
            primaryURLString = "https://modelscope.cn/models/\(encodedRepo)/resolve/master/\(encodedFile)"
        }

        if let url = URL(string: primaryURLString),
           let (data, resp) = try? await performDataRequest(URLRequest(url: url)),
           let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) {
            return data
        }

        if source == .modelScope,
           let fallbackURL = URL(string: "https://modelscope.cn/api/v1/models/\(encodedRepo)/repo?Revision=master&FilePath=\(encodedFile)") {
            let (data, resp) = try await performDataRequest(URLRequest(url: fallbackURL))
            try validateHTTP(resp, data: data)
            return data
        }

        throw ModelHubError.httpError(404, "未找到文件 \(filePath)")
    }

    // MARK: Pure Parsing & Spec Construction (Testable Offline)

    static func parseSafetensorsIndexTotalSize(data: Data) -> Int64? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let metadata = root["metadata"] as? [String: Any] else {
            return nil
        }
        if let num = metadata["total_size"] as? NSNumber {
            return num.int64Value
        }
        if let str = metadata["total_size"] as? String, let val = Int64(str) {
            return val
        }
        return nil
    }

    static func parseConfigJSON(data: Data) -> ParsedModelConfig? {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }

        let textCfg = (root["text_config"] as? [String: Any])
            ?? (root["llm_config"] as? [String: Any])
            ?? (root["language_config"] as? [String: Any])
            ?? root

        func intVal(_ keys: [String], default fallback: Int) -> Int {
            for k in keys {
                if let n = (textCfg[k] as? NSNumber)?.intValue { return n }
                if let n = (root[k] as? NSNumber)?.intValue { return n }
            }
            return fallback
        }

        let numLayers = intVal(["num_hidden_layers", "n_layer", "num_layers", "n_layers"], default: 32)
        let hiddenSize = intVal(["hidden_size", "n_embd", "d_model"], default: 4096)
        let numAttnHeads = max(1, intVal(["num_attention_heads", "n_head", "num_heads"], default: 32))
        let numKVHeads = max(1, intVal(["num_key_value_heads", "num_kv_heads", "n_head_kv"], default: numAttnHeads))
        let headDim = max(16, intVal(["head_dim"], default: hiddenSize / numAttnHeads))
        let maxContext = intVal(["max_position_embeddings", "model_max_length", "seq_length", "max_seq_len"], default: 131072)
        let modelType = ((textCfg["model_type"] as? String) ?? (root["model_type"] as? String) ?? "").lowercased()

        let numExperts = intVal(["n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts"], default: 0)
        let numExpertsPerTok = intVal(["num_experts_per_tok", "top_k", "moe_top_k"], default: 0)
        let numSharedExperts = intVal(["n_shared_experts", "num_shared_experts"], default: 0)
        let isMoE = numExperts > 1

        let kvLoraRank = intVal(["kv_lora_rank"], default: 0)
        let qkRopeHeadDim = intVal(["qk_rope_head_dim"], default: 64)
        let hasCompressRatios = (textCfg["compress_ratios"] != nil) || (root["compress_ratios"] != nil)

        let attentionType: AttentionArchitecture
        let compressedKV: Double?
        if hasCompressRatios || modelType.contains("csa") {
            if modelType.contains("ced") || modelType.contains("csa2") {
                attentionType = .csa2Ced
                compressedKV = Double(numLayers) * Double(numKVHeads * headDim) * 0.12
            } else {
                attentionType = .csaHca
                if let ratios = (textCfg["compress_ratios"] as? [NSNumber]) ?? (root["compress_ratios"] as? [NSNumber]), !ratios.isEmpty {
                    let effLayers = ratios.reduce(0.0) { acc, r in
                        let v = max(1.0, r.doubleValue)
                        return acc + (1.0 / v)
                    }
                    compressedKV = max(1600.0, effLayers * Double(2 * numKVHeads * headDim * 2))
                } else {
                    compressedKV = Double(numLayers * numKVHeads * headDim * 2) * 0.5
                }
            }
        } else if kvLoraRank > 0 {
            attentionType = .mla
            compressedKV = Double(numLayers * (kvLoraRank + qkRopeHeadDim) * 2)
        } else {
            attentionType = .gqa
            compressedKV = nil
        }

        let mtpLayers = intVal(["num_nextn_predict_layers"], default: 0)
        let supportsSpec = mtpLayers > 0 || modelType.contains("deepseek_v3") || modelType.contains("deepseek_v4")

        let configQuant = detectQuantFromConfig(root["quantization_config"] as? [String: Any] ?? textCfg["quantization_config"] as? [String: Any], root: textCfg)

        return ParsedModelConfig(
            numLayers: numLayers,
            hiddenSize: hiddenSize,
            numAttentionHeads: numAttnHeads,
            numKVHeads: numKVHeads,
            headDim: headDim,
            maxContextTokens: maxContext,
            isMoE: isMoE,
            numExperts: numExperts,
            numExpertsPerTok: numExpertsPerTok,
            numSharedExperts: numSharedExperts,
            attentionType: attentionType,
            compressedKVBytesPerTokenFP16: compressedKV,
            supportsSpeculativeDecoding: supportsSpec,
            configQuantHint: configQuant,
            modelType: modelType
        )
    }

    static func buildInspection(
        repoID: String,
        source: ModelHubSource,
        files: [RemoteRepoFile],
        indexTotalSize: Int64?,
        hfTotalParams: Int64?,
        hfSafetensorsParams: [String: Int64],
        parsedConfig: ParsedModelConfig?,
        selectedGGUFPath: String? = nil
    ) throws -> RemoteModelInspection {
        let allSafetensors = files.filter { $0.isSafetensors }
        let rootSafetensors = allSafetensors.filter { !$0.path.contains("/") }
        let effectiveSafetensors: [RemoteRepoFile] = {
            if !rootSafetensors.isEmpty { return rootSafetensors }
            let nonOriginal = allSafetensors.filter { !$0.lowerPath.hasPrefix("original/") }
            return nonOriginal.isEmpty ? allSafetensors : nonOriginal
        }()

        let ggufFiles = files.filter { $0.isGGUF }.sorted { $0.size < $1.size }
        let binFiles = files.filter { $0.isPyTorchBin && !$0.lowerPath.hasPrefix("original/") }

        var totalBytes: Int64 = 0
        var weightFileCount: Int = 0
        var weightSourceDesc: String = ""
        var selectedGGUF: RemoteRepoFile? = nil
        var ggufQuantHint: QuantizationType? = nil

        let useGGUF = (selectedGGUFPath != nil) || (effectiveSafetensors.isEmpty && indexTotalSize == nil && binFiles.isEmpty && !ggufFiles.isEmpty)
        if useGGUF, !ggufFiles.isEmpty {
            let chosen: RemoteRepoFile
            if let path = selectedGGUFPath, let found = ggufFiles.first(where: { $0.path == path }) {
                chosen = found
            } else if let q4km = ggufFiles.first(where: { $0.lowerPath.contains("q4_k_m") }) {
                chosen = q4km
            } else if let q8 = ggufFiles.first(where: { $0.lowerPath.contains("q8_0") }) {
                chosen = q8
            } else {
                chosen = ggufFiles[0]
            }
            selectedGGUF = chosen
            let shardGroup = findGGUFShardGroup(for: chosen, in: ggufFiles)
            totalBytes = shardGroup.reduce(0) { $0 + $1.size }
            weightFileCount = shardGroup.count
            if shardGroup.count > 1 {
                weightSourceDesc = "来自官方 GGUF 分片组（共 \(shardGroup.count) 片，基于 \(chosen.fileName)）真实文件体积"
            } else {
                weightSourceDesc = "来自官方 GGUF 文件 \(chosen.fileName) 真实体积"
            }
            ggufQuantHint = detectQuantFromName(chosen.fileName) ?? .ggufQ4KM
        } else if let idxSize = indexTotalSize, idxSize > 0 {
            totalBytes = idxSize
            weightFileCount = max(1, effectiveSafetensors.count)
            weightSourceDesc = "来自官方 model.safetensors.index.json (metadata.total_size 精确张量字节数，共 \(weightFileCount) 个分片)"
        } else if !effectiveSafetensors.isEmpty {
            let sum = effectiveSafetensors.reduce(Int64(0)) { $0 + $1.size }
            if sum > 0 {
                totalBytes = sum
                weightFileCount = effectiveSafetensors.count
                weightSourceDesc = "来自官方仓库 \(weightFileCount) 个 .safetensors 权重文件实际大小汇总"
            }
        }

        if totalBytes == 0 && !binFiles.isEmpty {
            let sum = binFiles.reduce(Int64(0)) { $0 + $1.size }
            if sum > 0 {
                totalBytes = sum
                weightFileCount = binFiles.count
                weightSourceDesc = "来自官方仓库 \(weightFileCount) 个 PyTorch .bin 权重文件实际大小汇总"
            }
        }

        if totalBytes == 0 && !hfSafetensorsParams.isEmpty {
            let estimated = estimateBytesFromSafetensorsDtypes(hfSafetensorsParams)
            if estimated > 0 {
                totalBytes = estimated
                weightFileCount = max(1, effectiveSafetensors.count)
                weightSourceDesc = "来自 Hugging Face Safetensors 张量元数据 (dtype × param count)"
            }
        }

        guard totalBytes > 0 else {
            throw ModelHubError.noWeightFilesFound(repoID)
        }

        let weightGBDecimal = Double(totalBytes) / 1_000_000_000.0
        let weightGiBBinary = Double(totalBytes) / 1_073_741_824.0

        let detectedQuant: QuantizationType =
            ggufQuantHint
            ?? parsedConfig?.configQuantHint
            ?? detectQuantFromSafetensorsDtypes(hfSafetensorsParams)
            ?? detectQuantFromName(repoID)
            ?? .bf16

        let totalParamsB: Double = {
            if let exact = hfTotalParams, exact > 100_000_000 {
                return Double(exact) / 1_000_000_000.0
            }
            if let fromName = extractParamBillionsFromName(repoID), fromName > 0.1 {
                return fromName
            }
            return max(0.5, weightGBDecimal / max(0.35, detectedQuant.bytesPerParam))
        }()

        let isMoE = parsedConfig?.isMoE ?? (extractActiveBillionsFromName(repoID) != nil)
        let activeParamsB: Double = {
            if !isMoE { return totalParamsB }
            if let fromName = extractActiveBillionsFromName(repoID), fromName > 0.1 && fromName < totalParamsB {
                return fromName
            }
            if let cfg = parsedConfig, cfg.numExperts > 1, cfg.numExpertsPerTok > 0 {
                let ratio = Double(cfg.numExpertsPerTok + cfg.numSharedExperts) / Double(cfg.numExperts + cfg.numSharedExperts)
                return max(totalParamsB * 0.05, min(totalParamsB * 0.65, totalParamsB * ratio))
            }
            return max(1.0, totalParamsB * 0.15)
        }()

        let layers = parsedConfig?.numLayers ?? 40
        let hidden = parsedConfig?.hiddenSize ?? 5120
        let kvHeads = parsedConfig?.numKVHeads ?? 8
        let headDim = parsedConfig?.headDim ?? 128
        let maxCtx = parsedConfig?.maxContextTokens ?? 131072
        let attnType = parsedConfig?.attentionType ?? .gqa
        let compressedKV = parsedConfig?.compressedKVBytesPerTokenFP16
        let supportsSpec = parsedConfig?.supportsSpeculativeDecoding ?? false

        let configSummary: String
        if let cfg = parsedConfig {
            let moeStr = cfg.isMoE ? "MoE (\(cfg.numExperts) 专家 / Top-\(cfg.numExpertsPerTok))" : "Dense"
            let ctxStr = cfg.maxContextTokens >= 1_000_000 ? "1M" : "\(cfg.maxContextTokens / 1024)K"
            configSummary = "\(cfg.numLayers) 层 · hidden \(cfg.hiddenSize) · KV 头 \(cfg.numKVHeads) · head_dim \(cfg.headDim) · 上下文 \(ctxStr) · \(moeStr) · \(cfg.attentionType.rawValue)"
        } else {
            configSummary = "仓库未提供标准 config.json（如纯 GGUF 仓），权重已按官方真实文件大小锁定，KV 按默认 40L/8KVH/128D 估算"
        }

        let shortModelName: String = {
            let base = repoID.split(separator: "/").last.map(String.init) ?? repoID
            if let gguf = selectedGGUF {
                return "\(base) [\(gguf.fileName)]"
            }
            return base
        }()

        let specID = "remote-\(source.shortTag.lowercased())-\(repoID.lowercased().replacingOccurrences(of: "/", with: "-"))" + (selectedGGUF.map { "-\($0.fileName.lowercased())" } ?? "")

        let note = String(
            format: "【%@ 官方真实权重】实测 %.2f GB (%.2f GiB) · %@。%@",
            source.shortTag,
            weightGBDecimal,
            weightGiBBinary,
            weightSourceDesc,
            parsedConfig != nil ? "已自动解析官方 config.json。" : "未检测到 config.json，KV 使用保守默认值。"
        )

        let spec = LLMModelSpec(
            id: specID,
            name: "\(shortModelName) (\(source.shortTag))",
            family: .remote,
            totalParamsB: totalParamsB,
            activePrefillParamsB: activeParamsB,
            activeDecodeParamsB: activeParamsB,
            isMoE: isMoE,
            numLayers: layers,
            hiddenSize: hidden,
            numKVHeads: kvHeads,
            headDim: headDim,
            maxContextTokens: maxCtx,
            attentionType: attnType,
            compressedKVBytesPerTokenFP16: compressedKV,
            verifiedCheckpointGiB: [detectedQuant: weightGiBBinary],
            supportsSpeculativeDecoding: supportsSpec,
            nativeQuantNote: note,
            sourceURL: source.repoWebURL(repoID: repoID),
            preferredQuant: detectedQuant
        )

        return RemoteModelInspection(
            repoID: repoID,
            source: source,
            webURL: source.repoWebURL(repoID: repoID),
            totalWeightBytes: totalBytes,
            weightGBDecimal: weightGBDecimal,
            weightGiBBinary: weightGiBBinary,
            weightSourceDescription: weightSourceDesc,
            weightFileCount: weightFileCount,
            availableGGUFFiles: ggufFiles,
            selectedGGUFFile: selectedGGUF,
            detectedQuant: detectedQuant,
            configParsed: parsedConfig != nil,
            parsedConfigSummary: configSummary,
            spec: spec
        )
    }

    // MARK: - Helpers

    private func sanitizeRepoID(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in [
            "https://huggingface.co/",
            "http://huggingface.co/",
            "https://hf-mirror.com/",
            "http://hf-mirror.com/",
            "https://modelscope.cn/models/",
            "http://modelscope.cn/models/",
            "https://www.modelscope.cn/models/"
        ] {
            if s.lowercased().hasPrefix(prefix) {
                s = String(s.dropFirst(prefix.count))
            }
        }
        let parts = s.split(separator: "/").map(String.init)
        if parts.count >= 2 {
            return "\(parts[0])/\(parts[1])"
        }
        return s
    }

    private func performDataRequest(_ request: URLRequest) async throws -> (Data, URLResponse) {
        do {
            return try await session.data(for: request)
        } catch {
            throw ModelHubError.networkError(error.localizedDescription)
        }
    }

    private func validateHTTP(_ response: URLResponse, data: Data) throws {
        guard let http = response as? HTTPURLResponse else { return }
        guard (200...299).contains(http.statusCode) else {
            let bodySnippet = String(data: data.prefix(200), encoding: .utf8) ?? ""
            if http.statusCode == 401 || http.statusCode == 403 {
                throw ModelHubError.httpError(http.statusCode, "无权访问该仓库（可能需要登录授权或 Token）。")
            } else if http.statusCode == 404 {
                throw ModelHubError.httpError(404, "未找到该模型仓库，请检查 Repo ID 是否正确。")
            }
            throw ModelHubError.httpError(http.statusCode, bodySnippet.isEmpty ? "请求被拒绝" : bodySnippet)
        }
    }

    private static func findGGUFShardGroup(for target: RemoteRepoFile, in allGGUFs: [RemoteRepoFile]) -> [RemoteRepoFile] {
        let pattern = #"-\d{5}-of-\d{5}\.gguf$"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive) else {
            return [target]
        }
        let range = NSRange(target.path.startIndex..<target.path.endIndex, in: target.path)
        guard let match = regex.firstMatch(in: target.path, options: [], range: range),
              let swiftRange = Range(match.range, in: target.path) else {
            return [target]
        }
        let prefix = String(target.path[..<swiftRange.lowerBound])
        let group = allGGUFs.filter { $0.path.hasPrefix(prefix) }
        return group.isEmpty ? [target] : group
    }

    private static func detectQuantFromConfig(_ qcfg: [String: Any]?, root: [String: Any]) -> QuantizationType? {
        if let q = qcfg {
            let method = ((q["quant_method"] as? String) ?? "").lowercased()
            let fmt = ((q["fmt"] as? String) ?? "").lowercased()
            let bits = (q["bits"] as? NSNumber)?.intValue ?? 0

            if method.contains("fp8") || fmt.contains("e4m3") || fmt.contains("fp8") {
                if method.contains("fp4") || fmt.contains("fp4") {
                    return .fp4fp8Mixed
                }
                return .fp8
            }
            if method.contains("mxfp4") || method.contains("nvfp4") || method.contains("fp4") {
                return .nvfp4
            }
            if method.contains("awq") || method.contains("gptq") || method.contains("marlin") || bits == 4 {
                return .int4
            }
            if method.contains("smoothquant") || method.contains("w8a8") || bits == 8 {
                return .int8
            }
        }
        if let dtype = (root["torch_dtype"] as? String)?.lowercased() {
            if dtype.contains("fp8") || dtype.contains("float8") { return .fp8 }
            if dtype.contains("bf16") || dtype.contains("bfloat16") || dtype.contains("float16") { return .bf16 }
        }
        return nil
    }

    private static func detectQuantFromSafetensorsDtypes(_ params: [String: Int64]) -> QuantizationType? {
        guard !params.isEmpty else { return nil }
        let total = Double(params.values.reduce(0, +))
        guard total > 0 else { return nil }

        let fp8Count = Double((params["F8_E4M3"] ?? 0) + (params["F8_E5M2"] ?? 0))
        let int8Count = Double((params["I8"] ?? 0) + (params["U8"] ?? 0))
        let u4Count = Double((params["U4"] ?? 0) + (params["I4"] ?? 0))
        let bf16Count = Double((params["BF16"] ?? 0) + (params["F16"] ?? 0))

        if u4Count / total > 0.3 && fp8Count / total > 0.1 { return .fp4fp8Mixed }
        if u4Count / total > 0.4 { return .int4 }
        if fp8Count / total > 0.4 { return .fp8 }
        if int8Count / total > 0.4 { return .int8 }
        if bf16Count / total > 0.4 { return .bf16 }
        return nil
    }

    private static func estimateBytesFromSafetensorsDtypes(_ params: [String: Int64]) -> Int64 {
        var totalBytes: Double = 0
        for (dtype, count) in params {
            let bpp: Double
            switch dtype.uppercased() {
            case "F64", "I64": bpp = 8.0
            case "F32", "I32", "U32": bpp = 4.0
            case "BF16", "F16", "I16", "U16": bpp = 2.0
            case "F8_E4M3", "F8_E5M2", "I8", "U8": bpp = 1.0
            case "I4", "U4", "F4": bpp = 0.5
            default: bpp = 2.0
            }
            totalBytes += Double(count) * bpp
        }
        return Int64(totalBytes)
    }

    static func detectQuantFromName(_ text: String) -> QuantizationType? {
        let lower = text.lowercased()
        if lower.contains("w8a8") || lower.contains("int8") { return .int8 }
        if lower.contains("nvfp4") || lower.contains("mxfp4") { return .nvfp4 }
        if lower.contains("fp4") && lower.contains("fp8") { return .fp4fp8Mixed }
        if lower.contains("fp8") { return .fp8 }
        if lower.contains("awq") || lower.contains("gptq") || lower.contains("int4") || lower.contains("w4a16") { return .int4 }
        if lower.contains("q8_0") || lower.contains("q8-0") { return .ggufQ8 }
        if lower.contains("q4_k_m") || lower.contains("q4-k-m") || lower.contains("q4_0") || lower.contains("iq4") { return .ggufQ4KM }
        if lower.contains("q3_k") || lower.contains("q3-k") || lower.contains("q2_k") { return .ggufQ3KM }
        if lower.contains("bf16") || lower.contains("fp16") || lower.contains("f16") { return .bf16 }
        return nil
    }

    static func extractParamBillionsFromName(_ name: String) -> Double? {
        let pattern = #"(?i)(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bt])(?:$|[-_/\.])"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(name.startIndex..<name.endIndex, in: name)
        guard let match = regex.firstMatch(in: name, range: range),
              let numRange = Range(match.range(at: 1), in: name),
              let unitRange = Range(match.range(at: 2), in: name),
              let val = Double(name[numRange]) else {
            return nil
        }
        let unit = name[unitRange].lowercased()
        return unit == "t" ? val * 1000.0 : val
    }

    static func extractActiveBillionsFromName(_ name: String) -> Double? {
        let pattern = #"(?i)[-_]A(\d+(?:\.\d+)?)B"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(name.startIndex..<name.endIndex, in: name)
        guard let match = regex.firstMatch(in: name, range: range),
              let numRange = Range(match.range(at: 1), in: name),
              let val = Double(name[numRange]) else {
            return nil
        }
        return val
    }
}
