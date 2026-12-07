using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using LLMComputeCalculator.Models;

namespace LLMComputeCalculator.Services;

public enum ModelHubSource
{
    HuggingFace,
    HfMirror,
    ModelScope
}

public static class ModelHubSourceExtensions
{
    public static string DisplayName(this ModelHubSource src) => src switch
    {
        ModelHubSource.HuggingFace => "Hugging Face",
        ModelHubSource.HfMirror => "HF-Mirror (国内镜像)",
        ModelHubSource.ModelScope => "ModelScope 魔搭",
        _ => "ModelScope 魔搭"
    };

    public static string Host(this ModelHubSource src) => src switch
    {
        ModelHubSource.HuggingFace => "huggingface.co",
        ModelHubSource.HfMirror => "hf-mirror.com",
        ModelHubSource.ModelScope => "modelscope.cn",
        _ => "modelscope.cn"
    };

    public static string ShortTag(this ModelHubSource src) => src switch
    {
        ModelHubSource.HuggingFace => "HF",
        ModelHubSource.HfMirror => "HF-Mirror",
        ModelHubSource.ModelScope => "ModelScope",
        _ => "ModelScope"
    };

    public static string RepoWebUrl(this ModelHubSource src, string repoId) => src switch
    {
        ModelHubSource.ModelScope => $"https://modelscope.cn/models/{repoId}",
        _ => $"https://{src.Host()}/{repoId}"
    };
}

public sealed record RemoteModelSearchItem(
    string Id,
    string RepoId,
    long Downloads,
    long Likes,
    string PipelineTag,
    ModelHubSource Source);

public sealed record RemoteRepoFile(string FilePath, long Size)
{
    public string FileName => Path.GetFileName(FilePath);
    public string LowerPath => FilePath.ToLowerInvariant();
    public bool IsSafetensors => LowerPath.EndsWith(".safetensors");
    public bool IsGguf => LowerPath.EndsWith(".gguf");
    public bool IsPyTorchBin => LowerPath.EndsWith(".bin") &&
        (LowerPath.Contains("pytorch_model") || LowerPath.Contains("model") || LowerPath.Contains("consolidated"));
    public double SizeGiB => Size / 1_073_741_824.0;
    public double SizeGBDecimal => Size / 1_000_000_000.0;

    public override string ToString() => $"{FileName} ({SizeGiB:F2} GiB)";
}

public sealed record ParsedModelConfig(
    int NumLayers,
    int HiddenSize,
    int NumAttentionHeads,
    int NumKVHeads,
    int HeadDim,
    int MaxContextTokens,
    bool IsMoE,
    int NumExperts,
    int NumExpertsPerTok,
    int NumSharedExperts,
    string AttentionType,
    double? CompressedKVBytesPerTokenFP16,
    bool SupportsSpeculativeDecoding,
    QuantizationOption? ConfigQuantHint,
    string ModelType);

public sealed record RemoteModelInspection(
    string RepoId,
    ModelHubSource Source,
    string WebUrl,
    long TotalWeightBytes,
    double WeightGBDecimal,
    double WeightGiBBinary,
    string WeightSourceDescription,
    int WeightFileCount,
    List<RemoteRepoFile> AvailableGgufFiles,
    RemoteRepoFile? SelectedGgufFile,
    QuantizationOption DetectedQuant,
    bool ConfigParsed,
    string ParsedConfigSummary,
    LLMModelSpec Spec);

public sealed class ModelHubService
{
    public static readonly ModelHubService Shared = new();

    private readonly HttpClient _http;

    private ModelHubService()
    {
        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(25) };
        _http.DefaultRequestHeaders.UserAgent.ParseAdd("LLMComputeCalculator/1.2 (Windows)");
        _http.DefaultRequestHeaders.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
    }

    public async Task<List<RemoteModelSearchItem>> SearchModelsAsync(string query, ModelHubSource source)
    {
        var trimmed = query.Trim();
        if (string.IsNullOrEmpty(trimmed)) return new();

        return source switch
        {
            ModelHubSource.ModelScope => await SearchModelScopeAsync(trimmed),
            _ => await SearchHuggingFaceAsync(trimmed, source)
        };
    }

    private async Task<List<RemoteModelSearchItem>> SearchHuggingFaceAsync(string query, ModelHubSource source)
    {
        var url = $"https://{source.Host()}/api/models?search={Uri.EscapeDataString(query)}&limit=25&sort=downloads&direction=-1";
        using var resp = await _http.GetAsync(url);
        var body = await resp.Content.ReadAsStringAsync();
        ValidateHttp(resp, body);

        using var doc = JsonDocument.Parse(body);
        if (doc.RootElement.ValueKind != JsonValueKind.Array)
            throw new InvalidOperationException("Hugging Face 返回格式异常");

        var list = new List<RemoteModelSearchItem>();
        foreach (var el in doc.RootElement.EnumerateArray())
        {
            var repoId = GetStr(el, "id") ?? GetStr(el, "modelId");
            if (string.IsNullOrEmpty(repoId)) continue;
            var downloads = GetLong(el, "downloads");
            var likes = GetLong(el, "likes");
            var pipeline = GetStr(el, "pipeline_tag") ?? "text-generation";
            list.Add(new RemoteModelSearchItem($"{source.ShortTag()}:{repoId}", repoId, downloads, likes, pipeline, source));
        }
        return list;
    }

    private async Task<List<RemoteModelSearchItem>> SearchModelScopeAsync(string query)
    {
        try
        {
            var payload = JsonSerializer.Serialize(new
            {
                PageSize = 25,
                PageNumber = 1,
                SortBy = "Default",
                Target = "",
                SingleCriterion = Array.Empty<object>(),
                Name = query
            });
            using var req = new HttpRequestMessage(HttpMethod.Put, "https://modelscope.cn/api/v1/dolphin/models")
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            using var resp = await _http.SendAsync(req);
            if (resp.IsSuccessStatusCode)
            {
                var body = await resp.Content.ReadAsStringAsync();
                var items = ParseModelScopeSearchResponse(body);
                if (items.Count > 0) return items;
            }
        }
        catch
        {
            // Fall through to GET endpoint
        }

        var fallbackUrl = $"https://modelscope.cn/api/v1/models?PageNumber=1&PageSize=25&Name={Uri.EscapeDataString(query)}";
        using (var resp = await _http.GetAsync(fallbackUrl))
        {
            var body = await resp.Content.ReadAsStringAsync();
            ValidateHttp(resp, body);
            var items = ParseModelScopeSearchResponse(body);
            if (items.Count > 0) return items;
        }

        if (query.Contains('/'))
        {
            return [new RemoteModelSearchItem($"ModelScope:{query}", query, 0, 0, "direct-repo", ModelHubSource.ModelScope)];
        }
        return new();
    }

    private static List<RemoteModelSearchItem> ParseModelScopeSearchResponse(string json)
    {
        var results = new List<RemoteModelSearchItem>();
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            JsonElement arr = default;
            if (root.TryGetProperty("Data", out var dataObj))
            {
                if (dataObj.TryGetProperty("Model", out var modelObj) && modelObj.TryGetProperty("Models", out var m1))
                    arr = m1;
                else if (dataObj.TryGetProperty("Models", out var m2))
                    arr = m2;
            }
            else if (root.TryGetProperty("Models", out var m3))
            {
                arr = m3;
            }

            if (arr.ValueKind != JsonValueKind.Array) return results;

            foreach (var item in arr.EnumerateArray())
            {
                var owner = GetStr(item, "Path");
                if (string.IsNullOrEmpty(owner) && item.TryGetProperty("Organization", out var org))
                    owner = GetStr(org, "Name");
                var name = GetStr(item, "Name") ?? "";
                string repoId;
                if (name.Contains('/')) repoId = name;
                else if (!string.IsNullOrEmpty(owner) && !string.IsNullOrEmpty(name)) repoId = $"{owner}/{name}";
                else continue;

                var downloads = GetLong(item, "Downloads");
                if (downloads == 0) downloads = GetLong(item, "DownloadCount");
                var likes = GetLong(item, "Stars");
                if (likes == 0) likes = GetLong(item, "Likes");
                var task = "text-generation";
                if (item.TryGetProperty("Tasks", out var tasks) && tasks.ValueKind == JsonValueKind.Array && tasks.GetArrayLength() > 0)
                    task = GetStr(tasks[0], "Name") ?? "text-generation";

                results.Add(new RemoteModelSearchItem($"ModelScope:{repoId}", repoId, downloads, likes, task, ModelHubSource.ModelScope));
            }
        }
        catch
        {
            // Ignore malformed JSON
        }
        return results;
    }

    public async Task<RemoteModelInspection> InspectModelAsync(string rawRepoId, ModelHubSource source, string? selectedGgufPath = null)
    {
        var repoId = SanitizeRepoId(rawRepoId);
        if (!repoId.Contains('/') || repoId.Split('/', StringSplitOptions.RemoveEmptyEntries).Length < 2)
            throw new InvalidOperationException("仓库 ID 格式不正确，请输入形如 owner/model-name 的完整名称（例如 Qwen/Qwen3-32B）。");

        List<RemoteRepoFile> files;
        long? hfTotalParams = null;
        var hfSafetensorsParams = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);

        if (source == ModelHubSource.ModelScope)
        {
            files = await FetchModelScopeFilesAsync(repoId);
        }
        else
        {
            var meta = await FetchHuggingFaceRepoMetaAsync(repoId, source);
            files = meta.Files;
            hfTotalParams = meta.TotalParams;
            hfSafetensorsParams = meta.SafetensorsParams;
        }

        var hasIndexJson = files.Any(f => string.Equals(f.FileName, "model.safetensors.index.json", StringComparison.OrdinalIgnoreCase));
        var hasConfigJson = files.Any(f => string.Equals(f.FileName, "config.json", StringComparison.OrdinalIgnoreCase)) || files.Count == 0;

        var configTask = hasConfigJson ? TryFetchRawFileAsync(repoId, "config.json", source) : Task.FromResult<string?>(null);
        var indexTask = hasIndexJson ? TryFetchRawFileAsync(repoId, "model.safetensors.index.json", source) : Task.FromResult<string?>(null);

        await Task.WhenAll(configTask, indexTask);

        var indexTotalSize = indexTask.Result != null ? ParseSafetensorsIndexTotalSize(indexTask.Result) : null;
        var parsedConfig = configTask.Result != null ? ParseConfigJson(configTask.Result) : null;

        return BuildInspection(repoId, source, files, indexTotalSize, hfTotalParams, hfSafetensorsParams, parsedConfig, selectedGgufPath);
    }

    private async Task<(List<RemoteRepoFile> Files, long? TotalParams, Dictionary<string, long> SafetensorsParams)> FetchHuggingFaceRepoMetaAsync(string repoId, ModelHubSource source)
    {
        var encoded = EncodePathSegments(repoId);
        var url = $"https://{source.Host()}/api/models/{encoded}?blobs=true";
        using var resp = await _http.GetAsync(url);
        var body = await resp.Content.ReadAsStringAsync();
        ValidateHttp(resp, body);

        using var doc = JsonDocument.Parse(body);
        var root = doc.RootElement;
        var files = new List<RemoteRepoFile>();

        if (root.TryGetProperty("siblings", out var siblings) && siblings.ValueKind == JsonValueKind.Array)
        {
            foreach (var s in siblings.EnumerateArray())
            {
                var path = GetStr(s, "rfilename");
                if (string.IsNullOrEmpty(path)) continue;
                long size = 0;
                if (s.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == JsonValueKind.Object)
                    size = GetLong(lfs, "size");
                if (size == 0)
                    size = GetLong(s, "size");
                files.Add(new RemoteRepoFile(path, size));
            }
        }

        long? totalParams = null;
        var stParams = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);
        if (root.TryGetProperty("safetensors", out var st) && st.ValueKind == JsonValueKind.Object)
        {
            var t = GetLong(st, "total");
            if (t > 0) totalParams = t;
            if (st.TryGetProperty("parameters", out var pObj) && pObj.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in pObj.EnumerateObject())
                {
                    if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt64(out var num))
                        stParams[prop.Name] = num;
                }
            }
        }

        return (files, totalParams, stParams);
    }

    private async Task<List<RemoteRepoFile>> FetchModelScopeFilesAsync(string repoId)
    {
        var encoded = EncodePathSegments(repoId);
        var url = $"https://modelscope.cn/api/v1/models/{encoded}/repo/files?Revision=master&Recursive=True";
        using var resp = await _http.GetAsync(url);
        var body = await resp.Content.ReadAsStringAsync();
        ValidateHttp(resp, body);

        var list = new List<RemoteRepoFile>();
        using var doc = JsonDocument.Parse(body);
        if (doc.RootElement.TryGetProperty("Data", out var dataObj) &&
            dataObj.TryGetProperty("Files", out var filesArr) &&
            filesArr.ValueKind == JsonValueKind.Array)
        {
            foreach (var f in filesArr.EnumerateArray())
            {
                var type = GetStr(f, "Type") ?? "blob";
                if (string.Equals(type, "tree", StringComparison.OrdinalIgnoreCase)) continue;
                var path = GetStr(f, "Path") ?? GetStr(f, "Name") ?? "";
                if (string.IsNullOrEmpty(path)) continue;
                var size = GetLong(f, "Size");
                list.Add(new RemoteRepoFile(path, size));
            }
        }
        return list;
    }

    private async Task<string?> TryFetchRawFileAsync(string repoId, string filePath, ModelHubSource source)
    {
        var encodedRepo = EncodePathSegments(repoId);
        var encodedFile = EncodePathSegments(filePath);
        var primaryUrl = source == ModelHubSource.ModelScope
            ? $"https://modelscope.cn/models/{encodedRepo}/resolve/master/{encodedFile}"
            : $"https://{source.Host()}/{encodedRepo}/resolve/main/{encodedFile}";

        try
        {
            using var resp = await _http.GetAsync(primaryUrl);
            if (resp.IsSuccessStatusCode)
                return await resp.Content.ReadAsStringAsync();
        }
        catch { }

        if (source == ModelHubSource.ModelScope)
        {
            try
            {
                var fallback = $"https://modelscope.cn/api/v1/models/{encodedRepo}/repo?Revision=master&FilePath={Uri.EscapeDataString(filePath)}";
                using var resp = await _http.GetAsync(fallback);
                if (resp.IsSuccessStatusCode)
                    return await resp.Content.ReadAsStringAsync();
            }
            catch { }
        }
        return null;
    }

    private static long? ParseSafetensorsIndexTotalSize(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.TryGetProperty("metadata", out var meta) &&
                meta.TryGetProperty("total_size", out var ts))
            {
                if (ts.ValueKind == JsonValueKind.Number && ts.TryGetInt64(out var n)) return n;
                if (ts.ValueKind == JsonValueKind.String && long.TryParse(ts.GetString(), out var s)) return s;
            }
        }
        catch { }
        return null;
    }

    private static ParsedModelConfig? ParseConfigJson(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            JsonElement textCfg = root;
            if (root.TryGetProperty("text_config", out var tc) && tc.ValueKind == JsonValueKind.Object) textCfg = tc;
            else if (root.TryGetProperty("llm_config", out var lc) && lc.ValueKind == JsonValueKind.Object) textCfg = lc;
            else if (root.TryGetProperty("language_config", out var lgc) && lgc.ValueKind == JsonValueKind.Object) textCfg = lgc;

            int IntVal(string[] keys, int fallback)
            {
                foreach (var k in keys)
                {
                    if (textCfg.TryGetProperty(k, out var v1) && v1.ValueKind == JsonValueKind.Number && v1.TryGetInt32(out var n1)) return n1;
                    if (root.TryGetProperty(k, out var v2) && v2.ValueKind == JsonValueKind.Number && v2.TryGetInt32(out var n2)) return n2;
                }
                return fallback;
            }

            var numLayers = IntVal(["num_hidden_layers", "n_layer", "num_layers", "n_layers"], 32);
            var hiddenSize = IntVal(["hidden_size", "n_embd", "d_model"], 4096);
            var numAttnHeads = Math.Max(1, IntVal(["num_attention_heads", "n_head", "num_heads"], 32));
            var numKVHeads = Math.Max(1, IntVal(["num_key_value_heads", "num_kv_heads", "n_head_kv"], numAttnHeads));
            var headDim = Math.Max(16, IntVal(["head_dim"], hiddenSize / numAttnHeads));
            var maxContext = IntVal(["max_position_embeddings", "model_max_length", "seq_length", "max_seq_len"], 131072);
            var modelType = (GetStr(textCfg, "model_type") ?? GetStr(root, "model_type") ?? "").ToLowerInvariant();

            var numExperts = IntVal(["n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts"], 0);
            var numExpertsPerTok = IntVal(["num_experts_per_tok", "top_k", "moe_top_k"], 0);
            var numSharedExperts = IntVal(["n_shared_experts", "num_shared_experts"], 0);
            var isMoE = numExperts > 1;

            var kvLoraRank = IntVal(["kv_lora_rank"], 0);
            var qkRopeHeadDim = IntVal(["qk_rope_head_dim"], 64);
            var hasCompressRatios = textCfg.TryGetProperty("compress_ratios", out var cr1) || root.TryGetProperty("compress_ratios", out cr1);

            string attentionType;
            double? compressedKV;
            if (hasCompressRatios || modelType.Contains("csa"))
            {
                if (modelType.Contains("ced") || modelType.Contains("csa2"))
                {
                    attentionType = "CSA2 + CED (因果编解码压缩注意力)";
                    compressedKV = numLayers * (numKVHeads * headDim) * 0.12;
                }
                else
                {
                    attentionType = "CSA + HCA (稀疏压缩混合注意力)";
                    if (cr1.ValueKind == JsonValueKind.Array && cr1.GetArrayLength() > 0)
                    {
                        double effLayers = 0;
                        foreach (var r in cr1.EnumerateArray())
                        {
                            if (r.TryGetDouble(out var rv)) effLayers += 1.0 / Math.Max(1.0, rv);
                        }
                        compressedKV = Math.Max(1600.0, effLayers * (2 * numKVHeads * headDim * 2));
                    }
                    else
                    {
                        compressedKV = (numLayers * numKVHeads * headDim * 2) * 0.5;
                    }
                }
            }
            else if (kvLoraRank > 0)
            {
                attentionType = "MLA (Multi-Head Latent Attention)";
                compressedKV = numLayers * (kvLoraRank + qkRopeHeadDim) * 2.0;
            }
            else
            {
                attentionType = "GQA (Grouped-Query Attention)";
                compressedKV = null;
            }

            var mtpLayers = IntVal(["num_nextn_predict_layers"], 0);
            var supportsSpec = mtpLayers > 0 || modelType.Contains("deepseek_v3") || modelType.Contains("deepseek_v4");

            JsonElement? qcfg = null;
            if (root.TryGetProperty("quantization_config", out var q1) && q1.ValueKind == JsonValueKind.Object) qcfg = q1;
            else if (textCfg.TryGetProperty("quantization_config", out var q2) && q2.ValueKind == JsonValueKind.Object) qcfg = q2;
            var configQuant = DetectQuantFromConfig(qcfg, textCfg);

            return new ParsedModelConfig(
                numLayers, hiddenSize, numAttnHeads, numKVHeads, headDim, maxContext,
                isMoE, numExperts, numExpertsPerTok, numSharedExperts,
                attentionType, compressedKV, supportsSpec, configQuant, modelType);
        }
        catch
        {
            return null;
        }
    }

    private static RemoteModelInspection BuildInspection(
        string repoId,
        ModelHubSource source,
        List<RemoteRepoFile> files,
        long? indexTotalSize,
        long? hfTotalParams,
        Dictionary<string, long> hfSafetensorsParams,
        ParsedModelConfig? parsedConfig,
        string? selectedGgufPath)
    {
        var allSafetensors = files.Where(f => f.IsSafetensors).ToList();
        var rootSafetensors = allSafetensors.Where(f => !f.FilePath.Contains('/')).ToList();
        var effectiveSafetensors = rootSafetensors.Count > 0
            ? rootSafetensors
            : allSafetensors.Where(f => !f.LowerPath.StartsWith("original/")).ToList();
        if (effectiveSafetensors.Count == 0) effectiveSafetensors = allSafetensors;

        var ggufFiles = files.Where(f => f.IsGguf).OrderBy(f => f.Size).ToList();
        var binFiles = files.Where(f => f.IsPyTorchBin && !f.LowerPath.StartsWith("original/")).ToList();

        long totalBytes = 0;
        int weightFileCount = 0;
        string weightSourceDesc = "";
        RemoteRepoFile? selectedGguf = null;
        QuantizationOption? ggufQuantHint = null;

        var useGguf = selectedGgufPath != null ||
            (effectiveSafetensors.Count == 0 && indexTotalSize == null && binFiles.Count == 0 && ggufFiles.Count > 0);

        if (useGguf && ggufFiles.Count > 0)
        {
            var chosen = (selectedGgufPath != null ? ggufFiles.FirstOrDefault(f => f.FilePath == selectedGgufPath) : null)
                ?? ggufFiles.FirstOrDefault(f => f.LowerPath.Contains("q4_k_m"))
                ?? ggufFiles.FirstOrDefault(f => f.LowerPath.Contains("q8_0"))
                ?? ggufFiles[0];
            selectedGguf = chosen;
            var shardGroup = FindGgufShardGroup(chosen, ggufFiles);
            totalBytes = shardGroup.Sum(f => f.Size);
            weightFileCount = shardGroup.Count;
            weightSourceDesc = shardGroup.Count > 1
                ? $"来自官方 GGUF 分片组（共 {shardGroup.Count} 片，基于 {chosen.FileName}）真实文件体积"
                : $"来自官方 GGUF 文件 {chosen.FileName} 真实体积";
            ggufQuantHint = DetectQuantFromName(chosen.FileName) ?? QuantizationOption.GgufQ4KM;
        }
        else if (indexTotalSize.HasValue && indexTotalSize.Value > 0)
        {
            totalBytes = indexTotalSize.Value;
            weightFileCount = Math.Max(1, effectiveSafetensors.Count);
            weightSourceDesc = $"来自官方 model.safetensors.index.json (metadata.total_size 精确张量字节数，共 {weightFileCount} 个分片)";
        }
        else if (effectiveSafetensors.Count > 0)
        {
            var sum = effectiveSafetensors.Sum(f => f.Size);
            if (sum > 0)
            {
                totalBytes = sum;
                weightFileCount = effectiveSafetensors.Count;
                weightSourceDesc = $"来自官方仓库 {weightFileCount} 个 .safetensors 权重文件实际大小汇总";
            }
        }

        if (totalBytes == 0 && binFiles.Count > 0)
        {
            var sum = binFiles.Sum(f => f.Size);
            if (sum > 0)
            {
                totalBytes = sum;
                weightFileCount = binFiles.Count;
                weightSourceDesc = $"来自官方仓库 {weightFileCount} 个 PyTorch .bin 权重文件实际大小汇总";
            }
        }

        if (totalBytes == 0 && hfSafetensorsParams.Count > 0)
        {
            var est = EstimateBytesFromSafetensorsDtypes(hfSafetensorsParams);
            if (est > 0)
            {
                totalBytes = est;
                weightFileCount = Math.Max(1, effectiveSafetensors.Count);
                weightSourceDesc = "来自 Hugging Face Safetensors 张量元数据 (dtype × param count)";
            }
        }

        if (totalBytes <= 0)
            throw new InvalidOperationException($"在仓库 {repoId} 中未找到公开的权重文件（.safetensors / .gguf / .bin）或该仓库需要登录授权（Gated Repo）。");

        var weightGBDecimal = totalBytes / 1_000_000_000.0;
        var weightGiBBinary = totalBytes / 1_073_741_824.0;

        var detectedQuant = ggufQuantHint
            ?? parsedConfig?.ConfigQuantHint
            ?? DetectQuantFromSafetensorsDtypes(hfSafetensorsParams)
            ?? DetectQuantFromName(repoId)
            ?? QuantizationOption.Bf16;

        double totalParamsB;
        if (hfTotalParams.HasValue && hfTotalParams.Value > 100_000_000)
            totalParamsB = hfTotalParams.Value / 1_000_000_000.0;
        else if (ExtractParamBillionsFromName(repoId) is double fromName && fromName > 0.1)
            totalParamsB = fromName;
        else
            totalParamsB = Math.Max(0.5, weightGBDecimal / Math.Max(0.35, detectedQuant.BytesPerParam));

        var isMoE = parsedConfig?.IsMoE ?? (ExtractActiveBillionsFromName(repoId) != null);
        double activeParamsB;
        if (!isMoE)
            activeParamsB = totalParamsB;
        else if (ExtractActiveBillionsFromName(repoId) is double activeFromName && activeFromName > 0.1 && activeFromName < totalParamsB)
            activeParamsB = activeFromName;
        else if (parsedConfig is { NumExperts: > 1, NumExpertsPerTok: > 0 })
        {
            var ratio = (double)(parsedConfig.NumExpertsPerTok + parsedConfig.NumSharedExperts) / (parsedConfig.NumExperts + parsedConfig.NumSharedExperts);
            activeParamsB = Math.Max(totalParamsB * 0.05, Math.Min(totalParamsB * 0.65, totalParamsB * ratio));
        }
        else
            activeParamsB = Math.Max(1.0, totalParamsB * 0.15);

        var layers = parsedConfig?.NumLayers ?? 40;
        var hidden = parsedConfig?.HiddenSize ?? 5120;
        var kvHeads = parsedConfig?.NumKVHeads ?? 8;
        var headDim = parsedConfig?.HeadDim ?? 128;
        var maxCtx = parsedConfig?.MaxContextTokens ?? 131072;
        var attnType = parsedConfig?.AttentionType ?? "GQA (Grouped-Query Attention)";
        var compressedKV = parsedConfig?.CompressedKVBytesPerTokenFP16;
        var supportsSpec = parsedConfig?.SupportsSpeculativeDecoding ?? false;

        string configSummary;
        if (parsedConfig != null)
        {
            var moeStr = parsedConfig.IsMoE ? $"MoE ({parsedConfig.NumExperts} 专家 / Top-{parsedConfig.NumExpertsPerTok})" : "Dense";
            var ctxStr = parsedConfig.MaxContextTokens >= 1_000_000 ? "1M" : $"{parsedConfig.MaxContextTokens / 1024}K";
            configSummary = $"{parsedConfig.NumLayers} 层 · hidden {parsedConfig.HiddenSize} · KV 头 {parsedConfig.NumKVHeads} · head_dim {parsedConfig.HeadDim} · 上下文 {ctxStr} · {moeStr} · {parsedConfig.AttentionType}";
        }
        else
        {
            configSummary = "仓库未提供标准 config.json（如纯 GGUF 仓），权重已按官方真实文件大小锁定，KV 按默认 40L/8KVH/128D 估算";
        }

        var repoParts = repoId.Split('/');
        var baseName = repoParts.Length > 0 ? repoParts[^1] : repoId;
        var shortModelName = selectedGguf != null ? $"{baseName} [{selectedGguf.FileName}]" : baseName;
        var specId = $"remote-{source.ShortTag().ToLowerInvariant()}-{repoId.ToLowerInvariant().Replace('/', '-')}" +
            (selectedGguf != null ? $"-{selectedGguf.FileName.ToLowerInvariant()}" : "");

        var note = $"【{source.ShortTag()} 官方真实权重】实测 {weightGBDecimal:F2} GB ({weightGiBBinary:F2} GiB) · {weightSourceDesc}。" +
            (parsedConfig != null ? "已自动解析官方 config.json。" : "未检测到 config.json，KV 使用保守默认值。");

        var spec = new LLMModelSpec
        {
            Id = specId,
            Name = $"{shortModelName} ({source.ShortTag()})",
            Family = EnumLabels.RemoteFamily,
            TotalParamsB = totalParamsB,
            ActivePrefillParamsB = activeParamsB,
            ActiveDecodeParamsB = activeParamsB,
            IsMoE = isMoE,
            NumLayers = layers,
            HiddenSize = hidden,
            NumKVHeads = kvHeads,
            HeadDim = headDim,
            MaxContextTokens = maxCtx,
            AttentionType = attnType,
            CompressedKVBytesPerTokenFP16 = compressedKV,
            VerifiedCheckpointGiB = new Dictionary<string, double> { [detectedQuant.DisplayName] = weightGiBBinary },
            SupportsSpeculativeDecoding = supportsSpec,
            NativeQuantNote = note,
            SourceURL = source.RepoWebUrl(repoId),
            PreferredQuant = detectedQuant.DisplayName
        };

        return new RemoteModelInspection(
            repoId, source, source.RepoWebUrl(repoId), totalBytes,
            weightGBDecimal, weightGiBBinary, weightSourceDesc, weightFileCount,
            ggufFiles, selectedGguf, detectedQuant, parsedConfig != null, configSummary, spec);
    }

    private static string SanitizeRepoId(string raw)
    {
        var s = raw.Trim();
        string[] prefixes =
        [
            "https://huggingface.co/",
            "http://huggingface.co/",
            "https://hf-mirror.com/",
            "http://hf-mirror.com/",
            "https://modelscope.cn/models/",
            "http://modelscope.cn/models/",
            "https://www.modelscope.cn/models/"
        ];
        foreach (var p in prefixes)
        {
            if (s.StartsWith(p, StringComparison.OrdinalIgnoreCase))
            {
                s = s[p.Length..];
                break;
            }
        }
        var parts = s.Split('/', StringSplitOptions.RemoveEmptyEntries);
        return parts.Length >= 2 ? $"{parts[0]}/{parts[1]}" : s;
    }

    private static string EncodePathSegments(string path) =>
        string.Join("/", path.Split('/').Select(Uri.EscapeDataString));

    private static void ValidateHttp(HttpResponseMessage resp, string body)
    {
        if (resp.IsSuccessStatusCode) return;
        var code = (int)resp.StatusCode;
        if (code is 401 or 403)
            throw new InvalidOperationException($"接口返回错误 (HTTP {code})：无权访问该仓库（可能需要登录授权或 Token）。");
        if (code == 404)
            throw new InvalidOperationException("接口返回错误 (HTTP 404)：未找到该模型仓库，请检查 Repo ID 是否正确。");
        var snippet = body.Length > 200 ? body[..200] : body;
        throw new InvalidOperationException($"接口返回错误 (HTTP {code})：{(string.IsNullOrWhiteSpace(snippet) ? "请求被拒绝" : snippet)}");
    }

    private static List<RemoteRepoFile> FindGgufShardGroup(RemoteRepoFile target, List<RemoteRepoFile> allGgufs)
    {
        var m = Regex.Match(target.FilePath, @"-\d{5}-of-\d{5}\.gguf$", RegexOptions.IgnoreCase);
        if (!m.Success) return [target];
        var prefix = target.FilePath[..m.Index];
        var group = allGgufs.Where(f => f.FilePath.StartsWith(prefix, StringComparison.Ordinal)).ToList();
        return group.Count > 0 ? group : [target];
    }

    private static QuantizationOption? DetectQuantFromConfig(JsonElement? qcfg, JsonElement root)
    {
        if (qcfg.HasValue)
        {
            var q = qcfg.Value;
            var method = (GetStr(q, "quant_method") ?? "").ToLowerInvariant();
            var fmt = (GetStr(q, "fmt") ?? "").ToLowerInvariant();
            var bits = (int)GetLong(q, "bits");

            if (method.Contains("fp8") || fmt.Contains("e4m3") || fmt.Contains("fp8"))
                return (method.Contains("fp4") || fmt.Contains("fp4")) ? QuantizationOption.Fp4Fp8Mixed : QuantizationOption.Fp8;
            if (method.Contains("mxfp4") || method.Contains("nvfp4") || method.Contains("fp4"))
                return QuantizationOption.Nvfp4;
            if (method.Contains("awq") || method.Contains("gptq") || method.Contains("marlin") || bits == 4)
                return QuantizationOption.Int4;
            if (method.Contains("smoothquant") || method.Contains("w8a8") || bits == 8)
                return QuantizationOption.Int8;
        }

        var dtype = (GetStr(root, "torch_dtype") ?? "").ToLowerInvariant();
        if (dtype.Contains("fp8") || dtype.Contains("float8")) return QuantizationOption.Fp8;
        if (dtype.Contains("bf16") || dtype.Contains("bfloat16") || dtype.Contains("float16")) return QuantizationOption.Bf16;
        return null;
    }

    private static QuantizationOption? DetectQuantFromSafetensorsDtypes(Dictionary<string, long> dtypes)
    {
        if (dtypes.Count == 0) return null;
        double total = dtypes.Values.Sum();
        if (total <= 0) return null;

        long Get(string k) => dtypes.TryGetValue(k, out var v) ? v : 0;
        var fp8 = (double)(Get("F8_E4M3") + Get("F8_E5M2"));
        var int8 = (double)(Get("I8") + Get("U8"));
        var u4 = (double)(Get("U4") + Get("I4"));
        var bf16 = (double)(Get("BF16") + Get("F16"));

        if (u4 / total > 0.3 && fp8 / total > 0.1) return QuantizationOption.Fp4Fp8Mixed;
        if (u4 / total > 0.4) return QuantizationOption.Int4;
        if (fp8 / total > 0.4) return QuantizationOption.Fp8;
        if (int8 / total > 0.4) return QuantizationOption.Int8;
        if (bf16 / total > 0.4) return QuantizationOption.Bf16;
        return null;
    }

    private static long EstimateBytesFromSafetensorsDtypes(Dictionary<string, long> dtypes)
    {
        double total = 0;
        foreach (var (dtype, count) in dtypes)
        {
            var bpp = dtype.ToUpperInvariant() switch
            {
                "F64" or "I64" => 8.0,
                "F32" or "I32" or "U32" => 4.0,
                "BF16" or "F16" or "I16" or "U16" => 2.0,
                "F8_E4M3" or "F8_E5M2" or "I8" or "U8" => 1.0,
                "I4" or "U4" or "F4" => 0.5,
                _ => 2.0
            };
            total += count * bpp;
        }
        return (long)total;
    }

    private static QuantizationOption? DetectQuantFromName(string text)
    {
        var lower = text.ToLowerInvariant();
        if (lower.Contains("w8a8") || lower.Contains("int8")) return QuantizationOption.Int8;
        if (lower.Contains("nvfp4") || lower.Contains("mxfp4")) return QuantizationOption.Nvfp4;
        if (lower.Contains("fp4") && lower.Contains("fp8")) return QuantizationOption.Fp4Fp8Mixed;
        if (lower.Contains("fp8")) return QuantizationOption.Fp8;
        if (lower.Contains("awq") || lower.Contains("gptq") || lower.Contains("int4") || lower.Contains("w4a16")) return QuantizationOption.Int4;
        if (lower.Contains("q8_0") || lower.Contains("q8-0")) return QuantizationOption.GgufQ8;
        if (lower.Contains("q4_k_m") || lower.Contains("q4-k-m") || lower.Contains("q4_0") || lower.Contains("iq4")) return QuantizationOption.GgufQ4KM;
        if (lower.Contains("q3_k") || lower.Contains("q3-k") || lower.Contains("q2_k")) return QuantizationOption.GgufQ3KM;
        if (lower.Contains("bf16") || lower.Contains("fp16") || lower.Contains("f16")) return QuantizationOption.Bf16;
        return null;
    }

    private static double? ExtractParamBillionsFromName(string name)
    {
        var m = Regex.Match(name, @"(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bt])(?:$|[-_/\.])", RegexOptions.IgnoreCase);
        if (!m.Success || !double.TryParse(m.Groups[1].Value, out var val)) return null;
        return m.Groups[2].Value.Equals("t", StringComparison.OrdinalIgnoreCase) ? val * 1000.0 : val;
    }

    private static double? ExtractActiveBillionsFromName(string name)
    {
        var m = Regex.Match(name, @"[-_]A(\d+(?:\.\d+)?)B", RegexOptions.IgnoreCase);
        if (!m.Success || !double.TryParse(m.Groups[1].Value, out var val)) return null;
        return val;
    }

    private static string? GetStr(JsonElement el, string prop) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static long GetLong(JsonElement el, string prop)
    {
        if (!el.TryGetProperty(prop, out var v)) return 0;
        if (v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out var n)) return n;
        if (v.ValueKind == JsonValueKind.String && long.TryParse(v.GetString(), out var s)) return s;
        return 0;
    }
}
