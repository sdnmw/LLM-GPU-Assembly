using System.Reflection;
using System.Text.Json;
using LLMComputeCalculator.Models;

namespace LLMComputeCalculator.Services;

public static class CatalogLoader
{
    private static CatalogBundle? _cached;

    public static CatalogBundle Load()
    {
        if (_cached != null) return _cached;

        var asm = Assembly.GetExecutingAssembly();
        using var stream = asm.GetManifestResourceStream("LLMComputeCalculator.Assets.catalog.json")
            ?? throw new InvalidOperationException("Embedded resource catalog.json not found.");
        var options = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        };
        _cached = JsonSerializer.Deserialize<CatalogBundle>(stream, options)
            ?? throw new InvalidOperationException("Failed to deserialize catalog.json.");
        return _cached;
    }
}

public static class ImportedModelStore
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private static string StoragePath
    {
        get
        {
            var appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            var dir = Path.Combine(appData, "LLMComputeCalculator");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, "imported_models.json");
        }
    }

    public static List<LLMModelSpec> Load()
    {
        try
        {
            var path = StoragePath;
            if (!File.Exists(path)) return new();
            var json = File.ReadAllText(path);
            return JsonSerializer.Deserialize<List<LLMModelSpec>>(json, JsonOpts) ?? new();
        }
        catch
        {
            return new();
        }
    }

    public static void Save(IEnumerable<LLMModelSpec> models)
    {
        try
        {
            var json = JsonSerializer.Serialize(models.ToList(), JsonOpts);
            File.WriteAllText(StoragePath, json);
        }
        catch
        {
            // Ignore disk errors gracefully
        }
    }
}
