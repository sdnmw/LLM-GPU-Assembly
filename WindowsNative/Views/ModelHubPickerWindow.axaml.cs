using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using LLMComputeCalculator.Models;
using LLMComputeCalculator.Services;

namespace LLMComputeCalculator.Views;

public partial class ModelHubPickerWindow : Window
{
    private static readonly (string Label, string RepoId)[] PopularRepos =
    [
        ("DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Flash-0731"),
        ("Qwen3-32B", "Qwen/Qwen3-32B"),
        ("Qwen3-235B-A22B-FP8", "Qwen/Qwen3-235B-A22B-FP8"),
        ("Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-72B-Instruct"),
        ("GLM-4.5-Air", "ZhipuAI/GLM-4.5-Air"),
        ("Kimi-K2-Instruct", "moonshotai/Kimi-K2-Instruct")
    ];

    private ModelHubSource _selectedSource = ModelHubSource.ModelScope;
    private List<RemoteModelSearchItem> _searchResults = new();
    private string? _searchError;
    private bool _isSearching;
    private string? _selectedRepoId;
    private bool _isInspecting;
    private string? _inspectError;
    private RemoteModelInspection? _inspection;

    public (LLMModelSpec Spec, QuantizationOption DetectedQuant)? ImportedResult { get; private set; }

    public ModelHubPickerWindow()
    {
        InitializeComponent();

        SrcModelScope.IsCheckedChanged += (_, _) => { if (SrcModelScope.IsChecked == true) SetSource(ModelHubSource.ModelScope); };
        SrcHfMirror.IsCheckedChanged += (_, _) => { if (SrcHfMirror.IsChecked == true) SetSource(ModelHubSource.HfMirror); };
        SrcHuggingFace.IsCheckedChanged += (_, _) => { if (SrcHuggingFace.IsChecked == true) SetSource(ModelHubSource.HuggingFace); };

        QueryBox.TextChanged += (_, _) =>
        {
            var txt = (QueryBox.Text ?? "").Trim();
            DirectInspectBtn.IsVisible = txt.Contains('/');
        };
        QueryBox.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter)
            {
                var txt = (QueryBox.Text ?? "").Trim();
                if (txt.Contains('/')) _ = InspectRepoAsync(txt, null);
                else _ = RunSearchAsync();
            }
        };

        SearchBtn.Click += (_, _) => _ = RunSearchAsync();
        DirectInspectBtn.Click += (_, _) =>
        {
            var txt = (QueryBox.Text ?? "").Trim();
            if (!string.IsNullOrEmpty(txt)) _ = InspectRepoAsync(txt, null);
        };

        CancelBtn.Click += (_, _) => Close();
        ImportBtn.Click += (_, _) =>
        {
            if (_inspection != null)
            {
                ImportedResult = (_inspection.Spec, _inspection.DetectedQuant);
                Close();
            }
        };

        BuildPopularChips();
        RenderResultsPane();
        RenderInspectorPane();
    }

    private void SetSource(ModelHubSource src)
    {
        _selectedSource = src;
        ResultsHeaderText.Text = $"搜索结果（{src.ShortTag()}）";
    }

    private void BuildPopularChips()
    {
        foreach (var (label, repoId) in PopularRepos)
        {
            var chip = new Button
            {
                Content = label,
                FontSize = 11.5,
                Padding = new Thickness(8, 3),
                Margin = new Thickness(0, 0, 6, 4),
                CornerRadius = new CornerRadius(5),
                Background = new SolidColorBrush(Color.Parse("#1A2563EB")),
                Foreground = new SolidColorBrush(Color.Parse("#1D4ED8"))
            };
            chip.Click += (_, _) =>
            {
                QueryBox.Text = repoId;
                _ = InspectRepoAsync(repoId, null);
            };
            PopularPanel.Children.Add(chip);
        }
    }

    private async Task RunSearchAsync()
    {
        var q = (QueryBox.Text ?? "").Trim();
        if (string.IsNullOrEmpty(q) || _isSearching) return;

        _isSearching = true;
        _searchError = null;
        SearchingBadge.IsVisible = true;
        SearchBtn.IsEnabled = false;
        RenderResultsPane();

        try
        {
            _searchResults = await ModelHubService.Shared.SearchModelsAsync(q, _selectedSource);
            if (_searchResults.Count == 0)
            {
                _searchError = $"未找到匹配「{q}」的公开模型。如果知道完整 Repo ID（如 owner/model），可直接输入并点击「直接解析权重」。";
            }
        }
        catch (Exception ex)
        {
            _searchError = ex.Message;
            _searchResults = new();
        }
        finally
        {
            _isSearching = false;
            SearchingBadge.IsVisible = false;
            SearchBtn.IsEnabled = true;
            RenderResultsPane();
        }
    }

    private async Task InspectRepoAsync(string repoId, string? ggufPath)
    {
        _selectedRepoId = repoId;
        _isInspecting = true;
        _inspectError = null;
        ImportBtn.IsEnabled = false;
        RenderResultsPane();
        RenderInspectorPane();

        try
        {
            _inspection = await ModelHubService.Shared.InspectModelAsync(repoId, _selectedSource, ggufPath);
            FooterStatusText.Text = $"将锁定官方真实权重 {_inspection.WeightGiBBinary:F2} GiB ({_inspection.DetectedQuant.ShortLabel}) 导入计算器并自动算卡";
            ImportBtn.IsEnabled = true;
        }
        catch (Exception ex)
        {
            _inspectError = ex.Message;
            _inspection = null;
            FooterStatusText.Text = "支持 Hugging Face、HF-Mirror 及 ModelScope 公开模型仓库";
            ImportBtn.IsEnabled = false;
        }
        finally
        {
            _isInspecting = false;
            RenderInspectorPane();
        }
    }

    private void RenderResultsPane()
    {
        ResultsListHost.Children.Clear();

        if (!string.IsNullOrEmpty(_searchError))
        {
            var errBox = new StackPanel { Spacing = 8, Margin = new Thickness(6) };
            errBox.Children.Add(new TextBlock
            {
                Text = "⚠ 搜索遇到问题",
                FontSize = 12.5,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.Parse("#EA580C"))
            });
            errBox.Children.Add(new TextBlock
            {
                Text = _searchError,
                FontSize = 11.5,
                Foreground = new SolidColorBrush(Color.Parse("#64748B")),
                TextWrapping = TextWrapping.Wrap
            });
            if (_selectedSource == ModelHubSource.HuggingFace)
            {
                var btn = new Button { Content = "切换到 HF-Mirror (国内镜像) 重试", Classes = { "Secondary" }, FontSize = 11.5 };
                btn.Click += (_, _) => { SrcHfMirror.IsChecked = true; _ = RunSearchAsync(); };
                errBox.Children.Add(btn);
            }
            else if (_selectedSource != ModelHubSource.ModelScope)
            {
                var btn = new Button { Content = "切换到 ModelScope 魔搭重试", Classes = { "Secondary" }, FontSize = 11.5 };
                btn.Click += (_, _) => { SrcModelScope.IsChecked = true; _ = RunSearchAsync(); };
                errBox.Children.Add(btn);
            }
            ResultsListHost.Children.Add(errBox);
            return;
        }

        if (_searchResults.Count == 0)
        {
            ResultsListHost.Children.Add(new TextBlock
            {
                Text = "输入模型名称搜索，或点击上方热门快捷按钮直接拉取官方权重",
                FontSize = 12,
                Foreground = new SolidColorBrush(Color.Parse("#64748B")),
                TextWrapping = TextWrapping.Wrap,
                TextAlignment = TextAlignment.Center,
                Margin = new Thickness(16, 48)
            });
            return;
        }

        foreach (var item in _searchResults)
        {
            var isSelected = _selectedRepoId == item.RepoId;
            var btn = new Button
            {
                HorizontalAlignment = HorizontalAlignment.Stretch,
                HorizontalContentAlignment = HorizontalAlignment.Left,
                Padding = new Thickness(10, 8),
                CornerRadius = new CornerRadius(6),
                Background = new SolidColorBrush(Color.Parse(isSelected ? "#DBEAFE" : "#FFFFFF")),
                BorderBrush = new SolidColorBrush(Color.Parse(isSelected ? "#93C5FD" : "#F1F5F9")),
                BorderThickness = new Thickness(1)
            };

            var content = new StackPanel { Spacing = 3 };
            content.Children.Add(new TextBlock
            {
                Text = item.RepoId,
                FontSize = 12.5,
                FontWeight = FontWeight.SemiBold,
                Foreground = new SolidColorBrush(Color.Parse(isSelected ? "#1D4ED8" : "#0F172A")),
                TextWrapping = TextWrapping.Wrap
            });

            var meta = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10 };
            if (item.Downloads > 0)
                meta.Children.Add(new TextBlock { Text = $"↓ {FormatCount(item.Downloads)}", FontSize = 11, Foreground = new SolidColorBrush(Color.Parse("#64748B")) });
            if (item.Likes > 0)
                meta.Children.Add(new TextBlock { Text = $"♥ {FormatCount(item.Likes)}", FontSize = 11, Foreground = new SolidColorBrush(Color.Parse("#64748B")) });
            meta.Children.Add(new TextBlock { Text = item.PipelineTag, FontSize = 11, Foreground = new SolidColorBrush(Color.Parse("#64748B")) });
            content.Children.Add(meta);

            btn.Content = content;
            btn.Click += (_, _) => _ = InspectRepoAsync(item.RepoId, null);
            ResultsListHost.Children.Add(btn);
        }
    }

    private void RenderInspectorPane()
    {
        InspectorHost.Children.Clear();

        if (_isInspecting)
        {
            var loading = new StackPanel { Spacing = 10, HorizontalAlignment = HorizontalAlignment.Center, Margin = new Thickness(0, 70, 0, 0) };
            loading.Children.Add(new TextBlock
            {
                Text = $"正在从 {_selectedSource.DisplayName()} 拉取官方权重文件清单与 config.json ...",
                FontSize = 13.5,
                Foreground = new SolidColorBrush(Color.Parse("#475569")),
                HorizontalAlignment = HorizontalAlignment.Center
            });
            if (!string.IsNullOrEmpty(_selectedRepoId))
            {
                loading.Children.Add(new TextBlock
                {
                    Text = _selectedRepoId,
                    FontSize = 12,
                    Foreground = new SolidColorBrush(Color.Parse("#2563EB")),
                    HorizontalAlignment = HorizontalAlignment.Center
                });
            }
            InspectorHost.Children.Add(loading);
            return;
        }

        if (!string.IsNullOrEmpty(_inspectError))
        {
            var card = new Border
            {
                Background = new SolidColorBrush(Color.Parse("#14DC2626")),
                BorderBrush = new SolidColorBrush(Color.Parse("#66DC2626")),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(14)
            };
            var sp = new StackPanel { Spacing = 8 };
            sp.Children.Add(new TextBlock { Text = "✕ 解析官方权重失败", FontSize = 14, FontWeight = FontWeight.Bold, Foreground = new SolidColorBrush(Color.Parse("#DC2626")) });
            sp.Children.Add(new TextBlock { Text = _inspectError, FontSize = 12.5, TextWrapping = TextWrapping.Wrap });
            if (_selectedSource == ModelHubSource.HuggingFace && !string.IsNullOrEmpty(_selectedRepoId))
            {
                var retry = new Button { Content = "改用 HF-Mirror (国内镜像) 拉取此仓库", Classes = { "Primary" }, FontSize = 12 };
                retry.Click += (_, _) => { SrcHfMirror.IsChecked = true; _ = InspectRepoAsync(_selectedRepoId!, null); };
                sp.Children.Add(retry);
            }
            card.Child = sp;
            InspectorHost.Children.Add(card);
            return;
        }

        if (_inspection == null)
        {
            var empty = new StackPanel { Spacing = 8, HorizontalAlignment = HorizontalAlignment.Center, Margin = new Thickness(20, 80, 20, 0) };
            empty.Children.Add(new TextBlock
            {
                Text = "选择左侧模型以核验官方真实权重",
                FontSize = 15,
                FontWeight = FontWeight.Bold,
                HorizontalAlignment = HorizontalAlignment.Center
            });
            empty.Children.Add(new TextBlock
            {
                Text = "系统将读取官方仓库的 safetensors 索引、权重分片精确字节数和 config.json，\n自动换算为二进制 GiB 并锁定权重显存，避免参数量粗算误差。",
                FontSize = 12,
                Foreground = new SolidColorBrush(Color.Parse("#64748B")),
                TextAlignment = TextAlignment.Center,
                TextWrapping = TextWrapping.Wrap
            });
            InspectorHost.Children.Add(empty);
            return;
        }

        var info = _inspection;

        // Title + badges
        var header = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
        header.Children.Add(new SelectableTextBlock
        {
            Text = info.RepoId,
            FontSize = 16,
            FontWeight = FontWeight.Bold,
            VerticalAlignment = VerticalAlignment.Center
        });
        var openLink = new Button { Content = "打开官方主页 ↗", Classes = { "LinkBtn" } };
        openLink.Click += (_, _) => UrlLauncher.Open(info.WebUrl);
        Grid.SetColumn(openLink, 1);
        header.Children.Add(openLink);
        InspectorHost.Children.Add(header);

        var badgeRow = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        badgeRow.Children.Add(MakeBadge(info.Source.ShortTag(), "#1F2563EB", "#2563EB"));
        badgeRow.Children.Add(MakeBadge($"识别精度：{info.DetectedQuant.ShortLabel}", "#1F7C3AED", "#7C3AED"));
        badgeRow.Children.Add(MakeBadge(
            info.ConfigParsed ? "已解析 config.json" : "无 config.json",
            info.ConfigParsed ? "#1F16A34A" : "#1FEA580C",
            info.ConfigParsed ? "#15803D" : "#C2410C"));
        InspectorHost.Children.Add(badgeRow);

        // Verified Weight Card
        var weightCard = new Border { Classes = { "Card" }, Padding = new Thickness(14) };
        var wStack = new StackPanel { Spacing = 10 };
        wStack.Children.Add(new TextBlock
        {
            Text = "✓ 官方真实权重体积核验",
            FontSize = 13.5,
            FontWeight = FontWeight.Bold,
            Foreground = new SolidColorBrush(Color.Parse("#16A34A"))
        });

        var wGrid = new Grid { ColumnDefinitions = new ColumnDefinitions("*,*,*"), ColumnSpacing = 10 };
        AddMetricBox(wGrid, 0, "显存基准体积 (GiB)", $"{info.WeightGiBBinary:F2} GiB", "二进制 ÷ 1024³（用于算卡）", "#2563EB");
        AddMetricBox(wGrid, 1, "文件标称体积 (GB)", $"{info.WeightGBDecimal:F2} GB", "十进制 ÷ 10⁹（仓库显示）", "#4F46E5");
        AddMetricBox(wGrid, 2, "权重分片数", $"{info.WeightFileCount} 个", $"{info.TotalWeightBytes:N0} Bytes", "#0D9488");
        wStack.Children.Add(wGrid);

        wStack.Children.Add(new TextBlock
        {
            Text = $"数据来源：{info.WeightSourceDescription}",
            FontSize = 12,
            Foreground = new SolidColorBrush(Color.Parse("#64748B")),
            TextWrapping = TextWrapping.Wrap
        });
        weightCard.Child = wStack;
        InspectorHost.Children.Add(weightCard);

        // GGUF picker if multiple GGUF files
        if (info.AvailableGgufFiles.Count > 1 && info.SelectedGgufFile != null)
        {
            var ggufCard = new Border { Classes = { "Card" }, Padding = new Thickness(12) };
            var gStack = new StackPanel { Spacing = 6 };
            gStack.Children.Add(new TextBlock { Text = "选择具体的 GGUF 量化权重文件", FontSize = 13, FontWeight = FontWeight.SemiBold });
            var combo = new ComboBox
            {
                HorizontalAlignment = HorizontalAlignment.Stretch,
                ItemsSource = info.AvailableGgufFiles,
                SelectedItem = info.SelectedGgufFile
            };
            combo.SelectionChanged += (_, _) =>
            {
                if (combo.SelectedItem is RemoteRepoFile rf && rf.FilePath != info.SelectedGgufFile.FilePath)
                {
                    _ = InspectRepoAsync(info.RepoId, rf.FilePath);
                }
            };
            gStack.Children.Add(combo);
            ggufCard.Child = gStack;
            InspectorHost.Children.Add(ggufCard);
        }

        // Architecture Card
        var archCard = new Border { Classes = { "Card" }, Padding = new Thickness(14) };
        var aStack = new StackPanel { Spacing = 6 };
        aStack.Children.Add(new TextBlock { Text = "模型架构与 KV 参数", FontSize = 13.5, FontWeight = FontWeight.Bold });
        aStack.Children.Add(new TextBlock
        {
            Text = info.Spec.ArchitectureSummary,
            FontSize = 13,
            FontWeight = FontWeight.SemiBold,
            Foreground = new SolidColorBrush(Color.Parse("#2563EB"))
        });
        aStack.Children.Add(new TextBlock
        {
            Text = info.ParsedConfigSummary,
            FontSize = 12,
            Foreground = new SolidColorBrush(Color.Parse("#64748B")),
            TextWrapping = TextWrapping.Wrap
        });
        aStack.Children.Add(new TextBlock
        {
            Text = $"单 Token FP16 逻辑 KV 占用：{info.Spec.BaseKVBytesPerTokenFP16:F0} Bytes/tok",
            FontSize = 12,
            Foreground = new SolidColorBrush(Color.Parse("#475569"))
        });
        archCard.Child = aStack;
        InspectorHost.Children.Add(archCard);
    }

    private static Border MakeBadge(string text, string bgHex, string fgHex) => new()
    {
        Background = new SolidColorBrush(Color.Parse(bgHex)),
        CornerRadius = new CornerRadius(5),
        Padding = new Thickness(7, 3),
        Child = new TextBlock { Text = text, FontSize = 11, FontWeight = FontWeight.SemiBold, Foreground = new SolidColorBrush(Color.Parse(fgHex)) }
    };

    private static void AddMetricBox(Grid grid, int col, string title, string value, string sub, string accentHex)
    {
        var box = new Border
        {
            Classes = { "SubBox" },
            Child = new StackPanel
            {
                Spacing = 3,
                Children =
                {
                    new TextBlock { Text = title, FontSize = 11, Foreground = new SolidColorBrush(Color.Parse("#64748B")) },
                    new TextBlock { Text = value, FontSize = 16, FontWeight = FontWeight.Bold, Foreground = new SolidColorBrush(Color.Parse(accentHex)) },
                    new TextBlock { Text = sub, FontSize = 10.5, Foreground = new SolidColorBrush(Color.Parse("#64748B")), TextTrimming = TextTrimming.CharacterEllipsis }
                }
            }
        };
        Grid.SetColumn(box, col);
        grid.Children.Add(box);
    }

    private static string FormatCount(long n)
    {
        if (n >= 1_000_000) return $"{n / 1_000_000.0:F1}M";
        if (n >= 1_000) return $"{n / 1_000.0:F1}K";
        return n.ToString();
    }
}
