using System.Globalization;
using System.Text;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Platform.Storage;
using LLMComputeCalculator.Models;
using LLMComputeCalculator.Services;

namespace LLMComputeCalculator.Views;

public partial class CalculatorView : UserControl
{
    private sealed record CardsPerNodeOption(int Count, string Label)
    {
        public override string ToString() => Label;
    }

    private static readonly (string Label, int Tokens)[] ContextPresets =
    [
        ("4K", 4096), ("8K", 8192), ("16K", 16384),
        ("32K", 32768), ("64K", 65536), ("128K", 131072),
        ("256K", 262144), ("512K", 524288), ("1M", 1048576)
    ];

    private static readonly CardsPerNodeOption[] CardsPerNodeOptions =
    [
        new(4, "4 卡机"),
        new(8, "8 卡机"),
        new(16, "16 卡机"),
        new(40, "40 卡超节点"),
        new(64, "64 卡超节点"),
        new(72, "72 卡超节点"),
        new(640, "640 卡整柜")
    ];

    private readonly CatalogBundle _catalog;
    private readonly List<LLMModelSpec> _importedModels;
    private readonly Dictionary<string, Button> _scenarioButtons = new();
    private readonly Dictionary<int, Button> _contextButtons = new();

    private bool _suppressEvents;

    // Shared calculator state (matching macOS defaults)
    private string _selectedModelId = "deepseek-v4-flash";
    private string _selectedGpuId = "nv-h20-96";
    private QuantizationOption _selectedQuant = QuantizationOption.Fp4Fp8Mixed;
    private KVCachePrecisionOption _selectedKvPrecision = KVCachePrecisionOption.Fp8;
    private int _concurrency = 8;
    private int _contextLength = 65536;
    private int _inputTokens = 4096;
    private int _outputTokens = 1024;
    private bool _reserveFullContextKv = false;
    private int _cardsPerNode = 8;
    private DeploymentMode _deploymentMode = DeploymentMode.SingleNode;
    private InterconnectOption _interconnect = InterconnectOption.Roce400;
    private int _targetReplicas = 2;
    private double _gpuMemUtil = 0.88;

    private string? _selectedFamilyFilter;
    private string? _selectedVendorFilter;
    private WorkloadScenarioOption _selectedScenario = WorkloadScenarioOption.RagDify;
    private bool _inputUnitIsK = true;
    private bool _outputUnitIsK = true;

    private double _cardUnitPriceWanRMB = 9.5;
    private double _serverBasePriceWanRMB = 12.0;
    private double _depreciationYears = 3.0;
    private double _electricityPricePerKWh = 0.85;
    private double _pue = 1.35;
    private double _avgLoadRatio = 0.65;
    private double _dailyHours = 24.0;
    private bool _enableSpeculativeDecoding = false;
    private double _speculativeSpeedup = 2.2;

    private ComputeInput? _lastInput;
    private CalculationResult? _lastResult;

    public CalculatorView()
    {
        InitializeComponent();
        _catalog = CatalogLoader.Load();
        _importedModels = ImportedModelStore.Load();

        InitializeControls();
        WireEvents();
        RefreshAll();
    }

    private List<LLMModelSpec> AllModels => _importedModels.Concat(_catalog.Models).ToList();

    private LLMModelSpec CurrentModel =>
        AllModels.FirstOrDefault(m => m.Id == _selectedModelId) ?? _catalog.Models[0];

    private GPUCardSpec CurrentGpu =>
        _catalog.Gpus.FirstOrDefault(g => g.Id == _selectedGpuId) ?? _catalog.Gpus[0];

    private List<LLMModelSpec> FilteredModels =>
        string.IsNullOrEmpty(_selectedFamilyFilter)
            ? AllModels
            : AllModels.Where(m => m.Family == _selectedFamilyFilter).ToList();

    private List<GPUCardSpec> FilteredGpus =>
        string.IsNullOrEmpty(_selectedVendorFilter)
            ? _catalog.Gpus
            : _catalog.Gpus.Where(g => g.Vendor == _selectedVendorFilter).ToList();

    public void ApplyBenchmarkPreset(PublicBenchmarkCard preset)
    {
        _suppressEvents = true;
        _selectedFamilyFilter = null;
        _selectedVendorFilter = null;
        FamilyFilterCombo.SelectedIndex = 0;
        VendorFilterCombo.SelectedIndex = 0;

        _selectedModelId = preset.LinkedModelID;
        _selectedGpuId = preset.LinkedGPUID;
        _selectedQuant = QuantizationOption.FromRaw(preset.LinkedQuant);
        _cardsPerNode = preset.LinkedCardsPerNode;
        _concurrency = preset.LinkedConcurrency;
        _contextLength = preset.LinkedContext;
        _deploymentMode = DeploymentMode.SingleNode;
        _cardUnitPriceWanRMB = CurrentGpu.DefaultReferencePriceWanRMB;
        _selectedScenario = WorkloadScenarioOption.Custom;

        SyncControlsFromState();
        _suppressEvents = false;
        RecalculateAndRender();
    }

    private void InitializeControls()
    {
        _suppressEvents = true;

        var families = new List<string> { "全部系列" };
        families.AddRange(EnumLabels.ModelFamilies);
        FamilyFilterCombo.ItemsSource = families;
        FamilyFilterCombo.SelectedIndex = 0;

        QuantCombo.ItemsSource = QuantizationOption.All;
        KvPrecisionCombo.ItemsSource = KVCachePrecisionOption.All;

        VendorCountLabel.Text = $"厂商筛选 (共 {_catalog.Gpus.Count} 款)";
        var vendors = new List<string> { $"全部厂商 ({_catalog.Gpus.Count})" };
        vendors.AddRange(EnumLabels.GPUVendors);
        VendorFilterCombo.ItemsSource = vendors;
        VendorFilterCombo.SelectedIndex = 0;

        CardsPerNodeCombo.ItemsSource = CardsPerNodeOptions;
        InterconnectCombo.ItemsSource = InterconnectOption.All;

        // Build Scenario preset buttons
        foreach (var sc in WorkloadScenarioOption.Presets)
        {
            var btn = new Button
            {
                Content = sc.Name,
                HorizontalAlignment = HorizontalAlignment.Stretch,
                HorizontalContentAlignment = HorizontalAlignment.Left,
                FontSize = 11.5,
                Padding = new Thickness(8, 6),
                Margin = new Thickness(2),
                CornerRadius = new CornerRadius(6),
                BorderThickness = new Thickness(1)
            };
            var captured = sc;
            btn.Click += (_, _) => ApplyScenario(captured);
            _scenarioButtons[sc.Id] = btn;
            ScenarioGrid.Children.Add(btn);
        }

        // Build Context preset buttons
        foreach (var (label, tokens) in ContextPresets)
        {
            var btn = new Button
            {
                Content = label,
                HorizontalAlignment = HorizontalAlignment.Stretch,
                HorizontalContentAlignment = HorizontalAlignment.Center,
                FontSize = 11.5,
                Padding = new Thickness(4, 5),
                Margin = new Thickness(2),
                CornerRadius = new CornerRadius(5),
                BorderThickness = new Thickness(1)
            };
            var capturedTokens = tokens;
            btn.Click += (_, _) =>
            {
                _contextLength = capturedTokens;
                _selectedScenario = WorkloadScenarioOption.Custom;
                UpdateWorkloadButtonHighlights();
                RecalculateAndRender();
            };
            _contextButtons[tokens] = btn;
            ContextGrid.Children.Add(btn);
        }

        SyncControlsFromState();
        _suppressEvents = false;
    }

    private void WireEvents()
    {
        OpenModelHubBtn.Click += async (_, _) => await OpenModelHubAsync();
        CloseNoticeBtn.Click += (_, _) => NoticeBanner.IsVisible = false;
        ExportMdBtn.Click += async (_, _) => await ExportReportAsync(isCsv: false);
        ExportCsvBtn.Click += async (_, _) => await ExportReportAsync(isCsv: true);

        OpenRemoteRepoBtn.Click += (_, _) => UrlLauncher.Open(CurrentModel.SourceURL);
        RemoveRemoteModelBtn.Click += (_, _) =>
        {
            var removingId = CurrentModel.Id;
            _importedModels.RemoveAll(m => m.Id == removingId);
            ImportedModelStore.Save(_importedModels);
            _selectedModelId = AllModels.FirstOrDefault()?.Id ?? _catalog.Models[0].Id;
            RefreshAll();
        };

        FamilyFilterCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            _selectedFamilyFilter = FamilyFilterCombo.SelectedIndex > 0 ? FamilyFilterCombo.SelectedItem as string : null;
            PopulateModelCombo();
            if (!FilteredModels.Any(m => m.Id == _selectedModelId) && FilteredModels.Count > 0)
            {
                SelectModelWithAutoQuant(FilteredModels[0].Id);
            }
            RecalculateAndRender();
        };

        ModelCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (ModelCombo.SelectedItem is LLMModelSpec m && m.Id != _selectedModelId)
            {
                SelectModelWithAutoQuant(m.Id);
                RecalculateAndRender();
            }
        };

        QuantCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (QuantCombo.SelectedItem is QuantizationOption q)
            {
                _selectedQuant = q;
                RecalculateAndRender();
            }
        };

        KvPrecisionCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (KvPrecisionCombo.SelectedItem is KVCachePrecisionOption kv)
            {
                _selectedKvPrecision = kv;
                RecalculateAndRender();
            }
        };

        MemUtilSlider.PropertyChanged += (_, e) =>
        {
            if (_suppressEvents || e.Property != Slider.ValueProperty) return;
            _gpuMemUtil = Math.Round(MemUtilSlider.Value, 2);
            MemUtilLabel.Text = $"{(int)Math.Round(_gpuMemUtil * 100)}%";
            RecalculateAndRender();
        };

        SpeculativeCheck.IsCheckedChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            _enableSpeculativeDecoding = SpeculativeCheck.IsChecked == true;
            SpecSpeedupPanel.IsVisible = _enableSpeculativeDecoding;
            RecalculateAndRender();
        };

        SpecSpeedupSlider.PropertyChanged += (_, e) =>
        {
            if (_suppressEvents || e.Property != Slider.ValueProperty) return;
            _speculativeSpeedup = Math.Round(SpecSpeedupSlider.Value, 1);
            SpecSpeedupLabel.Text = $"{_speculativeSpeedup:F1}× (随并发自动衰减)";
            RecalculateAndRender();
        };

        ConcurrencyBox.TextChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (int.TryParse(ConcurrencyBox.Text, out var val))
            {
                _concurrency = Math.Clamp(val, 1, 4096);
                _suppressEvents = true;
                ConcurrencySlider.Value = Math.Min(_concurrency, 256);
                _suppressEvents = false;
                RecalculateAndRender();
            }
        };

        ConcurrencySlider.PropertyChanged += (_, e) =>
        {
            if (_suppressEvents || e.Property != Slider.ValueProperty) return;
            _concurrency = Math.Clamp((int)Math.Round(ConcurrencySlider.Value), 1, 4096);
            _suppressEvents = true;
            ConcurrencyBox.Text = _concurrency.ToString();
            _suppressEvents = false;
            RecalculateAndRender();
        };

        ConcMinusBtn.Click += (_, _) => AdjustConcurrency(-1);
        ConcPlusBtn.Click += (_, _) => AdjustConcurrency(1);

        InputUnitKBtn.Click += (_, _) => SwitchInputUnit(isK: true);
        InputUnitTokBtn.Click += (_, _) => SwitchInputUnit(isK: false);
        OutputUnitKBtn.Click += (_, _) => SwitchOutputUnit(isK: true);
        OutputUnitTokBtn.Click += (_, _) => SwitchOutputUnit(isK: false);

        InputTokensBox.TextChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (double.TryParse(InputTokensBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var val))
            {
                var clamped = Math.Max(0.0625, val);
                var raw = _inputUnitIsK ? (int)Math.Round(clamped * 1024.0) : (int)Math.Round(clamped);
                var next = Math.Clamp(raw, 16, 1_048_576);
                if (next == _inputTokens) return;
                _inputTokens = next;
                _selectedScenario = WorkloadScenarioOption.Custom;
                InputExactText.Text = $"= {_inputTokens} tokens";
                UpdateWorkloadButtonHighlights();
                RecalculateAndRender();
            }
        };

        OutputTokensBox.TextChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (double.TryParse(OutputTokensBox.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var val))
            {
                var clamped = Math.Max(0.0625, val);
                var raw = _outputUnitIsK ? (int)Math.Round(clamped * 1024.0) : (int)Math.Round(clamped);
                var next = Math.Clamp(raw, 16, 262_144);
                if (next == _outputTokens) return;
                _outputTokens = next;
                _selectedScenario = WorkloadScenarioOption.Custom;
                OutputExactText.Text = $"= {_outputTokens} tokens";
                UpdateWorkloadButtonHighlights();
                RecalculateAndRender();
            }
        };

        ReserveFullCtxCheck.IsCheckedChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            var next = ReserveFullCtxCheck.IsChecked == true;
            if (next == _reserveFullContextKv) return;
            _reserveFullContextKv = next;
            _selectedScenario = WorkloadScenarioOption.Custom;
            UpdateWorkloadButtonHighlights();
            RecalculateAndRender();
        };

        VendorFilterCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            _selectedVendorFilter = VendorFilterCombo.SelectedIndex > 0 ? VendorFilterCombo.SelectedItem as string : null;
            PopulateGpuCombo();
            if (!FilteredGpus.Any(g => g.Id == _selectedGpuId) && FilteredGpus.Count > 0)
            {
                SelectGpuWithAutoSync(FilteredGpus[0].Id);
            }
            RecalculateAndRender();
        };

        GpuCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (GpuCombo.SelectedItem is GPUCardSpec gpu && gpu.Id != _selectedGpuId)
            {
                SelectGpuWithAutoSync(gpu.Id);
                RecalculateAndRender();
            }
        };

        ModeSingleNode.IsCheckedChanged += (_, _) => { if (!_suppressEvents && ModeSingleNode.IsChecked == true) SetDeploymentMode(DeploymentMode.SingleNode); };
        ModeMultiDist.IsCheckedChanged += (_, _) => { if (!_suppressEvents && ModeMultiDist.IsChecked == true) SetDeploymentMode(DeploymentMode.MultiNodeDistributed); };
        ModeMultiReplica.IsCheckedChanged += (_, _) => { if (!_suppressEvents && ModeMultiReplica.IsChecked == true) SetDeploymentMode(DeploymentMode.MultiNodeReplica); };

        CardsPerNodeCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (CardsPerNodeCombo.SelectedItem is CardsPerNodeOption opt)
            {
                _cardsPerNode = opt.Count;
                RecalculateAndRender();
            }
        };

        InterconnectCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressEvents) return;
            if (InterconnectCombo.SelectedItem is InterconnectOption opt)
            {
                _interconnect = opt;
                InterconnectSummaryText.Text = opt.ProtocolSummary;
                RecalculateAndRender();
            }
        };

        RepMinusBtn.Click += (_, _) => AdjustReplicas(-1);
        RepPlusBtn.Click += (_, _) => AdjustReplicas(1);

        CardPriceBox.TextChanged += (_, _) => ParseDoubleBox(CardPriceBox, v => _cardUnitPriceWanRMB = Math.Max(0, v));
        ServerBasePriceBox.TextChanged += (_, _) => ParseDoubleBox(ServerBasePriceBox, v => _serverBasePriceWanRMB = Math.Max(0, v));
        ElecPriceBox.TextChanged += (_, _) => ParseDoubleBox(ElecPriceBox, v => _electricityPricePerKWh = Math.Max(0, v));
        PueBox.TextChanged += (_, _) => ParseDoubleBox(PueBox, v => _pue = Math.Max(1.0, v));
        DepYearsBox.TextChanged += (_, _) => ParseDoubleBox(DepYearsBox, v => _depreciationYears = Math.Max(1.0, v));

        LoadRatioSlider.PropertyChanged += (_, e) =>
        {
            if (_suppressEvents || e.Property != Slider.ValueProperty) return;
            _avgLoadRatio = Math.Round(LoadRatioSlider.Value, 2);
            LoadRatioLabel.Text = $"{(int)Math.Round(_avgLoadRatio * 100)}% · 每日 {(int)_dailyHours}h";
            RecalculateAndRender();
        };
    }

    private void ParseDoubleBox(TextBox box, Action<double> apply)
    {
        if (_suppressEvents) return;
        if (double.TryParse(box.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var val))
        {
            apply(val);
            RecalculateAndRender();
        }
    }

    private void SelectModelWithAutoQuant(string newModelId)
    {
        _selectedModelId = newModelId;
        var model = CurrentModel;
        var gpu = CurrentGpu;

        if (!string.IsNullOrEmpty(model.PreferredQuant))
        {
            _selectedQuant = QuantizationOption.FromRaw(model.PreferredQuant);
        }
        else if (BestVerifiedQuant(model, gpu) is QuantizationOption matched)
        {
            _selectedQuant = matched;
        }
        else if (_selectedQuant.Id == "fp4fp8Mixed")
        {
            _selectedQuant = gpu.SupportsNativeFP8 ? QuantizationOption.Fp8 : QuantizationOption.Int8;
        }

        _suppressEvents = true;
        QuantCombo.SelectedItem = _selectedQuant;
        _suppressEvents = false;
    }

    private void SelectGpuWithAutoSync(string newGpuId)
    {
        _selectedGpuId = newGpuId;
        var gpu = CurrentGpu;
        _cardUnitPriceWanRMB = gpu.DefaultReferencePriceWanRMB;
        _cardsPerNode = gpu.DefaultCardsPerNode;

        if ((_selectedQuant.RequiresFP4Hardware && !gpu.SupportsNativeFP4) ||
            (_selectedQuant.RequiresFP8Hardware && !gpu.SupportsNativeFP8))
        {
            if (gpu.Vendor == "华为昇腾 (Ascend)" && !gpu.SupportsNativeFP8 &&
                CurrentModel.VerifiedCheckpointGiB.ContainsKey(QuantizationOption.Int8.DisplayName))
            {
                _selectedQuant = QuantizationOption.Int8;
            }
        }

        _suppressEvents = true;
        CardPriceBox.Text = _cardUnitPriceWanRMB.ToString("F1", CultureInfo.InvariantCulture);
        SelectCardsPerNode(_cardsPerNode);
        QuantCombo.SelectedItem = _selectedQuant;
        _suppressEvents = false;
    }

    private static QuantizationOption? BestVerifiedQuant(LLMModelSpec model, GPUCardSpec gpu)
    {
        if (model.VerifiedCheckpointGiB.Count == 0) return null;
        QuantizationOption[] priority = gpu.SupportsNativeFP4
            ? [QuantizationOption.Fp4Fp8Mixed, QuantizationOption.Nvfp4, QuantizationOption.Fp8, QuantizationOption.Int8, QuantizationOption.Bf16]
            : (gpu.SupportsNativeFP8
                ? [QuantizationOption.Fp8, QuantizationOption.Fp4Fp8Mixed, QuantizationOption.Int8, QuantizationOption.Bf16]
                : [QuantizationOption.Int8, QuantizationOption.Bf16, QuantizationOption.Fp8, QuantizationOption.Fp4Fp8Mixed]);

        foreach (var q in priority)
        {
            if (model.VerifiedCheckpointGiB.ContainsKey(q.DisplayName)) return q;
        }
        return QuantizationOption.FromRaw(model.VerifiedCheckpointGiB.Keys.First());
    }

    private void ApplyScenario(WorkloadScenarioOption sc)
    {
        _selectedScenario = sc;
        if (sc.Context.HasValue && sc.Input.HasValue && sc.Output.HasValue)
        {
            _contextLength = sc.Context.Value;
            _inputTokens = sc.Input.Value;
            _outputTokens = sc.Output.Value;
            _inputUnitIsK = true;
            _outputUnitIsK = true;
            _suppressEvents = true;
            UpdateTokenBoxes();
            _suppressEvents = false;
        }
        UpdateWorkloadButtonHighlights();
        RecalculateAndRender();
    }

    private void AdjustConcurrency(int delta)
    {
        _concurrency = Math.Clamp(_concurrency + delta, 1, 4096);
        _suppressEvents = true;
        ConcurrencyBox.Text = _concurrency.ToString();
        ConcurrencySlider.Value = Math.Min(_concurrency, 256);
        _suppressEvents = false;
        RecalculateAndRender();
    }

    private void AdjustReplicas(int delta)
    {
        _targetReplicas = Math.Clamp(_targetReplicas + delta, 1, 32);
        ReplicasLabel.Text = $"{_targetReplicas} 个副本";
        RecalculateAndRender();
    }

    private void SetDeploymentMode(DeploymentMode mode)
    {
        _deploymentMode = mode;
        InterconnectPanel.IsVisible = mode == DeploymentMode.MultiNodeDistributed;
        ReplicasPanel.IsVisible = mode == DeploymentMode.MultiNodeReplica;
        RecalculateAndRender();
    }

    private void SwitchInputUnit(bool isK)
    {
        _inputUnitIsK = isK;
        _suppressEvents = true;
        UpdateTokenBoxes();
        _suppressEvents = false;
    }

    private void SwitchOutputUnit(bool isK)
    {
        _outputUnitIsK = isK;
        _suppressEvents = true;
        UpdateTokenBoxes();
        _suppressEvents = false;
    }

    private void RefreshAll()
    {
        _suppressEvents = true;
        SyncControlsFromState();
        _suppressEvents = false;
        RecalculateAndRender();
    }

    private void SyncControlsFromState()
    {
        PopulateModelCombo();
        PopulateGpuCombo();

        QuantCombo.SelectedItem = _selectedQuant;
        KvPrecisionCombo.SelectedItem = _selectedKvPrecision;
        MemUtilSlider.Value = _gpuMemUtil;
        MemUtilLabel.Text = $"{(int)Math.Round(_gpuMemUtil * 100)}%";

        SpeculativeCheck.IsChecked = _enableSpeculativeDecoding;
        SpecSpeedupSlider.Value = _speculativeSpeedup;
        SpecSpeedupLabel.Text = $"{_speculativeSpeedup:F1}× (随并发自动衰减)";
        SpecSpeedupPanel.IsVisible = _enableSpeculativeDecoding;

        ConcurrencyBox.Text = _concurrency.ToString();
        ConcurrencySlider.Value = Math.Min(_concurrency, 256);
        ReserveFullCtxCheck.IsChecked = _reserveFullContextKv;
        UpdateTokenBoxes();

        ModeSingleNode.IsChecked = _deploymentMode == DeploymentMode.SingleNode;
        ModeMultiDist.IsChecked = _deploymentMode == DeploymentMode.MultiNodeDistributed;
        ModeMultiReplica.IsChecked = _deploymentMode == DeploymentMode.MultiNodeReplica;
        InterconnectPanel.IsVisible = _deploymentMode == DeploymentMode.MultiNodeDistributed;
        ReplicasPanel.IsVisible = _deploymentMode == DeploymentMode.MultiNodeReplica;

        SelectCardsPerNode(_cardsPerNode);
        InterconnectCombo.SelectedItem = _interconnect;
        InterconnectSummaryText.Text = _interconnect.ProtocolSummary;
        ReplicasLabel.Text = $"{_targetReplicas} 个副本";

        CardPriceBox.Text = _cardUnitPriceWanRMB.ToString("F1", CultureInfo.InvariantCulture);
        ServerBasePriceBox.Text = _serverBasePriceWanRMB.ToString("F1", CultureInfo.InvariantCulture);
        ElecPriceBox.Text = _electricityPricePerKWh.ToString("F2", CultureInfo.InvariantCulture);
        PueBox.Text = _pue.ToString("F2", CultureInfo.InvariantCulture);
        DepYearsBox.Text = _depreciationYears.ToString("F0", CultureInfo.InvariantCulture);
        LoadRatioSlider.Value = _avgLoadRatio;
        LoadRatioLabel.Text = $"{(int)Math.Round(_avgLoadRatio * 100)}% · 每日 {(int)_dailyHours}h";

        UpdateWorkloadButtonHighlights();
    }

    private void PopulateModelCombo()
    {
        var list = FilteredModels;
        ModelCombo.ItemsSource = list;
        ModelCombo.SelectedItem = list.FirstOrDefault(m => m.Id == _selectedModelId) ?? list.FirstOrDefault();
    }

    private void PopulateGpuCombo()
    {
        var list = FilteredGpus;
        GpuCombo.ItemsSource = list;
        GpuCombo.SelectedItem = list.FirstOrDefault(g => g.Id == _selectedGpuId) ?? list.FirstOrDefault();
    }

    private void SelectCardsPerNode(int count)
    {
        var found = CardsPerNodeOptions.FirstOrDefault(o => o.Count == count) ?? CardsPerNodeOptions[1];
        CardsPerNodeCombo.SelectedItem = found;
    }

    private void UpdateTokenBoxes()
    {
        InputTokensBox.Text = _inputUnitIsK
            ? (_inputTokens / 1024.0).ToString("F1", CultureInfo.InvariantCulture)
            : _inputTokens.ToString();
        InputUnitSuffix.Text = _inputUnitIsK ? "K" : "tok";
        InputExactText.Text = $"= {_inputTokens} tokens";

        OutputTokensBox.Text = _outputUnitIsK
            ? (_outputTokens / 1024.0).ToString("F1", CultureInfo.InvariantCulture)
            : _outputTokens.ToString();
        OutputUnitSuffix.Text = _outputUnitIsK ? "K" : "tok";
        OutputExactText.Text = $"= {_outputTokens} tokens";

        StyleSegmentButton(InputUnitKBtn, _inputUnitIsK);
        StyleSegmentButton(InputUnitTokBtn, !_inputUnitIsK);
        StyleSegmentButton(OutputUnitKBtn, _outputUnitIsK);
        StyleSegmentButton(OutputUnitTokBtn, !_outputUnitIsK);
    }

    private static void StyleSegmentButton(Button btn, bool active)
    {
        btn.Background = new SolidColorBrush(Color.Parse(active ? "#2563EB" : "#E2E8F0"));
        btn.Foreground = new SolidColorBrush(Color.Parse(active ? "#FFFFFF" : "#334155"));
    }

    private void UpdateWorkloadButtonHighlights()
    {
        foreach (var (id, btn) in _scenarioButtons)
        {
            var selected = _selectedScenario.Id == id;
            btn.Background = new SolidColorBrush(Color.Parse(selected ? "#DBEAFE" : "#F8FAFC"));
            btn.Foreground = new SolidColorBrush(Color.Parse(selected ? "#1D4ED8" : "#0F172A"));
            btn.BorderBrush = new SolidColorBrush(Color.Parse(selected ? "#2563EB" : "#CBD5E1"));
            btn.FontWeight = selected ? FontWeight.SemiBold : FontWeight.Normal;
        }

        ScenarioDescText.Text = _selectedScenario.Context.HasValue
            ? $"当前预设：{_selectedScenario.Description}"
            : "当前模式：自定义上下文与输入输出长度";
        ScenarioDescText.Foreground = new SolidColorBrush(Color.Parse(_selectedScenario.Context.HasValue ? "#2563EB" : "#64748B"));

        ContextReadoutText.Text = $"{FormatTokens(_contextLength)} ({_contextLength} tok)";
        foreach (var (toks, btn) in _contextButtons)
        {
            var active = _contextLength == toks;
            btn.Background = new SolidColorBrush(Color.Parse(active ? "#2563EB" : "#F8FAFC"));
            btn.Foreground = new SolidColorBrush(Color.Parse(active ? "#FFFFFF" : "#0F172A"));
            btn.BorderBrush = new SolidColorBrush(Color.Parse(active ? "#2563EB" : "#CBD5E1"));
            btn.FontWeight = active ? FontWeight.SemiBold : FontWeight.Normal;
        }
    }

    private void RecalculateAndRender()
    {
        var model = CurrentModel;
        var gpu = CurrentGpu;

        // Update left info pills
        ModelArchText.Text = model.ArchitectureSummary;
        ModelMaxCtxText.Text = $"上限 {FormatTokens(model.MaxContextTokens)}";
        ModelAttnText.Text = $"注意力机制：{model.AttentionType}";
        ModelNoteText.Text = model.NativeQuantNote;
        RemoteModelActions.IsVisible = model.Family == EnumLabels.RemoteFamily;
        SpeculativePanel.IsVisible = model.SupportsSpeculativeDecoding;

        GpuVramPill.Text = $"{(int)gpu.VramGB} GB";
        GpuBwPill.Text = $"{(int)gpu.MemoryBandwidthGBs} GB/s";
        GpuFp16Pill.Text = $"{(int)gpu.Fp16TFLOPS} T";
        GpuInterconnectNote.Text = $"机内互联：{gpu.IntraNodeInterconnect} · TDP {gpu.TdpWatts}W";

        var input = new ComputeInput
        {
            Model = model,
            Quantization = _selectedQuant,
            KvPrecision = _selectedKvPrecision,
            Gpu = gpu,
            Concurrency = _concurrency,
            ContextLength = _contextLength,
            InputTokens = _inputTokens,
            OutputTokens = _outputTokens,
            ReserveFullContextKV = _reserveFullContextKv,
            CardsPerNode = _cardsPerNode,
            DeploymentMode = _deploymentMode,
            Interconnect = _interconnect,
            TargetReplicas = _targetReplicas,
            GpuMemoryUtilization = _gpuMemUtil,
            EnableSpeculativeDecoding = _enableSpeculativeDecoding,
            SpeculativeSpeedup = _speculativeSpeedup,
            CardUnitPriceWanRMB = _cardUnitPriceWanRMB,
            ServerBasePriceWanRMB = _serverBasePriceWanRMB,
            DepreciationYears = _depreciationYears,
            ElectricityPricePerKWh = _electricityPricePerKWh,
            Pue = _pue,
            AvgLoadRatio = _avgLoadRatio,
            DailyHours = _dailyHours
        };

        var result = ComputeEngine.Calculate(input);
        _lastInput = input;
        _lastResult = result;

        RenderResult(input, result);
    }

    private void RenderResult(ComputeInput input, CalculationResult r)
    {
        var isOom = input.DeploymentMode == DeploymentMode.SingleNode && !r.FitsInSingleNode;
        var accentHex = isOom ? "#DC2626" : "#2563EB";
        var accentBrush = new SolidColorBrush(Color.Parse(accentHex));

        HeroModelTitle.Text = input.Model.Name;

        // Status badge
        HeroStatusText.Text = isOom ? "单机显存不足" : (r.IsTightBudget ? "显存临界可行" : "显存预算满足");
        HeroStatusBadge.Background = new SolidColorBrush(Color.Parse(isOom ? "#24DC2626" : (r.IsTightBudget ? "#28EA580C" : "#2416A34A")));
        HeroStatusText.Foreground = new SolidColorBrush(Color.Parse(isOom ? "#DC2626" : (r.IsTightBudget ? "#C2410C" : "#15803D")));

        // Hero banner
        HeroBannerBox.Background = new LinearGradientBrush
        {
            StartPoint = new RelativePoint(0, 0, RelativeUnit.Relative),
            EndPoint = new RelativePoint(1, 0, RelativeUnit.Relative),
            GradientStops =
            [
                new GradientStop(Color.Parse(isOom ? "#22DC2626" : "#222563EB"), 0),
                new GradientStop(Color.Parse(isOom ? "#0ADC2626" : "#0A2563EB"), 1)
            ]
        };
        HeroBannerBox.BorderBrush = new SolidColorBrush(Color.Parse(isOom ? "#70DC2626" : "#702563EB"));
        HeroIconBox.Background = new SolidColorBrush(Color.Parse(isOom ? "#28DC2626" : "#282563EB"));
        HeroIconGlyph.Foreground = accentBrush;

        HeroCardsPrefix.Text = $"{r.TotalCards} 张 ×";
        HeroCardsPrefix.Foreground = accentBrush;
        HeroGpuName.Text = input.Gpu.Name;

        HeroTagsPanel.Children.Clear();
        HeroTagsPanel.Children.Add(MakeHeroTag($"{(int)input.Gpu.VramGB} GiB {input.Gpu.MemoryType}", isOom ? "#20DC2626" : "#202563EB", accentHex));
        HeroTagsPanel.Children.Add(MakeHeroTag(input.Quantization.ShortLabel, "#207C3AED", "#7C3AED"));
        HeroTagsPanel.Children.Add(MakeHeroTag(
            r.HasNativeHardwareSupport ? "硬件原生路径" : "反量化兼容路径",
            r.HasNativeHardwareSupport ? "#2016A34A" : "#20EA580C",
            r.HasNativeHardwareSupport ? "#15803D" : "#C2410C"));
        HeroTagsPanel.Children.Add(MakeHeroTag("理论估算 · 待实机验证", "#1F64748B", "#475569"));

        HeroWorkloadLine.Text = $"窗口 {FormatTokens(input.ContextLength)} · 每路预留 {r.EffectiveSeqLen} tok{(input.ReserveFullContextKV ? "（满窗预留）" : "")} · 共 {input.Concurrency} 路并发";

        // Core metrics
        MetricTotalCards.Text = $"{r.TotalCards} 张";
        MetricTotalCards.Foreground = accentBrush;
        MetricMinCardsSub.Text = $"显存下限 {r.MinCardsByVRAM} 张/实例";

        MetricTotalNodes.Text = $"{r.TotalNodes} 台";
        MetricNodesSub.Text = $"每台 {r.CardsPerNode} 卡 · {r.ReplicaCount} 副本";

        MetricReqVram.Text = $"{r.TotalRequiredVRAMGB:F1} GiB";
        MetricReqVram.Foreground = new SolidColorBrush(Color.Parse(r.VramUtilizationPercent > 90 ? "#EA580C" : "#0D9488"));
        MetricReqVramSub.Text = $"占可用 {r.VramUtilizationPercent:F1}% (共 {r.TotalAvailableVRAMGB:F0} GiB)";

        MetricSingleUserTps.Text = $"{r.EstimatedDecodePerUserTokPerSec:F1} tok/s";
        MetricSingleUserSub.Text = $"预估 TPOT {r.EstimatedTPOTms:F1} ms · 首字 TTFT {ReportExporter.FormatMs(r.EstimatedTTFTms)}";

        MetricTotalTps.Text = $"{r.EstimatedSystemOutputTokPerSec:F0} tok/s";
        MetricTotalTpsSub.Text = $"{input.Concurrency} 路并发总输出 · {input.Gpu.Vendor}";

        TopologyBannerText.Text = $"推荐部署拓扑：{r.TopologyRecommendation}";

        // Warnings
        WarningsCard.IsVisible = r.Warnings.Count > 0;
        WarningsListHost.Children.Clear();
        foreach (var w in r.Warnings)
        {
            WarningsListHost.Children.Add(new TextBlock
            {
                Text = $"• {w}",
                FontSize = 12,
                Foreground = new SolidColorBrush(Color.Parse("#0F172A")),
                TextWrapping = TextWrapping.Wrap
            });
        }

        // VRAM Breakdown Bar
        VerifiedIndexBadge.IsVisible = r.WeightIsVerifiedIndex;
        VramSummaryRight.Text = $"{r.TotalRequiredVRAMGB:F1} / {r.TotalAvailableVRAMGB:F0} GiB";

        var totalCap = Math.Max(0.01, Math.Max(r.TotalAvailableVRAMGB, r.TotalRequiredVRAMGB));
        var wShare = Math.Max(0.005, r.WeightMemoryGB / totalCap);
        var kvShare = Math.Max(0.002, r.KvCacheMemoryGB / totalCap);
        var actShare = Math.Max(0.002, r.ActivationAndOverheadGB / totalCap);
        var freeShare = Math.Max(0.0001, 1.0 - wShare - kvShare - actShare);

        VramBarGrid.ColumnDefinitions = new ColumnDefinitions
        {
            new ColumnDefinition(new GridLength(wShare, GridUnitType.Star)),
            new ColumnDefinition(new GridLength(kvShare, GridUnitType.Star)),
            new ColumnDefinition(new GridLength(actShare, GridUnitType.Star)),
            new ColumnDefinition(new GridLength(freeShare, GridUnitType.Star))
        };
        Grid.SetColumn(VramBarWeight, 0);
        Grid.SetColumn(VramBarKv, 1);
        Grid.SetColumn(VramBarAct, 2);

        VramLegendPanel.Children.Clear();
        VramLegendPanel.Children.Add(MakeLegendItem("#2563EB", "模型权重", $"{r.WeightMemoryGB:F2} GiB"));
        VramLegendPanel.Children.Add(MakeLegendItem("#16A34A",
            r.KvReplicationFactor > 1 ? $"KV Cache (TP={r.EffectiveTP} · {r.KvReplicationFactor}x)" : "KV Cache",
            $"{r.KvCacheMemoryGB:F2} GiB"));
        VramLegendPanel.Children.Add(MakeLegendItem("#EA580C", "激活/Graph开销", $"{r.ActivationAndOverheadGB:F2} GiB"));
        var budgetColor = r.BudgetRemainingVRAMGB < 0 ? "#DC2626" : (r.IsTightBudget ? "#EA580C" : "#0D9488");
        VramLegendPanel.Children.Add(MakeLegendItem(budgetColor, $"预算内余量({(int)Math.Round(input.GpuMemoryUtilization * 100)}%)", $"{r.BudgetRemainingVRAMGB:F2} GiB"));
        VramLegendPanel.Children.Add(MakeLegendItem("#94A3B8", "物理余量", $"{Math.Max(0, r.PhysicalRemainingVRAMGB):F2} GiB"));

        // Performance card
        SpecStatusRightText.Text = input.EnableSpeculativeDecoding && input.Model.SupportsSpeculativeDecoding
            ? "已计入 DSpark/MTP 加速"
            : "未含投机解码加速 · 跨芯对比请看实测卡片";
        PerfTtftVal.Text = ReportExporter.FormatMs(r.EstimatedTTFTms);
        PerfTtftSub.Text = $"Prefill ~{r.EstimatedPrefillTokPerSec:F0} tok/s";
        PerfTpotVal.Text = $"{r.EstimatedTPOTms:F1} ms";
        PerfPerUserVal.Text = $"{r.EstimatedDecodePerUserTokPerSec:F1} tok/s";
        PerfTotalVal.Text = $"{r.EstimatedSystemOutputTokPerSec:F0} tok/s";
        PerfTotalSub.Text = $"{input.Concurrency} 并发系统总输出";
        ExecPathText.Text = $"执行路径：{r.ExecutionPathNote}";
        BottleneckText.Text = $"瓶颈诊断：{r.BottleneckDescription}";

        // TCO card
        TcoAssumptionRight.Text = $"PUE {input.Pue:F2} · 电价 ¥{input.ElectricityPricePerKWh:F2}/度 · {(int)input.DepreciationYears}年折旧";
        TcoPowerVal.Text = $"{r.FacilityPowerKW:F2} kW";
        TcoPowerSub.Text = $"GPU {r.GpuPeakPowerKW:F1} kW · IT {r.TotalITPowerKW:F1} kW";
        TcoElecVal.Text = $"¥{r.MonthlyElectricityRMB:F0} / 月";
        TcoElecSub.Text = $"约 ¥{r.AnnualElectricityRMB / 10000.0:F1} 万 / 年";
        TcoMonthlyVal.Text = $"{r.MonthlyTotalTCOWanRMB:F2} 万/月";
        TcoMonthlySub.Text = $"硬件 CapEx {r.HardwareCapexWanRMB:F1} 万 (折旧 {r.MonthlyDepreciationWanRMB:F2} 万)";
        TcoCostPerMVal.Text = $"¥{r.CostPerMillionOutputTokensRMB:F2} / 1M";
        TcoCostPerMSub.Text = $"按 {(int)Math.Round(input.AvgLoadRatio * 100)}% 负载率折算";

        // Formula steps
        FormulaStepsHost.Children.Clear();
        var monoFont = Application.Current?.Resources["MonoFont"] as FontFamily ?? FontFamily.Default;
        foreach (var step in r.FormulaSteps)
        {
            var box = new Border { Classes = { "SubBox" }, Padding = new Thickness(10, 8) };
            var sp = new StackPanel { Spacing = 3 };
            var top = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto"), ColumnSpacing = 8 };
            top.Children.Add(new TextBlock { Text = step.Title, FontSize = 12, FontWeight = FontWeight.Bold });
            var resTb = new TextBlock
            {
                Text = step.Result,
                FontSize = 12,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.Parse("#2563EB"))
            };
            Grid.SetColumn(resTb, 1);
            top.Children.Add(resTb);
            sp.Children.Add(top);

            sp.Children.Add(new TextBlock
            {
                Text = $"公式：{step.Formula}",
                FontSize = 11.5,
                Foreground = new SolidColorBrush(Color.Parse("#64748B")),
                TextWrapping = TextWrapping.Wrap
            });
            sp.Children.Add(new TextBlock
            {
                Text = $"代入：{step.Substituted}",
                FontSize = 11.5,
                FontFamily = monoFont,
                Foreground = new SolidColorBrush(Color.Parse("#1E293B")),
                TextWrapping = TextWrapping.Wrap
            });

            box.Child = sp;
            FormulaStepsHost.Children.Add(box);
        }
    }

    private async Task OpenModelHubAsync()
    {
        var owner = TopLevel.GetTopLevel(this) as Window;
        var dialog = new ModelHubPickerWindow();
        if (owner != null)
            await dialog.ShowDialog(owner);
        else
            dialog.Show();

        if (dialog.ImportedResult is { } imported)
        {
            _importedModels.RemoveAll(m => m.Id == imported.Spec.Id);
            _importedModels.Insert(0, imported.Spec);
            ImportedModelStore.Save(_importedModels);

            _suppressEvents = true;
            _selectedFamilyFilter = null;
            FamilyFilterCombo.SelectedIndex = 0;
            _selectedModelId = imported.Spec.Id;
            _selectedQuant = imported.DetectedQuant;
            SyncControlsFromState();
            _suppressEvents = false;
            RecalculateAndRender();

            ShowNotice($"已导入官方模型「{imported.Spec.Name}」，并自动锁定其官方真实权重 ({imported.DetectedQuant.ShortLabel}) 计算卡数");
        }
    }

    private async Task ExportReportAsync(bool isCsv)
    {
        if (_lastInput == null || _lastResult == null) return;
        var topLevel = TopLevel.GetTopLevel(this);
        if (topLevel?.StorageProvider == null) return;

        var ext = isCsv ? "csv" : "md";
        var prefix = isCsv ? "LLM选型数据" : "LLM选型报告";
        var suggested = $"{prefix}_{_lastInput.Model.Id}_{_lastInput.Gpu.Id}.{ext}";

        var file = await topLevel.StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions
        {
            Title = isCsv ? "导出 CSV 数据表" : "导出 Markdown 评估报告",
            SuggestedFileName = suggested,
            DefaultExtension = ext,
            FileTypeChoices =
            [
                isCsv
                    ? new FilePickerFileType("CSV 表格文件") { Patterns = ["*.csv"] }
                    : new FilePickerFileType("Markdown 报告") { Patterns = ["*.md"] }
            ]
        });

        if (file == null) return;

        var content = isCsv
            ? ReportExporter.GenerateCSV(_lastInput, _lastResult)
            : ReportExporter.GenerateMarkdown(_lastInput, _lastResult);

        await using var stream = await file.OpenWriteAsync();
        await using var writer = new StreamWriter(stream, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        await writer.WriteAsync(content);

        var pathStr = file.TryGetLocalPath() ?? file.Name;
        ShowNotice(isCsv ? $"已导出 CSV 数据表：{pathStr}" : $"已导出 Markdown 报告：{pathStr}");
    }

    private void ShowNotice(string message)
    {
        NoticeText.Text = $"✓ {message}";
        NoticeBanner.IsVisible = true;
    }

    private static Border MakeHeroTag(string text, string bgHex, string fgHex) => new()
    {
        Background = new SolidColorBrush(Color.Parse(bgHex)),
        CornerRadius = new CornerRadius(4),
        Padding = new Thickness(6, 2),
        Margin = new Thickness(0, 0, 6, 4),
        Child = new TextBlock { Text = text, FontSize = 10.5, FontWeight = FontWeight.SemiBold, Foreground = new SolidColorBrush(Color.Parse(fgHex)) }
    };

    private static Control MakeLegendItem(string dotHex, string label, string value)
    {
        var row = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            Margin = new Thickness(0, 0, 18, 4),
            VerticalAlignment = VerticalAlignment.Center
        };
        row.Children.Add(new Border
        {
            Width = 9,
            Height = 9,
            CornerRadius = new CornerRadius(5),
            Background = new SolidColorBrush(Color.Parse(dotHex)),
            VerticalAlignment = VerticalAlignment.Center
        });
        var textStack = new StackPanel { Spacing = 1 };
        textStack.Children.Add(new TextBlock { Text = label, FontSize = 11, Foreground = new SolidColorBrush(Color.Parse("#64748B")) });
        textStack.Children.Add(new TextBlock { Text = value, FontSize = 12, FontWeight = FontWeight.SemiBold });
        row.Children.Add(textStack);
        return row;
    }

    private static string FormatTokens(int count)
    {
        if (count >= 1_000_000) return "1M";
        return $"{count / 1024}K";
    }
}
