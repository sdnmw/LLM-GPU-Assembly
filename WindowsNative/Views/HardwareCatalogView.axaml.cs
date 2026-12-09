using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using LLMComputeCalculator.Models;
using LLMComputeCalculator.Services;

namespace LLMComputeCalculator.Views;

public partial class HardwareCatalogView : UserControl
{
    private readonly List<GPUCardSpec> _allGpus;

    public HardwareCatalogView()
    {
        InitializeComponent();
        _allGpus = CatalogLoader.Load().Gpus;

        var vendors = new List<string> { $"全部厂商 ({_allGpus.Count})" };
        vendors.AddRange(EnumLabels.GPUVendors);
        VendorCombo.ItemsSource = vendors;
        VendorCombo.SelectedIndex = 0;

        VendorCombo.SelectionChanged += (_, _) => RenderList();
        SearchBox.TextChanged += (_, _) => RenderList();

        RenderList();
    }

    private void RenderList()
    {
        CardsHost.Children.Clear();
        var selectedVendor = VendorCombo.SelectedIndex > 0 ? VendorCombo.SelectedItem as string : null;
        var q = (SearchBox.Text ?? "").Trim().ToLowerInvariant();

        var filtered = _allGpus.Where(gpu =>
        {
            var vendorMatch = selectedVendor == null || gpu.Vendor == selectedVendor;
            var textMatch = string.IsNullOrEmpty(q)
                || gpu.Name.ToLowerInvariant().Contains(q)
                || gpu.Vendor.ToLowerInvariant().Contains(q)
                || gpu.Notes.ToLowerInvariant().Contains(q);
            return vendorMatch && textMatch;
        }).ToList();

        if (filtered.Count == 0)
        {
            CardsHost.Children.Add(new Border
            {
                Classes = { "Card" },
                Child = new TextBlock
                {
                    Text = "未找到匹配的算力卡型号，请尝试其他关键字或厂商筛选。",
                    Foreground = new SolidColorBrush(Color.Parse("#64748B")),
                    HorizontalAlignment = HorizontalAlignment.Center,
                    Margin = new Thickness(0, 24)
                }
            });
            return;
        }

        foreach (var gpu in filtered)
        {
            CardsHost.Children.Add(BuildGpuCard(gpu));
        }
    }

    private static Control BuildGpuCard(GPUCardSpec gpu)
    {
        var card = new Border
        {
            Classes = { "Card" },
            Padding = new Thickness(14)
        };

        var root = new StackPanel { Spacing = 9 };

        // Header row
        var header = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto") };
        var titleWrap = new WrapPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        titleWrap.Children.Add(new TextBlock
        {
            Text = gpu.Name,
            FontSize = 14.5,
            FontWeight = FontWeight.Bold,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 8, 0)
        });
        titleWrap.Children.Add(MakePill(gpu.Vendor, "#1F2563EB", "#2563EB"));
        header.Children.Add(titleWrap);

        var badges = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        if (gpu.SupportsNativeFP4)
            badges.Children.Add(MakePill("原生 FP4", "#1F7C3AED", "#7C3AED"));
        if (gpu.SupportsNativeFP8)
            badges.Children.Add(MakePill("原生 FP8", "#1F2563EB", "#2563EB"));
        else
            badges.Children.Add(MakePill("FP16 / INT8", "#1F64748B", "#475569"));

        if (!string.IsNullOrWhiteSpace(gpu.SourceURL))
        {
            var linkBtn = new Button
            {
                Content = "规格来源 ↗",
                Classes = { "LinkBtn" }
            };
            linkBtn.Click += (_, _) => UrlLauncher.Open(gpu.SourceURL);
            badges.Children.Add(linkBtn);
        }
        Grid.SetColumn(badges, 1);
        header.Children.Add(badges);
        root.Children.Add(header);

        // 7-column metrics grid
        var metricsGrid = new Grid
        {
            ColumnDefinitions = new ColumnDefinitions("*,*,*,*,1.3*,0.75*,1.15*"),
            ColumnSpacing = 10
        };
        AddMetricCell(metricsGrid, 0, "单卡显存", $"{(int)gpu.VramGB} GB ({gpu.MemoryType})");
        AddMetricCell(metricsGrid, 1, "显存带宽", $"{gpu.MemoryBandwidthGBs:F0} GB/s");
        AddMetricCell(metricsGrid, 2, "FP16/BF16", $"{gpu.Fp16TFLOPS:F0} TFLOPS");
        AddMetricCell(metricsGrid, 3, "FP8/INT8", $"{gpu.Fp8OrInt8TOPS:F0} TOPS");
        AddMetricCell(metricsGrid, 4, "机内互联", gpu.IntraNodeInterconnect);
        AddMetricCell(metricsGrid, 5, "TDP 功耗", $"{gpu.TdpWatts} W");
        var priceLabel = string.IsNullOrWhiteSpace(gpu.OfficialPriceLabel) ? "无官方资料" : gpu.OfficialPriceLabel;
        AddMetricCell(metricsGrid, 6, "官方价格", priceLabel, muted: priceLabel == "无官方资料");
        root.Children.Add(metricsGrid);

        // Notes
        root.Children.Add(new TextBlock
        {
            Text = gpu.Notes,
            FontSize = 12,
            Foreground = new SolidColorBrush(Color.Parse("#64748B")),
            TextWrapping = TextWrapping.Wrap
        });

        card.Child = root;
        return card;
    }

    private static void AddMetricCell(Grid grid, int col, string title, string value, bool muted = false)
    {
        var sp = new StackPanel { Spacing = 2 };
        sp.Children.Add(new TextBlock
        {
            Text = title,
            FontSize = 11,
            Foreground = new SolidColorBrush(Color.Parse("#64748B"))
        });
        sp.Children.Add(new TextBlock
        {
            Text = value,
            FontSize = 12,
            FontWeight = muted ? FontWeight.Normal : FontWeight.SemiBold,
            Foreground = new SolidColorBrush(Color.Parse(muted ? "#64748B" : "#0F172A")),
            TextWrapping = TextWrapping.Wrap
        });
        Grid.SetColumn(sp, col);
        grid.Children.Add(sp);
    }

    private static Border MakePill(string text, string bgHex, string fgHex) => new()
    {
        Background = new SolidColorBrush(Color.Parse(bgHex)),
        CornerRadius = new CornerRadius(4),
        Padding = new Thickness(7, 2),
        VerticalAlignment = VerticalAlignment.Center,
        Child = new TextBlock
        {
            Text = text,
            FontSize = 11,
            FontWeight = FontWeight.SemiBold,
            Foreground = new SolidColorBrush(Color.Parse(fgHex))
        }
    };
}
