using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using LLMComputeCalculator.Models;
using LLMComputeCalculator.Services;

namespace LLMComputeCalculator.Views;

public partial class BenchmarkCardsView : UserControl
{
    private readonly List<PublicBenchmarkCard> _allCards;
    public event Action<PublicBenchmarkCard>? LoadPresetRequested;

    public BenchmarkCardsView()
    {
        InitializeComponent();
        _allCards = CatalogLoader.Load().Benchmarks;
        FilterBox.TextChanged += (_, _) => RenderCards();
        RenderCards();
    }

    private void RenderCards()
    {
        CardsHost.Children.Clear();
        var q = (FilterBox.Text ?? "").Trim().ToLowerInvariant();
        var filtered = string.IsNullOrEmpty(q)
            ? _allCards
            : _allCards.Where(c =>
                c.Title.ToLowerInvariant().Contains(q) ||
                c.GpuName.ToLowerInvariant().Contains(q) ||
                c.QuantizationAndEngine.ToLowerInvariant().Contains(q)).ToList();

        foreach (var card in filtered)
        {
            CardsHost.Children.Add(BuildBenchmarkCard(card));
        }
    }

    private Control BuildBenchmarkCard(PublicBenchmarkCard card)
    {
        var container = new Border
        {
            Classes = { "Card" }
        };

        var stack = new StackPanel { Spacing = 11 };

        // Header
        var header = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto"), ColumnSpacing = 12 };
        var titleBlock = new StackPanel { Spacing = 4 };
        var titleRow = new WrapPanel { Orientation = Orientation.Horizontal };
        titleRow.Children.Add(new TextBlock
        {
            Text = card.Title,
            FontSize = 17,
            FontWeight = FontWeight.Bold,
            Margin = new Thickness(0, 0, 8, 0),
            VerticalAlignment = VerticalAlignment.Center
        });
        titleRow.Children.Add(new Border
        {
            Background = new SolidColorBrush(Color.Parse(card.IsMeasured ? "#2416A34A" : "#24EA580C")),
            CornerRadius = new CornerRadius(5),
            Padding = new Thickness(8, 3),
            VerticalAlignment = VerticalAlignment.Center,
            Child = new TextBlock
            {
                Text = card.BadgeText,
                FontSize = 11,
                FontWeight = FontWeight.SemiBold,
                Foreground = new SolidColorBrush(Color.Parse(card.IsMeasured ? "#15803D" : "#C2410C"))
            }
        });
        titleBlock.Children.Add(titleRow);
        titleBlock.Children.Add(new TextBlock
        {
            Text = $"{card.Subtitle}  ·  总显存 {card.TotalVRAMLabel}",
            FontSize = 13,
            Foreground = new SolidColorBrush(Color.Parse("#64748B"))
        });
        header.Children.Add(titleBlock);

        var loadBtn = new Button
        {
            Content = "载入到计算器 →",
            Classes = { "Primary" },
            FontSize = 12,
            Padding = new Thickness(12, 6),
            VerticalAlignment = VerticalAlignment.Top
        };
        loadBtn.Click += (_, _) => LoadPresetRequested?.Invoke(card);
        Grid.SetColumn(loadBtn, 1);
        header.Children.Add(loadBtn);
        stack.Children.Add(header);

        // Engine pill
        stack.Children.Add(new Border
        {
            Background = new SolidColorBrush(Color.Parse("#142563EB")),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10, 6),
            Child = new TextBlock
            {
                Text = $"部署配置：{card.QuantizationAndEngine}",
                FontSize = 12,
                Foreground = new SolidColorBrush(Color.Parse("#1E3A8A")),
                TextWrapping = TextWrapping.Wrap
            }
        });

        // Summary highlight
        stack.Children.Add(new TextBlock
        {
            Text = card.SummaryHighlight,
            FontSize = 13,
            Foreground = new SolidColorBrush(Color.Parse("#0F172A")),
            TextWrapping = TextWrapping.Wrap,
            LineHeight = 19
        });

        // Performance table
        var tableBorder = new Border
        {
            BorderBrush = new SolidColorBrush(Color.Parse("#E2E8F0")),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            ClipToBounds = true
        };
        var tableRows = new StackPanel();
        tableRows.Children.Add(BuildTableRow(
            ["并发场景", "输入 / 输出", "上下文窗口", "首字延迟 TTFT", "单字延迟 TPOT/ITL", "输出吞吐"],
            isHeader: true, isAlt: false));

        for (var i = 0; i < card.DataPoints.Count; i++)
        {
            var dp = card.DataPoints[i];
            tableRows.Children.Add(BuildTableRow(
                [dp.ConcurrencyLabel, dp.InputOutputLabel, dp.ContextLabel, dp.TtftLabel, dp.TpotOrItlLabel, dp.ThroughputLabel],
                isHeader: false, isAlt: i % 2 == 1));
        }
        tableBorder.Child = tableRows;
        stack.Children.Add(tableBorder);

        // Footer caveat & link
        var footer = new Grid { ColumnDefinitions = new ColumnDefinitions("*,Auto"), ColumnSpacing = 14 };
        footer.Children.Add(new TextBlock
        {
            Text = $"备注：{card.CaveatNote}",
            FontSize = 12,
            Foreground = new SolidColorBrush(Color.Parse("#64748B")),
            TextWrapping = TextWrapping.Wrap
        });
        if (!string.IsNullOrWhiteSpace(card.SourceURL))
        {
            var srcBtn = new Button
            {
                Content = $"查看原报告：{card.SourceTitle} ↗",
                Classes = { "LinkBtn" },
                VerticalAlignment = VerticalAlignment.Top
            };
            srcBtn.Click += (_, _) => UrlLauncher.Open(card.SourceURL);
            Grid.SetColumn(srcBtn, 1);
            footer.Children.Add(srcBtn);
        }
        stack.Children.Add(footer);

        container.Child = stack;
        return container;
    }

    private static Control BuildTableRow(string[] cols, bool isHeader, bool isAlt)
    {
        var bg = isHeader ? "#F1F5F9" : (isAlt ? "#F8FAFC" : "#FFFFFF");
        var border = new Border
        {
            Background = new SolidColorBrush(Color.Parse(bg)),
            BorderBrush = new SolidColorBrush(Color.Parse("#E2E8F0")),
            BorderThickness = isHeader ? new Thickness(0, 0, 0, 1) : new Thickness(0),
            Padding = new Thickness(10, 7)
        };

        var grid = new Grid
        {
            ColumnDefinitions = new ColumnDefinitions("0.9*,1.1*,1.0*,1.25*,1.35*,1.1*"),
            ColumnSpacing = 8
        };

        for (var i = 0; i < cols.Length; i++)
        {
            var isLast = i == cols.Length - 1;
            var tb = new TextBlock
            {
                Text = cols[i],
                FontSize = 12,
                FontWeight = isHeader || isLast || i == 0 ? FontWeight.SemiBold : FontWeight.Normal,
                Foreground = new SolidColorBrush(Color.Parse(
                    isHeader ? "#475569" : (isLast ? "#2563EB" : "#0F172A"))),
                HorizontalAlignment = isLast ? HorizontalAlignment.Right : HorizontalAlignment.Left,
                TextWrapping = TextWrapping.Wrap
            };
            Grid.SetColumn(tb, i);
            grid.Children.Add(tb);
        }

        border.Child = grid;
        return border;
    }
}
