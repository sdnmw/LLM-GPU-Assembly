using Avalonia.Controls;

namespace LLMComputeCalculator.Views;

public partial class MainWindow : Window
{
    private readonly CalculatorView _calculatorView;
    private readonly BenchmarkCardsView _benchmarkCardsView;
    private readonly HardwareCatalogView _hardwareCatalogView;
    private readonly AlgorithmDocsView _algorithmDocsView;
    private readonly Button[] _navButtons;

    public MainWindow()
    {
        InitializeComponent();

        _calculatorView = new CalculatorView();
        _benchmarkCardsView = new BenchmarkCardsView();
        _hardwareCatalogView = new HardwareCatalogView();
        _algorithmDocsView = new AlgorithmDocsView();

        _navButtons = [NavCalculator, NavBenchmarks, NavHardware, NavAlgorithms];

        NavCalculator.Click += (_, _) => SelectTab(0);
        NavBenchmarks.Click += (_, _) => SelectTab(1);
        NavHardware.Click += (_, _) => SelectTab(2);
        NavAlgorithms.Click += (_, _) => SelectTab(3);

        _benchmarkCardsView.LoadPresetRequested += preset =>
        {
            _calculatorView.ApplyBenchmarkPreset(preset);
            SelectTab(0);
        };

        SelectTab(0);
    }

    private void SelectTab(int index)
    {
        for (var i = 0; i < _navButtons.Length; i++)
        {
            _navButtons[i].Classes.Set("Active", i == index);
        }

        DetailHost.Content = index switch
        {
            0 => _calculatorView,
            1 => _benchmarkCardsView,
            2 => _hardwareCatalogView,
            3 => _algorithmDocsView,
            _ => _calculatorView
        };
    }
}
