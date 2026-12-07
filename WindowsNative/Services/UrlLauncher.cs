using System.Diagnostics;
using System.Runtime.InteropServices;

namespace LLMComputeCalculator.Services;

public static class UrlLauncher
{
    public static void Open(string? url)
    {
        if (string.IsNullOrWhiteSpace(url)) return;
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri)) return;
        if (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps) return;

        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                Process.Start(new ProcessStartInfo(uri.AbsoluteUri) { UseShellExecute = true });
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
            {
                Process.Start("open", uri.AbsoluteUri);
            }
            else
            {
                Process.Start("xdg-open", uri.AbsoluteUri);
            }
        }
        catch
        {
            // Ignore browser launch failures
        }
    }
}
