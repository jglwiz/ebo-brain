using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Microsoft.Web.WebView2.WinForms;

internal static class Program
{
    private const string Title = "EBO Brain 遥控";
    private static readonly string BrainRoot = Path.GetFullPath("../../..", AppContext.BaseDirectory);
    private static readonly string PanelConfigFile = Path.Combine(AppContext.BaseDirectory, "panel.config.json");
    private static readonly string LimitsFile = Path.Combine(BrainRoot, "local", "panel-drive-limits.json");

    private sealed record DriveLimits(int Travel, int Pivot, int Steering)
    {
        public static DriveLimits? Parse(string json)
        {
            var limits = JsonSerializer.Deserialize<DriveLimits>(json, JsonSerializerOptions.Web);
            return limits is { Travel: >= 1 and <= 80, Pivot: >= 1 and <= 80, Steering: >= 1 and <= 80 }
                ? limits : null;
        }
    }

    private sealed record RuntimePaths(
        string BodyRoot,
        string BodyBridgeExe,
        Uri BodyHome,
        Uri BrainHome,
        string PythonExe,
        string AccessJsonPath);

    private static RuntimePaths ResolvePaths(string? overrideAccessPath)
    {
        string bodyRel = "../ebo_body";
        string bodyUrl = "http://127.0.0.1:18580/";
        int brainPort = 18588;

        try
        {
            var bodyCfg = Path.Combine(BrainRoot, "body_client", "config", "body.json");
            if (File.Exists(bodyCfg))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(bodyCfg));
                if (doc.RootElement.TryGetProperty("body_repo_root", out var r) && !string.IsNullOrWhiteSpace(r.GetString()))
                    bodyRel = r.GetString()!;
                if (doc.RootElement.TryGetProperty("base_url", out var u) && !string.IsNullOrWhiteSpace(u.GetString()))
                    bodyUrl = u.GetString()!.TrimEnd('/') + "/";
            }
        }
        catch { }

        try
        {
            var panelCfg = Path.Combine(BrainRoot, "panel", "config", "panel.json");
            if (File.Exists(panelCfg))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(panelCfg));
                if (doc.RootElement.TryGetProperty("port", out var p) && p.TryGetInt32(out int portVal) && portVal > 0)
                    brainPort = portVal;
            }
        }
        catch { }

        string pythonExe = Environment.GetEnvironmentVariable("EBO_BRAIN_PYTHON") ?? "";
        try
        {
            if (File.Exists(PanelConfigFile))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(PanelConfigFile));
                if (string.IsNullOrWhiteSpace(pythonExe) && doc.RootElement.TryGetProperty("python_exe", out var py))
                    pythonExe = py.GetString() ?? "";
                if (doc.RootElement.TryGetProperty("port", out var p) && p.TryGetInt32(out int portVal) && portVal > 0)
                    brainPort = portVal;
            }
        }
        catch { }

        if (string.IsNullOrWhiteSpace(pythonExe)) pythonExe = "python.exe";
        string bodyRoot = Path.GetFullPath(bodyRel, BrainRoot);
        string bodyBridge = Path.Combine(bodyRoot, "local", "bin", "ebo-win-bridge.exe");
        string accessPath = overrideAccessPath ?? Path.Combine(bodyRoot, "config", "bridge_access.json");
        var brainHome = new Uri($"http://127.0.0.1:{brainPort}/");
        return new RuntimePaths(bodyRoot, bodyBridge, new Uri(bodyUrl), brainHome, pythonExe, accessPath);
    }

    private static async Task ConfigureDriveLimitsAsync(Microsoft.Web.WebView2.Core.CoreWebView2 web, Uri home)
    {
        DriveLimits? saved = null;
        try
        {
            if (File.Exists(LimitsFile)) saved = DriveLimits.Parse(File.ReadAllText(LimitsFile));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException) { }

        var seed = JsonSerializer.Serialize(saved, JsonSerializerOptions.Web);
        await web.AddScriptToExecuteOnDocumentCreatedAsync(
            $"if (window === top && location.href === '{home.AbsoluteUri}') window.eboDesktopLimits = {seed};");

        web.WebMessageReceived += (_, e) =>
        {
            if (e.Source != home.AbsoluteUri || web.Source != home.AbsoluteUri) return;
            bool ok = false;
            try
            {
                using var message = JsonDocument.Parse(e.WebMessageAsJson);
                if (message.RootElement.ValueKind != JsonValueKind.Object ||
                    !message.RootElement.TryGetProperty("driveLimits", out var data)) return;
                var limits = DriveLimits.Parse(data.GetRawText());
                if (limits != null)
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(LimitsFile)!);
                    File.WriteAllText(LimitsFile, JsonSerializer.Serialize(limits, JsonSerializerOptions.Web));
                    ok = true;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException) { }
            web.PostWebMessageAsJson(JsonSerializer.Serialize(new { limitsSaved = ok }));
        };
    }

    [STAThread]
    private static int Main(string[] args)
    {
        ApplicationConfiguration.Initialize();
        bool check = args is ["--check"] or ["--check", _];
        string? overrideAccess = check && args.Length == 2 ? args[1] : null;
        var paths = ResolvePaths(overrideAccess);

        string user, password;
        try
        {
            using var config = JsonDocument.Parse(File.ReadAllText(paths.AccessJsonPath));
            user = config.RootElement.GetProperty("web_user").GetString() ?? "";
            password = config.RootElement.GetProperty("web_pass").GetString() ?? "";
            if (string.IsNullOrWhiteSpace(user) || user.Contains(':') || string.IsNullOrWhiteSpace(password))
                throw new InvalidDataException();
        }
        catch (Exception)
        {
            if (!check) MessageBox.Show("找不到有效的网页登录配置. 请检查 ebo_body/config/bridge_access.json.", Title);
            return 2;
        }

        using var window = new Form
        {
            Text = Title,
            StartPosition = FormStartPosition.CenterScreen,
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath),
            BackColor = Color.FromArgb(12, 17, 26),
            ShowInTaskbar = !check,
            Opacity = check ? 0 : 1
        };
        var area = Screen.FromPoint(Cursor.Position).WorkingArea;
        int Px(int value) => (int)Math.Round(value * window.DeviceDpi / 96.0);
        window.MinimumSize = new Size(Px(380), Px(440));
        window.ClientSize = new Size(Math.Min(Px(1600), area.Width - Px(64)),
                                     Math.Min(Px(816), area.Height - Px(96)));
        if (!check) window.WindowState = FormWindowState.Maximized;

        var status = new Label
        {
            Dock = DockStyle.Fill,
            ForeColor = Color.White,
            TextAlign = ContentAlignment.MiddleCenter,
            Text = "正在启动本机 EBO Brain 遥控服务…"
        };
        window.Controls.Add(status);
        int exitCode = 1;
        window.Shown += async (_, _) =>
        {
            try
            {
                await EnsureServicesAsync(paths, user, password, check);
                if (window.IsDisposed) return;
                await OpenAsync(window, paths, user, password);
                exitCode = 0;
                status.Visible = false;
            }
            catch (Exception e)
            {
                if (window.IsDisposed) return;
                status.BringToFront();
                exitCode = e is UnauthorizedAccessException ? 3 : 4;
                status.Text = e switch
                {
                    UnauthorizedAccessException => "网页登录失败. 请检查本机桥接的网页账号和密码.",
                    InvalidOperationException => "无法核实本机 EBO Brain / Body 服务. 请检查端口占用与安装位置.",
                    _ => "遥控页打开失败. 请检查 Python 环境、本机桥接与 Edge WebView2."
                };
            }
            finally
            {
                if (check && !window.IsDisposed) window.Close();
            }
        };
        Application.Run(window);
        return exitCode;
    }

    private static async Task EnsureServicesAsync(RuntimePaths paths, string user, string password, bool check)
    {
        // 1. Ensure ebo_body native bridge is running (starts silently when needed, never wakes robot).
        if (Owner(paths.BodyHome.Port, paths.BodyBridgeExe) == 0 && !check)
        {
            if (!File.Exists(paths.BodyBridgeExe)) throw new InvalidOperationException();
            using var proc = Process.Start(new ProcessStartInfo(paths.BodyBridgeExe)
            {
                WorkingDirectory = paths.BodyRoot,
                UseShellExecute = false,
                CreateNoWindow = true,
                ArgumentList = { "-repo", paths.BodyRoot, "-idle-release", "120" }
            });
            for (int i = 0; i < 60 && proc?.HasExited == false && Owner(paths.BodyHome.Port, paths.BodyBridgeExe) == 0; i++)
                await Task.Delay(200);
        }
        if (Owner(paths.BodyHome.Port, paths.BodyBridgeExe) != 1) throw new InvalidOperationException();

        // 2. Ensure ebo_brain panel HTTP server is running on BrainHome.Port.
        int brainOwner = Owner(paths.BrainHome.Port, paths.PythonExe);
        if (brainOwner == 0 && !check)
        {
            var psi = new ProcessStartInfo(paths.PythonExe)
            {
                WorkingDirectory = BrainRoot,
                UseShellExecute = false,
                CreateNoWindow = true,
                ArgumentList = { "-m", "panel.server", "--port", paths.BrainHome.Port.ToString() }
            };
            using var proc = Process.Start(psi);
            for (int i = 0; i < 75 && proc?.HasExited == false && Owner(paths.BrainHome.Port, paths.PythonExe) == 0; i++)
                await Task.Delay(200);
            brainOwner = Owner(paths.BrainHome.Port, paths.PythonExe);
        }
        if (brainOwner != 1) throw new InvalidOperationException();

        // 3. Verify Brain panel realm, credentials, and auto-reconnect paused session (without waking).
        using var http = new HttpClient(new HttpClientHandler { UseProxy = false, AllowAutoRedirect = false })
        {
            BaseAddress = paths.BrainHome,
            Timeout = TimeSpan.FromSeconds(8)
        };
        using var probe = await http.GetAsync("brain/health");
        if (probe.StatusCode != HttpStatusCode.Unauthorized ||
            !probe.Headers.WwwAuthenticate.Any(h => h.Scheme == "Basic" && h.Parameter == "realm=\"EBO Brain Panel\""))
            throw new InvalidOperationException();

        http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Basic",
            Convert.ToBase64String(Encoding.UTF8.GetBytes(user + ":" + password)));
        using var health = await http.GetAsync("brain/health");
        if (health.StatusCode == HttpStatusCode.Unauthorized) throw new UnauthorizedAccessException();
        health.EnsureSuccessStatusCode();
        using var hDoc = JsonDocument.Parse(await health.Content.ReadAsStringAsync());
        if (!hDoc.RootElement.TryGetProperty("service", out var svc) || svc.GetString() != "ebo-brain-panel")
            throw new InvalidOperationException();

        using var info = await http.GetAsync("info");
        if (info.StatusCode == HttpStatusCode.Unauthorized) throw new UnauthorizedAccessException();
        info.EnsureSuccessStatusCode();
        using var data = JsonDocument.Parse(await info.Content.ReadAsStringAsync());
        if (!check && data.RootElement.TryGetProperty("paused", out var paused) && paused.GetBoolean())
        {
            using var reconnect = await http.PostAsync("connection/start", null);
            reconnect.EnsureSuccessStatusCode();
        }
    }

    private static async Task OpenAsync(Form window, RuntimePaths paths, string user, string password)
    {
        var browser = new WebView2
        {
            Dock = DockStyle.Fill,
            CreationProperties = new CoreWebView2CreationProperties
            {
                UserDataFolder = Path.Combine(BrainRoot, "local", "runtime", "panel-webview"),
                IsInPrivateModeEnabled = true,
                AdditionalBrowserArguments = "--no-proxy-server"
            }
        };
        window.Controls.Add(browser);
        await browser.EnsureCoreWebView2Async();
        var web = browser.CoreWebView2;

        var previousState = window.WindowState;
        var previousBounds = window.RestoreBounds;
        web.ContainsFullScreenElementChanged += (_, _) =>
        {
            if (window.IsDisposed) return;
            if (web.ContainsFullScreenElement)
            {
                previousState = window.WindowState;
                previousBounds = window.RestoreBounds;
                var screen = Screen.FromControl(window);
                window.WindowState = FormWindowState.Normal;
                window.FormBorderStyle = FormBorderStyle.None;
                window.Bounds = screen.Bounds;
            }
            else
            {
                window.FormBorderStyle = FormBorderStyle.Sizable;
                window.Bounds = previousBounds;
                window.WindowState = previousState;
            }
        };

        web.Settings.IsPasswordAutosaveEnabled = false;
        web.Settings.AreDevToolsEnabled = false;
        web.Settings.AreDefaultContextMenusEnabled = false;
        web.NewWindowRequested += (_, e) => e.Handled = true;
        web.NavigationStarting += (_, e) => e.Cancel = !paths.BrainHome.AbsoluteUri.Equals(e.Uri, StringComparison.Ordinal);

        var loaded = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        bool attempted = false;
        web.BasicAuthenticationRequested += (_, e) =>
        {
            if (attempted || e.Uri != paths.BrainHome.AbsoluteUri ||
                !e.Challenge.StartsWith("Basic ", StringComparison.OrdinalIgnoreCase) ||
                Owner(paths.BrainHome.Port, paths.PythonExe) != 1)
            {
                e.Cancel = true;
                loaded.TrySetException(new UnauthorizedAccessException());
                return;
            }
            attempted = true;
            e.Response.UserName = user;
            e.Response.Password = password;
        };
        web.NavigationCompleted += (_, e) =>
        {
            if (e.HttpStatusCode != 401 && (!e.IsSuccess || e.HttpStatusCode != 200))
                loaded.TrySetException(new UnauthorizedAccessException());
        };
        web.WebResourceResponseReceived += (_, e) =>
        {
            if (e.Request.Uri == new Uri(paths.BrainHome, "brain/map").AbsoluteUri && e.Response.StatusCode == 200)
                loaded.TrySetResult();
        };

        await ConfigureDriveLimitsAsync(web, paths.BrainHome);
        web.Navigate(paths.BrainHome.AbsoluteUri);
        await loaded.Task.WaitAsync(TimeSpan.FromSeconds(15));
        browser.BringToFront();
    }

    [DllImport("iphlpapi.dll")]
    private static extern uint GetExtendedTcpTable(IntPtr table, ref int size, bool sort, int family, int kind, int reserved);

    private static int Owner(int port, string expectedExe)
    {
        int size = 0;
        GetExtendedTcpTable(IntPtr.Zero, ref size, false, 2, 3, 0);
        if (size < 4) return -1;
        var table = Marshal.AllocHGlobal(size);
        try
        {
            if (GetExtendedTcpTable(table, ref size, false, 2, 3, 0) != 0) return -1;
            int count = Marshal.ReadInt32(table);
            int result = 0;
            bool matchByNameOnly = !Path.IsPathRooted(expectedExe);
            for (int i = 0; i < count; i++)
            {
                IntPtr row = table + 4 + 24 * i;
                if (Marshal.ReadInt32(row, 4) is not (0 or 0x0100007f) ||
                    IPAddress.NetworkToHostOrder(Marshal.ReadInt16(row, 8)) != port) continue;
                using var process = Process.GetProcessById(Marshal.ReadInt32(row, 20));
                var actualPath = process.MainModule?.FileName;
                if (string.IsNullOrEmpty(actualPath)) return -1;
                if (matchByNameOnly)
                {
                    if (!Path.GetFileName(actualPath).Equals(Path.GetFileName(expectedExe), StringComparison.OrdinalIgnoreCase))
                        return -1;
                }
                else if (!Path.GetFullPath(expectedExe).Equals(Path.GetFullPath(actualPath), StringComparison.OrdinalIgnoreCase))
                {
                    return -1;
                }
                result = 1;
            }
            return result;
        }
        catch (Exception) { return -1; }
        finally { Marshal.FreeHGlobal(table); }
    }
}
