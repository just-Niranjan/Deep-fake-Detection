using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;

internal static class DinoMacDetector
{
    const int JobObjectExtendedLimitInformation = 9;
    const uint KillOnJobClose = 0x2000;

    static IntPtr job = IntPtr.Zero;
    static Process server;
    static readonly object logLock = new object();

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    static extern IntPtr CreateJobObject(IntPtr attributes, string name);

    [DllImport("kernel32.dll")]
    static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint length);

    [DllImport("kernel32.dll")]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

    [DllImport("kernel32.dll")]
    static extern bool CloseHandle(IntPtr handle);

    static int Main()
    {
        Console.Title = "DINO-MAC Detector";
        string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        Directory.SetCurrentDirectory(root);
        try
        {
            return Run(root);
        }
        catch (Exception ex)
        {
            Console.WriteLine(ex.Message);
            Wait();
            return 1;
        }
        finally
        {
            if (job != IntPtr.Zero)
            {
                CloseHandle(job);
                job = IntPtr.Zero;
            }
        }
    }

    static int Run(string root)
    {
        string python = Path.Combine(root, ".venv", "Scripts", "python.exe");
        if (!File.Exists(python))
        {
            Console.WriteLine("Missing " + python);
            Console.WriteLine("Create the project virtualenv before starting the detector.");
            Wait();
            return 1;
        }
        if (!File.Exists(Path.Combine(root, "ui", "dist", "index.html")))
        {
            Console.WriteLine("The page bundle is missing. Building ui\\dist ...");
            if (!BuildUi(root))
            {
                Wait();
                return 1;
            }
        }

        Directory.CreateDirectory(Path.Combine(root, "logs"));
        string already = HealthyUrl("http://127.0.0.1:8000/");
        if (already != null)
        {
            Console.WriteLine("DINO-MAC Detector is already running at " + already);
            Open(already);
            Console.WriteLine("This window did not start that server, so closing it leaves the detector running.");
            Wait();
            return 0;
        }

        string outLog = Path.Combine(root, "logs", "ui_server.out");
        string errLog = Path.Combine(root, "logs", "ui_server.err");
        File.WriteAllText(outLog, "");
        File.WriteAllText(errLog, "");

        var start = new ProcessStartInfo();
        start.FileName = python;
        start.Arguments = "-m app.main --port 8000";
        start.WorkingDirectory = root;
        start.UseShellExecute = false;
        start.CreateNoWindow = true;
        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        start.EnvironmentVariables["PYTHONUTF8"] = "1";
        start.EnvironmentVariables["MPLBACKEND"] = "Agg";
        start.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";

        job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero)
        {
            Console.WriteLine("Could not create a process job. The server would be left running, so startup stopped.");
            Wait();
            return 1;
        }
        IntPtr info = Marshal.AllocHGlobal(144);
        try
        {
            for (int i = 0; i < 144; i++)
            {
                Marshal.WriteByte(info, i, 0);
            }
            Marshal.WriteInt32(info, 16, unchecked((int)KillOnJobClose));
            if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, info, 144))
            {
                Console.WriteLine("Could not set the process job. Startup stopped.");
                Wait();
                return 1;
            }
        }
        finally
        {
            Marshal.FreeHGlobal(info);
        }

        Console.WriteLine("Loading F1 and F2 on the GPU. This usually takes under half a minute.");
        server = Process.Start(start);
        if (server == null || !AssignProcessToJobObject(job, server.Handle))
        {
            Console.WriteLine("The server process could not be tracked. Startup stopped.");
            if (server != null && !server.HasExited)
            {
                server.Kill();
            }
            Wait();
            return 1;
        }
        server.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) { Append(outLog, e.Data); };
        server.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { Append(errLog, e.Data); };
        server.BeginOutputReadLine();
        server.BeginErrorReadLine();

        var urlPattern = new Regex(@"http://127\.0\.0\.1:\d+/");
        string url = null;
        var started = DateTime.UtcNow;
        while ((DateTime.UtcNow - started).TotalSeconds < 120)
        {
            Thread.Sleep(1000);
            if (server.HasExited)
            {
                Console.WriteLine("The server stopped before it was ready. See logs\\ui_server.err");
                Wait();
                return 1;
            }
            string text = ReadShared(outLog);
            Match match = urlPattern.Match(text ?? "");
            if (!match.Success)
            {
                Console.WriteLine("Still loading... " + (int)(DateTime.UtcNow - started).TotalSeconds + "s");
                continue;
            }
            string candidate = match.Value;
            if (HealthyUrl(candidate) != null)
            {
                url = candidate;
                break;
            }
            Console.WriteLine("Still loading... " + (int)(DateTime.UtcNow - started).TotalSeconds + "s");
        }
        if (url == null)
        {
            Console.WriteLine("The detector did not become ready. See logs\\ui_server.err");
            Wait();
            return 1;
        }

        Console.WriteLine("DINO-MAC Detector is open at " + url);
        Open(url);
        Console.WriteLine("Press Enter to stop the detector and close this window.");
        Console.ReadLine();
        return 0;
    }

    static void Append(string path, string line)
    {
        if (line == null)
        {
            return;
        }
        lock (logLock)
        {
            File.AppendAllText(path, line + Environment.NewLine);
        }
    }

    static string ReadShared(string path)
    {
        try
        {
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (var reader = new StreamReader(stream, Encoding.UTF8))
            {
                return reader.ReadToEnd();
            }
        }
        catch (IOException)
        {
            return "";
        }
    }

    static string HealthyUrl(string origin)
    {
        string health = origin + "api/health";
        try
        {
            var request = (HttpWebRequest)WebRequest.Create(health);
            request.Timeout = 2000;
            request.ReadWriteTimeout = 2000;
            using (var response = (HttpWebResponse)request.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
            {
                string body = reader.ReadToEnd();
                if (response.StatusCode == HttpStatusCode.OK && body.Contains("\"status\": \"ready\""))
                {
                    return origin;
                }
                if (response.StatusCode == HttpStatusCode.OK && body.Contains("\"status\":\"ready\""))
                {
                    return origin;
                }
            }
        }
        catch (WebException)
        {
        }
        return null;
    }

    static void Open(string url)
    {
        var browser = new ProcessStartInfo();
        browser.FileName = url;
        browser.UseShellExecute = true;
        Process.Start(browser);
    }

    static bool BuildUi(string root)
    {
        var npm = new ProcessStartInfo();
        npm.FileName = "cmd.exe";
        npm.Arguments = "/c npm install && npm run build";
        npm.WorkingDirectory = Path.Combine(root, "ui");
        npm.UseShellExecute = false;
        var process = Process.Start(npm);
        if (process == null)
        {
            Console.WriteLine("Could not start npm.");
            return false;
        }
        process.WaitForExit();
        if (process.ExitCode != 0 || !File.Exists(Path.Combine(root, "ui", "dist", "index.html")))
        {
            Console.WriteLine("The page build failed. Run .\\run_ui.ps1 once from a terminal.");
            return false;
        }
        return true;
    }

    static void Wait()
    {
        Console.WriteLine("Press Enter to close this window.");
        Console.ReadLine();
    }
}
