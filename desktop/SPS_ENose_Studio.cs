using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace SpsEnoseStudio
{
    public class StudioControlForm : Form
    {
        private readonly string rootDir;
        private readonly int port;
        private readonly bool autoOpenApp;
        private Process backendProc = null;
        private bool ownsBackend = false;

        private Label lblStatusBadge;
        private Label lblTelemetry;
        private TextBox txtLog;
        private System.Windows.Forms.Timer pollTimer;

        public StudioControlForm(string baseDir, int serverPort, bool openAppOnReady)
        {
            this.rootDir = baseDir;
            this.port = serverPort;
            this.autoOpenApp = openAppOnReady;

            this.Text = "SPS E-Nose Command Studio v3.0 — Native Windows Control Center (.EXE)";
            this.Size = new Size(860, 560);
            this.MinimumSize = new Size(760, 480);
            this.StartPosition = FormStartPosition.CenterScreen;
            this.BackColor = Color.FromArgb(10, 17, 32);
            this.ForeColor = Color.FromArgb(226, 232, 240);
            this.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            BuildUi();

            this.Shown += (s, e) =>
            {
                AppendLog("[BOOT] Menginisialisasi SPS E-Nose Desktop Studio v3.0...");
                AppendLog("[ROOT] Direktori Proyek: " + this.rootDir);
                ThreadPool.QueueUserWorkItem(_ => EnsureBackendStarted(this.autoOpenApp));
                pollTimer.Start();
            };

            this.FormClosing += (s, e) =>
            {
                pollTimer.Stop();
                StopOwnedBackend();
            };
        }

        private void BuildUi()
        {
            Panel header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 76,
                BackColor = Color.FromArgb(15, 28, 54),
                Padding = new Padding(18, 12, 18, 12)
            };

            Label lblTitle = new Label
            {
                Text = "SPS E-NOSE COMMAND STUDIO v3.0",
                Font = new Font("Segoe UI", 14f, FontStyle.Bold),
                ForeColor = Color.FromArgb(248, 250, 252),
                AutoSize = true,
                Location = new Point(18, 12)
            };

            Label lblSub = new Label
            {
                Text = "8 Dataset E-Nose (914 File)  |  DSP & PCA/Silhouette  |  Simulator Fixed-Point ESP32-S3  |  Rust & Gnuplot",
                Font = new Font("Segoe UI", 9f, FontStyle.Regular),
                ForeColor = Color.FromArgb(148, 163, 184),
                AutoSize = true,
                Location = new Point(18, 42)
            };

            lblStatusBadge = new Label
            {
                Text = "STARTING...",
                Font = new Font("Consolas", 10f, FontStyle.Bold),
                ForeColor = Color.FromArgb(251, 191, 36),
                BackColor = Color.FromArgb(28, 45, 77),
                TextAlign = ContentAlignment.MiddleCenter,
                Size = new Size(170, 34),
                Location = new Point(650, 20),
                Anchor = AnchorStyles.Top | AnchorStyles.Right
            };

            header.Controls.Add(lblTitle);
            header.Controls.Add(lblSub);
            header.Controls.Add(lblStatusBadge);

            Panel telePanel = new Panel
            {
                Dock = DockStyle.Top,
                Height = 42,
                BackColor = Color.FromArgb(17, 27, 48),
                Padding = new Padding(18, 10, 18, 8)
            };

            lblTelemetry = new Label
            {
                Text = "Endpoint: http://127.0.0.1:" + port + "  |  Menunggu mesin DSP Python siap...",
                Font = new Font("Consolas", 9.5f, FontStyle.Regular),
                ForeColor = Color.FromArgb(56, 189, 248),
                Dock = DockStyle.Fill
            };
            telePanel.Controls.Add(lblTelemetry);

            FlowLayoutPanel btnBar = new FlowLayoutPanel
            {
                Dock = DockStyle.Top,
                Height = 54,
                BackColor = Color.FromArgb(12, 20, 38),
                Padding = new Padding(14, 10, 14, 8),
                WrapContents = false
            };

            Button btnNative = MakeButton("Buka Studio App (Native)", Color.FromArgb(16, 185, 129), Color.FromArgb(4, 28, 20));
            btnNative.Click += (s, e) => OpenNativeAppWindow();

            Button btnBrowser = MakeButton("Buka di Browser", Color.FromArgb(56, 189, 248), Color.FromArgb(6, 20, 38));
            btnBrowser.Click += (s, e) => OpenDefaultBrowser();

            Button btnTests = MakeButton("Jalankan 9 Uji Unit", Color.FromArgb(30, 48, 82), Color.White);
            btnTests.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => RunUnitTests());

            Button btnExport = MakeButton("Ekspor Rust & Gnuplot", Color.FromArgb(245, 158, 11), Color.FromArgb(20, 14, 4));
            btnExport.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ => ExportEmbeddedBundle());

            Button btnRestart = MakeButton("Restart Server", Color.FromArgb(30, 48, 82), Color.White);
            btnRestart.Click += (s, e) => ThreadPool.QueueUserWorkItem(_ =>
            {
                StopOwnedBackend();
                EnsureBackendStarted(false);
            });

            btnBar.Controls.AddRange(new Control[] { btnNative, btnBrowser, btnTests, btnExport, btnRestart });

            Panel logWrap = new Panel
            {
                Dock = DockStyle.Fill,
                Padding = new Padding(16, 10, 16, 16),
                BackColor = Color.FromArgb(10, 17, 32)
            };

            txtLog = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(6, 11, 22),
                ForeColor = Color.FromArgb(167, 243, 208),
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Consolas", 9.5f)
            };
            logWrap.Controls.Add(txtLog);

            this.Controls.Add(logWrap);
            this.Controls.Add(btnBar);
            this.Controls.Add(telePanel);
            this.Controls.Add(header);

            pollTimer = new System.Windows.Forms.Timer { Interval = 2000 };
            pollTimer.Tick += (s, e) => PollServerHealth();
        }

        private Button MakeButton(string text, Color bg, Color fg)
        {
            Button b = new Button
            {
                Text = text,
                AutoSize = true,
                Height = 32,
                FlatStyle = FlatStyle.Flat,
                BackColor = bg,
                ForeColor = fg,
                Font = new Font("Segoe UI", 9f, FontStyle.Bold),
                Padding = new Padding(8, 2, 8, 2),
                Margin = new Padding(4, 0, 6, 0),
                Cursor = Cursors.Hand
            };
            b.FlatAppearance.BorderSize = 0;
            return b;
        }

        private void AppendLog(string msg)
        {
            if (this.IsDisposed) return;
            if (this.InvokeRequired)
            {
                try { this.BeginInvoke(new Action<string>(AppendLog), msg); } catch { }
                return;
            }
            string line = "[" + DateTime.Now.ToString("HH:mm:ss") + "] " + msg + Environment.NewLine;
            txtLog.AppendText(line);
        }

        public static string FindPythonExe()
        {
            string[] candidates = new string[]
            {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Python\Python311\python.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Python\Python312\python.exe"),
                "python.exe",
                "python"
            };
            foreach (string c in candidates)
            {
                if (Path.IsPathRooted(c) && File.Exists(c)) return c;
            }
            return "python";
        }

        public static bool CheckHealthSync(int p, out string rawJson)
        {
            rawJson = "";
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:" + p + "/api/health");
                req.Timeout = 1500;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    rawJson = sr.ReadToEnd();
                    return resp.StatusCode == HttpStatusCode.OK;
                }
            }
            catch
            {
                return false;
            }
        }

        private void EnsureBackendStarted(bool launchWindowWhenReady)
        {
            string health;
            if (CheckHealthSync(this.port, out health))
            {
                AppendLog("[OK] Mesin backend sudah aktif di http://127.0.0.1:" + this.port);
                if (launchWindowWhenReady) OpenNativeAppWindow();
                return;
            }

            string py = FindPythonExe();
            string srvScript = Path.Combine(this.rootDir, @"dashboard\server.py");
            if (!File.Exists(srvScript))
            {
                AppendLog("[ERR] Tidak menemukan dashboard\\server.py di: " + srvScript);
                return;
            }

            AppendLog("[SPAWN] Menjalankan Python DSP Server: " + py);
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = py,
                Arguments = "\"" + srvScript + "\" --no-browser --port " + this.port,
                WorkingDirectory = this.rootDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };

            try
            {
                backendProc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                backendProc.OutputDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("[SRV] " + e.Data); };
                backendProc.ErrorDataReceived += (s, e) => { if (!string.IsNullOrEmpty(e.Data)) AppendLog("[LOG] " + e.Data); };
                backendProc.Start();
                backendProc.BeginOutputReadLine();
                backendProc.BeginErrorReadLine();
                ownsBackend = true;
                AppendLog("[PID] Backend Python berjalan dengan PID=" + backendProc.Id);

                for (int attempt = 0; attempt < 25; attempt++)
                {
                    Thread.Sleep(300);
                    if (CheckHealthSync(this.port, out health))
                    {
                        AppendLog("[READY] Endpoint http://127.0.0.1:" + this.port + " siap melayani 914 file!");
                        if (launchWindowWhenReady) OpenNativeAppWindow();
                        return;
                    }
                }
                AppendLog("[WARN] Server belum merespons dalam batas waktu awal; masih memantau...");
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal menjalankan backend: " + ex.Message);
            }
        }

        private void StopOwnedBackend()
        {
            try
            {
                if (ownsBackend && backendProc != null && !backendProc.HasExited)
                {
                    backendProc.Kill();
                    ownsBackend = false;
                    AppendLog("[STOP] Backend Python dihentikan dengan bersih.");
                }
            }
            catch { }
        }

        private void PollServerHealth()
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                string json;
                bool ok = CheckHealthSync(this.port, out json);
                if (this.IsDisposed) return;
                try
                {
                    this.BeginInvoke(new Action(() =>
                    {
                        if (ok)
                        {
                            lblStatusBadge.Text = "ONLINE : " + this.port;
                            lblStatusBadge.ForeColor = Color.FromArgb(52, 211, 153);
                            lblTelemetry.Text = "LIVE http://127.0.0.1:" + this.port + "  |  " + json.Replace("{", "").Replace("}", "").Replace("\"", "");
                        }
                        else
                        {
                            lblStatusBadge.Text = "OFFLINE";
                            lblStatusBadge.ForeColor = Color.FromArgb(248, 113, 113);
                        }
                    }));
                }
                catch { }
            });
        }

        private void OpenNativeAppWindow()
        {
            string url = "http://127.0.0.1:" + this.port;
            string[] edges = new string[]
            {
                @"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                @"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
            };
            foreach (string ep in edges)
            {
                if (File.Exists(ep))
                {
                    AppendLog("[APP] Membuka jendela aplikasi desktop native (Edge App Mode): " + url);
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = ep,
                        Arguments = "--app=" + url + " --window-size=1460,900",
                        UseShellExecute = true
                    });
                    return;
                }
            }
            OpenDefaultBrowser();
        }

        private void OpenDefaultBrowser()
        {
            string url = "http://127.0.0.1:" + this.port;
            AppendLog("[WEB] Membuka browser default: " + url);
            Process.Start(new ProcessStartInfo { FileName = url, UseShellExecute = true });
        }

        private void RunUnitTests()
        {
            string py = FindPythonExe();
            string testScript = Path.Combine(this.rootDir, @"code\test_sps.py");
            AppendLog("[TEST] Menjalankan 9 uji sintetis & analitis: " + testScript);
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = "\"" + testScript + "\"",
                    WorkingDirectory = this.rootDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (Process p = Process.Start(psi))
                {
                    string stdout = p.StandardOutput.ReadToEnd();
                    string stderr = p.StandardError.ReadToEnd();
                    p.WaitForExit();
                    foreach (string ln in stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                        AppendLog("  " + ln);
                    if (!string.IsNullOrEmpty(stderr)) AppendLog("[STDERR] " + stderr);
                }
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Gagal menjalankan uji unit: " + ex.Message);
            }
        }

        private void ExportEmbeddedBundle()
        {
            try
            {
                string outDir = Path.Combine(this.rootDir, "results");
                Directory.CreateDirectory(outDir);
                using (WebClient wc = new WebClient { Encoding = Encoding.UTF8 })
                {
                    string rs = wc.DownloadString("http://127.0.0.1:" + this.port + "/api/export_rust?dataset=beef&record_key=1.Inside-Outside&filter=ma&M=21");
                    string gp = wc.DownloadString("http://127.0.0.1:" + this.port + "/api/export_gnuplot?dataset=beef&record_key=1.Inside-Outside&filter=ma&M=21");
                    string rsPath = Path.Combine(outDir, "esp32s3_enose_firmware.rs");
                    string gpPath = Path.Combine(outDir, "sps_enose_multiplot.gp");
                    File.WriteAllText(rsPath, rs, Encoding.UTF8);
                    File.WriteAllText(gpPath, gp, Encoding.UTF8);
                    AppendLog("[EXPORT] Tersimpan modul Rust ESP32-S3: " + rsPath);
                    AppendLog("[EXPORT] Tersimpan skrip Gnuplot 5+: " + gpPath);
                }
            }
            catch (Exception ex)
            {
                AppendLog("[ERR] Ekspor gagal: " + ex.Message);
            }
        }
    }

    static class Program
    {
        [STAThread]
        static int Main(string[] args)
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            if (!File.Exists(Path.Combine(exeDir, @"dashboard\server.py")))
            {
                string parent = Directory.GetParent(exeDir) != null ? Directory.GetParent(exeDir).FullName : exeDir;
                if (File.Exists(Path.Combine(parent, @"dashboard\server.py"))) exeDir = parent;
            }

            int port = 8765;
            bool openApp = true;
            bool verifyOnly = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--no-app-window" || args[i] == "--no-browser") openApp = false;
                if (args[i] == "--verify") verifyOnly = true;
                if (args[i] == "--port" && i + 1 < args.Length) int.TryParse(args[i + 1], out port);
            }

            if (verifyOnly)
            {
                string json;
                if (StudioControlForm.CheckHealthSync(port, out json))
                {
                    Console.WriteLine("VERIFY_ALREADY_ONLINE:" + json);
                    return 0;
                }
                string py = StudioControlForm.FindPythonExe();
                string srv = Path.Combine(exeDir, @"dashboard\server.py");
                Process p = Process.Start(new ProcessStartInfo
                {
                    FileName = py,
                    Arguments = "\"" + srv + "\" --no-browser --port " + port,
                    WorkingDirectory = exeDir,
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
                try
                {
                    for (int k = 0; k < 25; k++)
                    {
                        Thread.Sleep(300);
                        if (StudioControlForm.CheckHealthSync(port, out json))
                        {
                            return 0;
                        }
                    }
                    return 2;
                }
                finally
                {
                    try { if (p != null && !p.HasExited) p.Kill(); } catch { }
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new StudioControlForm(exeDir, port, openApp));
            return 0;
        }
    }
}
