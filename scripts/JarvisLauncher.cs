using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Windows.Forms;

namespace JarvisLauncher
{
    internal static class Program
    {
        private const string AppMutexName = @"Local\JarvisDesktopAssistant_SingleInstance";
        private const string LaunchMutexName = @"Local\JarvisDesktopAssistant_Launching";

        private static string FindPythonInDir(string dir)
        {
            if (string.IsNullOrEmpty(dir))
            {
                return null;
            }
            string pythonw = Path.Combine(dir, ".venv", "Scripts", "pythonw.exe");
            if (File.Exists(pythonw))
            {
                return pythonw;
            }
            string python = Path.Combine(dir, ".venv", "Scripts", "python.exe");
            if (File.Exists(python))
            {
                return python;
            }
            return null;
        }

        private static bool ResolveProject(out string projectDir, out string pythonExe)
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(
                Path.DirectorySeparatorChar,
                Path.AltDirectorySeparatorChar
            );
            string jarvisHome = Environment.GetEnvironmentVariable("JARVIS_HOME");
            string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string fallbackDir = Path.Combine(desktopDir, "jarvis");

            string[] candidates = new string[]
            {
                exeDir,
                Path.Combine(exeDir, "jarvis"),
                jarvisHome,
                fallbackDir,
                Path.Combine(userProfile, "OneDrive", "Desktop", "jarvis")
            };

            foreach (string cand in candidates)
            {
                string py = FindPythonInDir(cand);
                if (!string.IsNullOrEmpty(py))
                {
                    projectDir = cand;
                    pythonExe = py;
                    return true;
                }
            }

            projectDir = fallbackDir;
            pythonExe = Path.Combine(fallbackDir, ".venv", "Scripts", "pythonw.exe");
            return false;
        }

        [STAThread]
        private static int Main(string[] args)
        {
            bool checkOnly = false;
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    if (string.Equals(args[i], "--check", StringComparison.OrdinalIgnoreCase))
                    {
                        checkOnly = true;
                        break;
                    }
                }
            }

            string projectDir;
            string pythonExe;
            bool found = ResolveProject(out projectDir, out pythonExe);

            if (checkOnly)
            {
                string cfgPath = Path.Combine(projectDir, "config.yaml");
                return (found && File.Exists(pythonExe) && File.Exists(cfgPath)) ? 0 : 1;
            }

            Mutex existing = null;
            if (Mutex.TryOpenExisting(AppMutexName, out existing))
            {
                existing.Dispose();
                MessageBox.Show(
                    "Jarvis is already running.\n\nLook for the glowing orb on your screen or the Jarvis icon in your system tray.",
                    "Jarvis",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information
                );
                return 0;
            }

            bool createdNew = false;
            using (Mutex launchMutex = new Mutex(true, LaunchMutexName, out createdNew))
            {
                if (!createdNew)
                {
                    return 0;
                }

                if (!found || !File.Exists(pythonExe))
                {
                    MessageBox.Show(
                        "Could not find Jarvis Python environment at:\n" + pythonExe,
                        "Jarvis Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = pythonExe;
                    psi.Arguments = "-m jarvis";
                    psi.WorkingDirectory = projectDir;
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;

                    Process proc = Process.Start(psi);
                    if (proc == null)
                    {
                        MessageBox.Show(
                            "Failed to start Jarvis process.",
                            "Jarvis Launcher Error",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                        return 1;
                    }

                    if (proc.WaitForExit(2500) && proc.ExitCode != 0)
                    {
                        string logPath = Path.Combine(projectDir, "logs", "jarvis.log");
                        MessageBox.Show(
                            "Jarvis exited unexpectedly (code " + proc.ExitCode + ").\n\nCheck log:\n" + logPath,
                            "Jarvis Launcher Error",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                        return proc.ExitCode;
                    }
                    return 0;
                }
                catch (Exception ex)
                {
                    MessageBox.Show(
                        "Failed to launch Jarvis:\n" + ex.Message,
                        "Jarvis Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }
            }
        }
    }
}
