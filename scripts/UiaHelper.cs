// Out-of-process, DPI-aware Windows UI Automation snapshot helper for OpenSky-Jarvis.
// Runs in its own short-lived process so a hung third-party app can never freeze Jarvis.
// Outputs UTF-8 JSON to stdout and always skips IsPassword / offscreen elements.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;

public sealed class ControlRecord {
    public string id;
    public string name;
    public string role;
    public int x;
    public int y;
    public int width;
    public int height;
    public string window_title;
    public bool? state;
}

public sealed class SnapshotPayload {
    public string window_id;
    public string window_title;
    public long hwnd;
    public int pid;
    public bool truncated;
    public List<ControlRecord> controls = new List<ControlRecord>();
}

internal static class Program {
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern int GetWindowThreadProcessId(IntPtr hwnd, out int pid);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr hwnd);
    [DllImport("user32.dll")] static extern int GetSystemMetrics(int nIndex);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowText(IntPtr hwnd, StringBuilder text, int count);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowTextLength(IntPtr hwnd);
    [DllImport("user32.dll")] static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumWindowsProc callback, IntPtr lParam);
    delegate bool EnumWindowsProc(IntPtr hwnd, IntPtr lParam);

    static readonly HashSet<string> SkipRoles = new HashSet<string>(StringComparer.OrdinalIgnoreCase) {
        "Pane", "Group", "Window"
    };

    static string Sha256Hex(string raw) {
        using (var sha = SHA256.Create()) {
            byte[] data = sha.ComputeHash(Encoding.UTF8.GetBytes(raw));
            var sb = new StringBuilder(data.Length * 2);
            for (int i = 0; i < data.Length; i++) sb.Append(data[i].ToString("x2"));
            return sb.ToString().Substring(0, 24);
        }
    }

    static string GetTitle(IntPtr hwnd) {
        int len = GetWindowTextLength(hwnd);
        if (len <= 0) return "";
        var sb = new StringBuilder(len + 1);
        GetWindowText(hwnd, sb, sb.Capacity);
        return sb.ToString().Trim();
    }

    static bool IsUsableRect(Rect r) {
        if (Double.IsNaN(r.X) || Double.IsNaN(r.Y) || Double.IsNaN(r.Width) || Double.IsNaN(r.Height)) return false;
        if (Double.IsInfinity(r.X) || Double.IsInfinity(r.Y) || Double.IsInfinity(r.Width) || Double.IsInfinity(r.Height)) return false;
        if (Math.Abs(r.X) > 1000000 || Math.Abs(r.Y) > 1000000) return false;
        return r.Width >= 2 && r.Height >= 2;
    }

    static IntPtr FindTargetWindow(int selfPid, string windowFilter) {
        string filter = (windowFilter ?? "").Trim().ToLowerInvariant();
        if (filter.Length == 0) {
            IntPtr fg = GetForegroundWindow();
            if (fg != IntPtr.Zero && IsWindowVisible(fg) && !IsIconic(fg)) {
                int fgPid;
                GetWindowThreadProcessId(fg, out fgPid);
                if (fgPid > 0 && fgPid != selfPid) return fg;
            }
        }
        IntPtr found = IntPtr.Zero;
        EnumWindows(delegate(IntPtr hwnd, IntPtr lParam) {
            if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return true;
            int pid;
            GetWindowThreadProcessId(hwnd, out pid);
            if (pid <= 0 || pid == selfPid) return true;
            string title = GetTitle(hwnd);
            if (title.Length == 0) return true;
            string low = title.ToLowerInvariant();
            if (low == "program manager" || low == "jarvis" || low == "ultron") return true;
            if (filter.Length == 0 || low.Contains(filter)) {
                found = hwnd;
                return false;
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    static bool? ReadControlState(AutomationElement el, string role) {
        try {
            object pat;
            if (role == "CheckBox" || role == "Switch" || role == "MenuItem") {
                if (el.TryGetCurrentPattern(TogglePattern.Pattern, out pat)) {
                    var toggle = (TogglePattern)pat;
                    ToggleState ts = toggle.Current.ToggleState;
                    if (ts == ToggleState.On) return true;
                    if (ts == ToggleState.Off) return false;
                }
            } else if (role == "RadioButton" || role == "TabItem") {
                if (el.TryGetCurrentPattern(SelectionItemPattern.Pattern, out pat)) {
                    var sel = (SelectionItemPattern)pat;
                    return sel.Current.IsSelected;
                }
            }
        } catch {
            return null;
        }
        return null;
    }

    static void Walk(
        AutomationElement node,
        TreeWalker walker,
        string windowId,
        string windowTitle,
        int screenW,
        int screenH,
        int maxNodes,
        int timeoutMs,
        Stopwatch sw,
        SnapshotPayload payload,
        ref int visited
    ) {
        var stack = new Stack<AutomationElement>();
        stack.Push(node);
        while (stack.Count > 0) {
            if (visited >= maxNodes || sw.ElapsedMilliseconds >= timeoutMs) {
                payload.truncated = true;
                return;
            }
            AutomationElement cur = stack.Pop();
            visited++;
            try {
                if (cur.Current.IsPassword || cur.Current.IsOffscreen) continue;
                ControlType ct = cur.Current.ControlType;
                string role = ct != null ? (ct.ProgrammaticName ?? "").Replace("ControlType.", "") : "Custom";
                string name = (cur.Current.Name ?? "").Trim();
                Rect box = cur.Current.BoundingRectangle;

                if (!SkipRoles.Contains(role) && name.Length > 0 && IsUsableRect(box)) {
                    int cx = (int)Math.Round(((box.X + box.Width / 2.0) * 1000.0) / screenW);
                    int cy = (int)Math.Round(((box.Y + box.Height / 2.0) * 1000.0) / screenH);
                    int nw = (int)Math.Round((box.Width * 1000.0) / screenW);
                    int nh = (int)Math.Round((box.Height * 1000.0) / screenH);
                    if (cx >= 0 && cx <= 1000 && cy >= 0 && cy <= 1000 && nw >= 2 && nh >= 2) {
                        int[] rt = null;
                        try { rt = cur.GetRuntimeId(); } catch { rt = null; }
                        string rtKey = (rt != null && rt.Length > 0) ? String.Join(".", rt) : (visited.ToString());
                        payload.controls.Add(new ControlRecord {
                            id = Sha256Hex(windowId + ":" + rtKey),
                            name = name.Length > 140 ? name.Substring(0, 140) : name,
                            role = role,
                            x = cx,
                            y = cy,
                            width = nw,
                            height = nh,
                            window_title = windowTitle,
                            state = ReadControlState(cur, role),
                        });
                    }
                }

                AutomationElement child = null;
                try { child = walker.GetFirstChild(cur); } catch { child = null; }
                var children = new List<AutomationElement>();
                while (child != null && children.Count < 80 && sw.ElapsedMilliseconds < timeoutMs) {
                    children.Add(child);
                    try { child = walker.GetNextSibling(child); } catch { break; }
                }
                for (int i = children.Count - 1; i >= 0; i--) {
                    stack.Push(children[i]);
                }
            } catch {
                continue;
            }
        }
    }

    static int Main(string[] args) {
        Console.OutputEncoding = Encoding.UTF8;
        try { SetThreadDpiAwarenessContext(new IntPtr(-4)); } catch { }

        int selfPid = 0;
        string windowFilter = "";
        int maxNodes = 512;
        int timeoutMs = 900;

        for (int i = 0; i < args.Length; i++) {
            string a = args[i];
            if (a == "--self-pid" && i + 1 < args.Length) {
                int.TryParse(args[++i], out selfPid);
            } else if (a == "--window" && i + 1 < args.Length) {
                windowFilter = args[++i];
            } else if (a == "--max-nodes" && i + 1 < args.Length) {
                int parsed;
                if (int.TryParse(args[++i], out parsed) && parsed >= 10 && parsed <= 4000) maxNodes = parsed;
            } else if (a == "--timeout-ms" && i + 1 < args.Length) {
                int parsed;
                if (int.TryParse(args[++i], out parsed) && parsed >= 100 && parsed <= 5000) timeoutMs = parsed;
            }
        }

        var payload = new SnapshotPayload();
        var serializer = new JavaScriptSerializer { MaxJsonLength = 8 * 1024 * 1024 };

        try {
            IntPtr hwnd = FindTargetWindow(selfPid, windowFilter);
            if (hwnd == IntPtr.Zero) {
                Console.WriteLine(serializer.Serialize(payload));
                return 0;
            }
            int ownerPid;
            GetWindowThreadProcessId(hwnd, out ownerPid);
            string title = GetTitle(hwnd);
            long startTicks = 0;
            try {
                using (var proc = Process.GetProcessById(ownerPid)) {
                    startTicks = proc.StartTime.Ticks;
                }
            } catch { }

            string windowId = Sha256Hex(ownerPid + ":" + startTicks + ":" + hwnd.ToInt64());
            payload.window_id = windowId;
            payload.window_title = title;
            payload.hwnd = hwnd.ToInt64();
            payload.pid = ownerPid;

            int screenW = Math.Max(1, GetSystemMetrics(0));
            int screenH = Math.Max(1, GetSystemMetrics(1));
            AutomationElement root = AutomationElement.FromHandle(hwnd);
            if (root == null || root.Current.IsPassword || root.Current.IsOffscreen) {
                Console.WriteLine(serializer.Serialize(payload));
                return 0;
            }

            var sw = Stopwatch.StartNew();
            int visited = 0;
            Walk(
                root,
                TreeWalker.ControlViewWalker,
                windowId,
                title,
                screenW,
                screenH,
                maxNodes,
                timeoutMs,
                sw,
                payload,
                ref visited
            );
            Console.WriteLine(serializer.Serialize(payload));
            return 0;
        } catch {
            Console.WriteLine(serializer.Serialize(payload));
            return 0;
        }
    }
}
