#!/usr/bin/env python3
import os
import tkinter as tk
from tkinter import filedialog, ttk, font, simpledialog, messagebox
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
from scipy.optimize import curve_fit

MARKERS = ["o", "s", "^", "D", "v", "<", ">", "p", "h", "x", "+", "*", "|", "_"]


class PlotGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ILL TAS Plotter")
        self.root.geometry("1650x1200")

        self.files = []
        self._updating_combos = False

        mpl.rcParams["savefig.directory"] = os.getcwd()

        style = ttk.Style()
        style.theme_use("clam")
        base_font = font.nametofont("TkDefaultFont")
        base_font.configure(size=18)
        self.root.option_add("*Font", base_font)

        top = ttk.Frame(self.root)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(top, text="Add File", command=self.add_file).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Add Folder", command=self.add_folder).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Remove Selected", command=self.remove_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Merge Selected", command=self.merge_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Rename Selected", command=self.rename_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Fit Gaussian(s)", command=self.fit_gaussian).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Fit Cosine", command=self.fit_cosine).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Clear Fit", command=self.clear_fit).pack(side=tk.LEFT, padx=2)

        panes = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        left = ttk.Frame(panes)
        panes.add(left, weight=0)

        fs = ("TkDefaultFont", 18)
        ttk.Label(left, text="Loaded files:", font=fs).pack(anchor=tk.W, padx=4, pady=2)
        list_frame = ttk.Frame(left)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=2)
        self.listbox = tk.Listbox(list_frame, width=30, height=12, selectmode=tk.EXTENDED, exportselection=False)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        ctrl = ttk.Frame(left)
        ctrl.pack(fill=tk.X, padx=4, pady=4)

        ttk.Label(ctrl, text="X:", font=fs).grid(row=0, column=0, padx=2, pady=2, sticky=tk.E)
        self.x_var = tk.StringVar()
        self.x_menu = ttk.Combobox(ctrl, textvariable=self.x_var, state="readonly", width=6, font=fs)
        self.x_menu.grid(row=0, column=1, padx=2, pady=2)
        self.x_var.trace_add("write", lambda *_: self.on_combo_change())

        ttk.Label(ctrl, text="Y:", font=fs).grid(row=1, column=0, padx=2, pady=2, sticky=tk.E)
        self.y_var = tk.StringVar()
        self.y_menu = ttk.Combobox(ctrl, textvariable=self.y_var, state="readonly", width=6, font=fs)
        self.y_menu.grid(row=1, column=1, padx=2, pady=2)
        self.y_var.trace_add("write", lambda *_: self.on_combo_change())

        ttk.Label(ctrl, text="Norm:", font=fs).grid(row=2, column=0, padx=2, pady=2, sticky=tk.E)
        self.norm_var = tk.StringVar(value="M1")
        self.norm_menu = ttk.Combobox(ctrl, textvariable=self.norm_var, state="readonly", width=6, font=fs)
        self.norm_menu.grid(row=2, column=1, padx=2, pady=2)
        self.norm_var.trace_add("write", lambda *_: self.on_combo_change())

        ttk.Label(ctrl, text="Scale:", font=fs).grid(row=3, column=0, padx=2, pady=2, sticky=tk.E)
        self.scale_var = tk.StringVar(value="1")
        self.scale_entry = ttk.Entry(ctrl, textvariable=self.scale_var, width=6, font=fs)
        self.scale_entry.grid(row=3, column=1, padx=2, pady=2)
        self.scale_var.trace_add("write", lambda *_: self.root.after_idle(self.apply_scale))

        self.pol_label = ttk.Label(ctrl, text="", font=("TkDefaultFont", 14), wraplength=280, justify=tk.LEFT)
        self.pol_label.grid(row=4, column=0, columnspan=2, padx=2, pady=2, sticky=tk.W)

        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        self.listbox.bind("<Delete>", lambda e: self.remove_selected())
        self.listbox.bind("<Control-a>", self.select_all)
        self.listbox.bind("<Control-A>", self.select_all)

        right = ttk.Frame(panes)
        panes.add(right, weight=1)

        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.cmd_var = tk.StringVar()
        self.cmd_entry = ttk.Entry(right, textvariable=self.cmd_var, font=("TkDefaultFont", 20))
        self.cmd_entry.pack(fill=tk.X, padx=5, pady=(0, 5))
        self.cmd_entry.configure(state="readonly")

        self.root.after(200, lambda: panes.sashpos(0, 420))

    def add_folder(self):
        folder = filedialog.askdirectory(title="Select folder with ILL TAS data", initialdir=os.getcwd())
        if not folder:
            return
        paths = []
        for fname in sorted(os.listdir(folder)):
            fpath = os.path.join(folder, fname)
            if os.path.isfile(fpath) and not fname.endswith(".nxs"):
                paths.append(fpath)
        if not paths:
            messagebox.showinfo("No files", "No ASCII data files found in selected folder")
            return
        self._load_files(paths)

    def add_file(self):
        paths = filedialog.askopenfilenames(
            title="Select ILL TAS ASCII data files (skip .nxs)",
            initialdir=os.getcwd(),
        )
        if not paths:
            return
        self._load_files(paths)

    def _load_files(self, paths):
        for path in paths:
            if path.endswith(".nxs"):
                continue
            result = self.parse_file(path)
            if result is not None:
                data, command, col_names, pol_info = result
                fname = path.split("/")[-1]
                axis = self.detect_scan_axis(command, col_names)
                x0 = axis if axis else ("EN" if "EN" in col_names else col_names[0])
                default_legend = self.extract_qh_text(command)
                scan_tag = (x0 + " scan, ") if x0 else ""
                name = fname + ", " + scan_tag + default_legend if default_legend else fname + ", " + scan_tag.rstrip(", ")
                self.files.append({
                    "name": name, "path": path, "data": data,
                    "col_names": col_names, "command": command,
                    "default_legend": default_legend, "scan_axis": x0,
                    "x_axis": x0, "y_axis": "CNTS", "norm": "M1", "scale": 1.0,
                    "zetaconfig": pol_info["zetaconfig"],
                    "flipper": pol_info["flipper"],
                    "ib": pol_info["ib"],
                })
        self.rebuild_listbox()
        if self.files:
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(0)
            self.on_select()
            self.plot()

    def merge_selected(self):
        sel = self.listbox.curselection()
        if len(sel) < 2:
            messagebox.showinfo("Merge", "Select at least 2 files to merge")
            return

        x_axes = set(self.files[i].get("x_axis", "EN") for i in sel)
        if len(x_axes) > 1:
            messagebox.showwarning("Merge",
                "Selected files have different X axes.\nSet them to the same axis first.")
            return
        x_axis_name = next(iter(x_axes))

        self.root.attributes("-topmost", True)
        self.root.update()
        bin_size = simpledialog.askfloat("Merge Bin Size", "X bin size:",
                                         initialvalue=0.01, parent=self.root)
        self.root.attributes("-topmost", False)
        if bin_size is None or bin_size <= 0:
            return

        all_x, all_cnts, all_m1 = [], [], []
        for i in sel:
            f = self.files[i]
            cols = {n: j for j, n in enumerate(f["col_names"])}
            data = f["data"]
            if x_axis_name not in cols or "CNTS" not in cols:
                continue
            x = data[:, cols[x_axis_name]]
            cnts = data[:, cols["CNTS"]]
            m1 = data[:, cols["M1"]] if "M1" in cols else np.ones_like(cnts)
            all_x.append(x)
            all_cnts.append(cnts)
            all_m1.append(m1)

        if not all_x:
            return

        all_x = np.concatenate(all_x)
        all_cnts = np.concatenate(all_cnts)
        all_m1 = np.concatenate(all_m1)

        lo = np.floor(all_x.min() / bin_size) * bin_size
        hi = np.ceil(all_x.max() / bin_size) * bin_size
        edges = np.arange(lo, hi + bin_size * 0.5, bin_size)

        mx, mc, mm = [], [], []
        for k in range(len(edges) - 1):
            mask = (all_x >= edges[k]) & (all_x < edges[k + 1])
            if not np.any(mask):
                continue
            bx, bc, bm = all_x[mask], all_cnts[mask], all_m1[mask]
            total_c = np.sum(bc)
            total_m = np.sum(bm)
            w = np.abs(bc) + 1e-30
            cx = np.average(bx, weights=w)
            mx.append(cx)
            mc.append(total_c)
            mm.append(total_m)

        if not mx:
            messagebox.showinfo("Merge", "No data fell into any bin")
            return

        data_arr = np.column_stack([np.array(mx), np.array(mc), np.array(mm)])
        col_names = [x_axis_name, "CNTS", "M1"]

        src = [self.files[i]["name"].split(",")[0].strip() for i in sel]
        label = "MERGED: " + " + ".join(src)
        if len(label) > 80:
            label = label[:77] + "..."

        insert_pos = max(sel) + 1
        self.files.insert(insert_pos, {
            "name": label, "path": "", "data": data_arr,
            "col_names": col_names,
            "command": f"MERGED {len(sel)} files, {len(mx)} bins, bin={bin_size}",
            "default_legend": "", "scan_axis": x_axis_name,
            "x_axis": x_axis_name, "y_axis": "CNTS", "norm": "M1", "scale": 1.0,
        })
        self.rebuild_listbox()
        new_idx = insert_pos
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(new_idx)
        self.listbox.see(new_idx)
        self.listbox.focus_set()
        self.on_select()

    def detect_scan_axis(self, command, col_names):
        import re
        m_a3 = re.search(r'\ba3\s+([\d.-]+)\s+da3\s+([\d.-]+)', command)
        if m_a3:
            return "A3" if "A3" in col_names else None
        m_rm = re.search(r'\brm\s+([\d.-]+)\s+drm\s+([\d.-]+)', command)
        if m_rm:
            return "RM" if "RM" in col_names else None
        m_qh = re.search(r'\bqh\s+[\d.-]+\s+[\d.-]+\s+[\d.-]+\s+[\d.-]+\s+dqh\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)', command)
        if m_qh:
            dqs = [("QH", float(m_qh.group(1))), ("QK", float(m_qh.group(2))),
                   ("QL", float(m_qh.group(3))), ("EN", float(m_qh.group(4)))]
            for name, val in dqs:
                if val != 0 and name in col_names:
                    return name
        m_gen = re.search(r'\b(\w+)\s+[\d.-]+\s+d\1\s+[\d.-]+', command)
        if m_gen:
            axis = m_gen.group(1).upper()
            if axis in col_names:
                return axis
        return None

    def apply_scale(self, *args):
        sel = self.listbox.curselection()
        if not sel:
            return
        scale_str = self.scale_entry.get().strip()
        try:
            s = float(scale_str) if scale_str else 1.0
        except ValueError:
            s = 1.0
        self.files[sel[0]]["scale"] = s
        self.plot()

    def on_combo_change(self):
        if self._updating_combos:
            return
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        x = self.x_var.get()
        y = self.y_var.get()
        n = self.norm_var.get()
        if x and y:
            self.files[idx]["x_axis"] = x
            self.files[idx]["y_axis"] = y
            self.files[idx]["norm"] = n
            self.plot()

    def remove_selected(self):
        sel = self.listbox.curselection()
        for i in reversed(sel):
            del self.files[i]
        self.rebuild_listbox()
        if self.files:
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(min(sel[0], len(self.files) - 1) if sel else 0)
            self.on_select()
            self.plot()
        else:
            self.ax.clear()
            self.canvas.draw()
            self.cmd_var.set("")

    def on_select(self, event=None):
        sel = self.listbox.curselection()
        if sel:
            idx = sel[0]
            f = self.files[idx]
            self.cmd_var.set(f.get("command", ""))
            self._updating_combos = True
            self.x_menu["values"] = f["col_names"]
            self.y_menu["values"] = f["col_names"]
            self.norm_menu["values"] = ["None"] + f["col_names"]
            self.x_var.set(f["x_axis"])
            self.y_var.set(f["y_axis"])
            self.norm_var.set(f["norm"])
            self.scale_var.set(str(f.get("scale", 1.0)))
            zc = f.get("zetaconfig")
            fl = f.get("flipper", {})
            mode = {2: "Bootstrap", 3: "Anti-bootstrap"}.get(zc, "")
            parts = []
            if zc is not None:
                fl_str = " ".join(f"{k}={int(v)}" for k, v in sorted(fl.items()))
                parts.append(f"{mode} (Zeta={zc})  {fl_str}")
            ib = f.get("ib", {})
            ib11 = ib.get("IB11", 0)
            ib21 = ib.get("IB21", 0)
            ib12 = ib.get("IB12", 0)
            ib22 = ib.get("IB22", 0)
            all4 = all(3.9 <= abs(v) <= 4.1 for v in [ib11, ib21, ib12, ib22])
            all_nonzero = all(abs(v) > 0.01 for v in [ib11, ib21, ib12, ib22])
            if not all4 and all_nonzero:
                s11 = 1 if ib11 >= 0 else -1
                s21 = 1 if ib21 >= 0 else -1
                s12 = 1 if ib12 >= 0 else -1
                s22 = 1 if ib22 >= 0 else -1
                if s11 == s12 and s21 == s22:
                    parts.append("Non-echo")
                else:
                    parts.append("Echo")
            self.pol_label.config(text="  ".join(parts) if parts else "")
            self._updating_combos = False
            self.plot()

    def select_all(self, event=None):
        self.listbox.selection_set(0, tk.END)
        self.on_select()
        self.plot()
        return "break"

    def rename_selected(self):
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        initial = self.files[idx]["name"]
        new = simpledialog.askstring("Rename", "New legend text:", initialvalue=initial, parent=self.root)
        if new and new.strip():
            self.files[idx]["name"] = new.strip()
            self.rebuild_listbox()
            for i in sel:
                self.listbox.selection_set(i)
            self.plot()

    def extract_qh_text(self, command):
        import re
        m = re.search(r'\bqh\s+(.*?)\s+dqh\b', command)
        if m:
            return "Q=(" + m.group(1).strip() + ")"
        return ""

    def rebuild_listbox(self):
        self.listbox.delete(0, tk.END)
        for f in self.files:
            self.listbox.insert(tk.END, f["name"])

    def parse_file(self, path):
        try:
            with open(path, encoding="ascii") as f:
                lines = f.readlines()
        except Exception:
            return None
        command = ""
        col_names = []
        rows = []
        in_header = False
        zetaconfig = None
        flipper = {}
        ib = {}
        for line in lines:
            parts = line.split()
            if not in_header:
                if line.startswith("COMND:"):
                    command = line.replace("COMND:", "").strip()
                if "ZETACONFIG=" in line:
                    try:
                        zetaconfig = int(line.split("=")[1].strip())
                    except (ValueError, IndexError):
                        pass
                if "F11" in line and "F21" in line:
                    import re as _re
                    for m in _re.finditer(r'(?<!\w)F(\d+)\s*=\s*([\d.eE+-]+)', line):
                        try:
                            flipper[f"F{m.group(1)}"] = float(m.group(2))
                        except ValueError:
                            pass
                if "IB11" in line or "IB12" in line or "IB22" in line:
                    import re as _re
                    for m in _re.finditer(r'(?<!\w)IB(\d+)\s*=\s*([\d.eE+-]+)', line):
                        try:
                            ib[f"IB{m.group(1)}"] = float(m.group(2))
                        except ValueError:
                            pass
                if parts and parts[0] == "PNT":
                    seen = {}
                    for name in parts:
                        if name in seen:
                            seen[name] += 1
                            col_names.append(f"{name}_mon")
                        else:
                            seen[name] = 0
                            col_names.append(name)
                    in_header = True
                continue
            if len(parts) < len(col_names):
                continue
            try:
                row = [float(parts[i]) for i in range(len(col_names))]
                rows.append(row)
            except (ValueError, IndexError):
                continue
        if rows:
            return np.array(rows), command, col_names, {"zetaconfig": zetaconfig, "flipper": flipper, "ib": ib}
        return None

    def plot(self):
        if not self.files:
            return
        sel = self.listbox.curselection()
        if not sel:
            self.ax.clear()
            self.canvas.draw()
            return

        self.ax.clear()

        x_axes_used = set()
        for idx in sel:
            x_axes_used.add(self.files[idx].get("x_axis", "EN"))

        if len(x_axes_used) > 1:
            messagebox.showwarning(
                "Mismatched X axes",
                "Selected files have different X axes: " + ", ".join(sorted(x_axes_used))
            )

        for plot_idx, idx in enumerate(sel):
            f = self.files[idx]
            cols = {name: i for i, name in enumerate(f["col_names"])}
            data = f["data"]
            x_name = f.get("x_axis", "EN")
            y_name = f.get("y_axis", "CNTS")
            norm_name = f.get("norm", "None")

            if x_name not in cols or y_name not in cols:
                continue

            x = data[:, cols[x_name]]
            y = data[:, cols[y_name]].copy()
            err = np.sqrt(np.abs(data[:, cols["CNTS"]]))

            if norm_name != "None" and norm_name in cols:
                norm = data[:, cols[norm_name]]
                y = y / norm
                err = err / norm

            y = y * f.get("scale", 1.0)
            err = err * f.get("scale", 1.0)

            mk = MARKERS[plot_idx % len(MARKERS)]
            self.ax.errorbar(x, y, yerr=err, fmt=f"{mk}-", capsize=3, label=f["name"])

            if "fit" in f:
                fit = f["fit"]
                self.ax.plot(fit["xf"], fit["yf_total"], "r-", lw=2)
                for cy, cl in zip(fit["comp_y"], fit["comp_labels"]):
                    self.ax.plot(fit["xf"], cy, "--", lw=1.5, label=cl)

        x_label = " / ".join(sorted(x_axes_used))
        f0 = self.files[sel[0]]
        y_name = f0.get("y_axis", "CNTS")
        norm_name = f0.get("norm", "None")
        self.ax.set_xlabel(x_label, fontsize=24)
        ylabel = y_name
        if norm_name != "None":
            denom = norm_name
            if f0.get("scale", 1.0) != 1.0:
                denom = f"{f0['scale']}\u00d7{norm_name}"
            ylabel += f" / {denom}"
        self.ax.set_ylabel(ylabel, fontsize=24)
        self.ax.tick_params(labelsize=18)
        self.ax.legend(fontsize=21)
        self.ax.grid(True)
        self.fig.tight_layout()
        self.canvas.draw()

    def fit_gaussian(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("Fit", "Select a file to fit")
            return

        if hasattr(self, "_fit_cid"):
            self.fig.canvas.mpl_disconnect(self._fit_cid)

        idx = sel[0]
        f = self.files[idx]
        cols = {n: i for i, n in enumerate(f["col_names"])}
        data = f["data"]
        x_name = f.get("x_axis", "EN")
        y_name = f.get("y_axis", "CNTS")
        norm_name = f.get("norm", "None")

        if x_name not in cols or y_name not in cols:
            messagebox.showerror("Fit", "Missing required columns")
            return

        x = data[:, cols[x_name]]
        y = data[:, cols[y_name]].copy()
        err = np.sqrt(np.abs(data[:, cols["CNTS"]]))

        if norm_name != "None" and norm_name in cols:
            n = data[:, cols[norm_name]]
            mask = n != 0
            y = np.where(mask, y / n, 0)
            err = np.where(mask, err / n, 0)

        y = y * f.get("scale", 1.0)
        err = err * f.get("scale", 1.0)

        valid = err > 0
        if np.sum(valid) < 4:
            messagebox.showerror("Fit", "Need at least 4 points with non-zero error")
            return
        x, y, err = x[valid], y[valid], err[valid]

        self._fit_text = None
        self._fit_state = {
            "current": 0, "step": 0,
            "x_peak": 0, "y_peak": 0, "x_fwhm": 0,
            "bg_values": [], "guesses": [],
            "data": (x, y, err), "file_name": f["name"],
            "file_ref": f,
        }
        self._show_fit_instruction()
        self._fit_cid = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_fit_click)

    def _set_fit_text(self, msg):
        if self._fit_text is not None:
            self._fit_text.set_text(msg)
        else:
            self._fit_text = self.ax.text(
                0.02, 0.05, msg, transform=self.ax.transAxes,
                fontsize=14, color="red", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          alpha=0.85, edgecolor="red"))
        self.canvas.draw()

    def _clear_fit_text(self):
        if self._fit_text is not None:
            self._fit_text.remove()
            self._fit_text = None

    def _show_fit_instruction(self):
        s = self._fit_state
        g = s["current"] + 1
        step_names = {0: "PEAK", 1: "FWHM", 2: "BACKGROUND"}
        msg = f"Gaussian {g}: Click on the {step_names[s['step']]}"
        if s["step"] == 0 and s["current"] > 0:
            msg += "  (RIGHT-CLICK to fit)"
        self._set_fit_text(msg)

    def _finish_gaussian(self):
        s = self._fit_state
        bg = s["bg_values"][0] if s["bg_values"] else 0
        A = s["y_peak"] - bg
        x0 = s["x_peak"]
        fwhm = 2 * abs(s["x_peak"] - s["x_fwhm"])
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        s["guesses"].extend([A, x0, sigma])
        s["current"] += 1
        s["step"] = 0

    def _on_fit_click(self, event):
        if event.inaxes != self.ax:
            return
        s = self._fit_state

        if s["step"] == 0 and s["current"] > 0 and event.button == 3:
            self.fig.canvas.mpl_disconnect(self._fit_cid)
            self._clear_fit_text()
            self.canvas.draw()
            self._perform_gaussian_fit()
            return

        if s["step"] == 0:
            s["x_peak"], s["y_peak"] = event.xdata, event.ydata
            s["step"] = 1
        elif s["step"] == 1:
            s["x_fwhm"] = event.xdata
            if s["current"] == 0:
                s["step"] = 2
            else:
                self._finish_gaussian()
        elif s["step"] == 2:
            s["bg_values"].append(event.ydata)
            self._finish_gaussian()

        self._show_fit_instruction()
        self.canvas.draw()

    @staticmethod
    def _fmt_val_err(val, err):
        if err <= 0 or not np.isfinite(err):
            return f"{val:.4g}"
        dec = max(0, -int(np.floor(np.log10(abs(err)))) + 2)
        return f"{val:.{dec}f} \u00b1 {err:.{dec}f}"

    def _perform_gaussian_fit(self):
        s = self._fit_state
        x, y, err = s["data"]
        n_gauss = len(s["guesses"]) // 3
        FWHM_FAC = 2 * np.sqrt(2 * np.log(2))

        bg0 = s["bg_values"][0] if s["bg_values"] else 0
        p0 = [bg0]
        for g in range(n_gauss):
            p0.extend(s["guesses"][3 * g : 3 * g + 3])

        def multi_gauss(x, *p):
            result = np.full_like(x, p[0], dtype=float)
            for g in range(n_gauss):
                A = p[1 + 3 * g]
                x0 = p[1 + 3 * g + 1]
                sig = p[1 + 3 * g + 2]
                result += A * np.exp(-0.5 * ((x - x0) / sig) ** 2)
            return result

        try:
            popt, pcov = curve_fit(multi_gauss, x, y, p0=p0,
                                   sigma=err, absolute_sigma=True, maxfev=50000)
            perr = np.sqrt(np.diag(pcov))
        except Exception as e:
            messagebox.showerror("Fit Error", f"Fit failed:\n{e}")
            return

        xf = np.linspace(x.min(), x.max(), 500)
        yf = multi_gauss(xf, *popt)

        bg_str = self._fmt_val_err(popt[0], perr[0])
        comp_y, comp_labels = [], []
        for g in range(n_gauss):
            A = popt[1 + 3 * g]
            x0 = popt[1 + 3 * g + 1]
            sig = popt[1 + 3 * g + 2]
            eA = perr[1 + 3 * g]
            ex0 = perr[1 + 3 * g + 1]
            esig = perr[1 + 3 * g + 2]
            fwhm = FWHM_FAC * abs(sig)
            efwhm = FWHM_FAC * esig
            area = abs(A) * abs(sig) * np.sqrt(2 * np.pi)
            earea = np.sqrt(2 * np.pi) * np.sqrt(sig**2 * eA**2 + A**2 * esig**2)
            yf_g = popt[0] + A * np.exp(-0.5 * ((xf - x0) / sig) ** 2)
            comp_y.append(yf_g)
            comp_labels.append(
                f"G{g+1}: Area={self._fmt_val_err(area, earea)}, "
                f"x0={self._fmt_val_err(x0, ex0)}, "
                f"FWHM={self._fmt_val_err(fwhm, efwhm)}")

        s["file_ref"]["fit"] = {
            "xf": xf, "yf_total": yf,
            "comp_y": comp_y, "comp_labels": comp_labels,
        }

        self.ax.plot(xf, yf, "r-", lw=2, label=f"Total fit (bg={bg_str})")
        for yg, lbl in zip(comp_y, comp_labels):
            self.ax.plot(xf, yg, "--", lw=1.5, label=lbl)
        self.ax.legend(fontsize=16)
        self.canvas.draw()

    def fit_cosine(self):
        sel = self.listbox.curselection()
        if not sel:
            messagebox.showinfo("Fit", "Select a file to fit")
            return

        if hasattr(self, "_fit_cid"):
            self.fig.canvas.mpl_disconnect(self._fit_cid)

        idx = sel[0]
        f = self.files[idx]
        cols = {n: i for i, n in enumerate(f["col_names"])}
        data = f["data"]
        x_name = f.get("x_axis", "EN")
        y_name = f.get("y_axis", "CNTS")
        norm_name = f.get("norm", "None")

        if x_name not in cols or y_name not in cols:
            messagebox.showerror("Fit", "Missing required columns")
            return

        x = data[:, cols[x_name]]
        y = data[:, cols[y_name]].copy()
        err = np.sqrt(np.abs(data[:, cols["CNTS"]]))

        if norm_name != "None" and norm_name in cols:
            n = data[:, cols[norm_name]]
            mask = n != 0
            y = np.where(mask, y / n, 0)
            err = np.where(mask, err / n, 0)

        y = y * f.get("scale", 1.0)
        err = err * f.get("scale", 1.0)

        valid = err > 0
        if np.sum(valid) < 4:
            messagebox.showerror("Fit", "Need at least 4 points with non-zero error")
            return
        x, y, err = x[valid], y[valid], err[valid]

        self._fit_text = None
        self._fit_state = {
            "type": "cosine",
            "step": 0,
            "x_low": 0, "y_low": 0,
            "x_high": 0, "y_high": 0,
            "data": (x, y, err),
            "file_name": f["name"],
            "file_ref": f,
        }
        self._show_cosine_instruction()
        self._fit_cid = self.fig.canvas.mpl_connect(
            "button_press_event", self._on_cosine_click)

    def _show_cosine_instruction(self):
        s = self._fit_state
        step_names = {0: "LOW POINT (minimum)", 1: "HIGH POINT (maximum)"}
        msg = f"Click on the {step_names[s['step']]}"
        self._set_fit_text(msg)

    def _on_cosine_click(self, event):
        if event.inaxes != self.ax:
            return
        s = self._fit_state

        if s["step"] == 0:
            s["x_low"], s["y_low"] = event.xdata, event.ydata
            s["step"] = 1
        elif s["step"] == 1:
            s["x_high"], s["y_high"] = event.xdata, event.ydata
            self.fig.canvas.mpl_disconnect(self._fit_cid)
            self._clear_fit_text()
            self.canvas.draw()
            self._perform_cosine_fit()
            return

        self._show_cosine_instruction()
        self.canvas.draw()

    def _perform_cosine_fit(self):
        s = self._fit_state
        x, y, err = s["data"]

        y_low, y_high = s["y_low"], s["y_high"]
        x_low, x_high = s["x_low"], s["x_high"]

        A0 = (y_high - y_low) / 2
        C0 = (y_high + y_low) / 2
        period0 = 2 * abs(x_high - x_low)
        if period0 == 0:
            period0 = (x.max() - x.min()) / 2

        dx = x_high - x_low
        if dx > 0:
            x0_0 = x_high
        else:
            x0_0 = x_low

        def cosine_func(x, A, x0, period, C):
            return A * np.cos(2 * np.pi * (x - x0) / period) + C

        p0 = [A0, x0_0, period0, C0]

        try:
            popt, pcov = curve_fit(cosine_func, x, y, p0=p0,
                                   sigma=err, absolute_sigma=True, maxfev=50000)
            perr = np.sqrt(np.diag(pcov))
        except Exception as e:
            messagebox.showerror("Fit Error", f"Fit failed:\n{e}")
            return

        xf = np.linspace(x.min(), x.max(), 500)
        yf = cosine_func(xf, *popt)

        A_fit, x0_fit, period_fit, C_fit = popt
        eA, ex0, eperiod, eC = perr

        comp_y = [cosine_func(xf, A_fit, x0_fit, period_fit, C_fit)]
        comp_labels = [
            f"Amp={self._fmt_val_err(abs(A_fit), eA)}, "
            f"x0={self._fmt_val_err(x0_fit, ex0)}\n"
            f"Period={self._fmt_val_err(abs(period_fit), eperiod)}, "
            f"C={self._fmt_val_err(C_fit, eC)}"]

        s["file_ref"]["fit"] = {
            "xf": xf, "yf_total": yf,
            "comp_y": comp_y, "comp_labels": comp_labels,
        }

        self.ax.plot(xf, yf, "r-", lw=2, label=f"Cosine fit:\n{comp_labels[0]}")
        self.ax.legend(fontsize=16)
        self.canvas.draw()

    def clear_fit(self):
        sel = self.listbox.curselection()
        if not sel:
            return
        for idx in sel:
            self.files[idx].pop("fit", None)
        self.plot()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    PlotGUI().run()
