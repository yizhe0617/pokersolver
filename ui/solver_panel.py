"""
ui/solver_panel.py — live solver 主控面板(tk.Toplevel,有標題列、可關、不卡滑鼠)。

控制 CPU solver 的「收斂度」(accuracy + max_iteration)、執行緒、引擎選擇。
更新傳入的 `solver_cfg` dict —— `stream_advisor.solver_worker` 每次解前讀它,**即時生效**。

引擎:
  - CPU:console_solver.exe,文字協定可程式驅動 → live 唯一可用。
  - GPU(TexasSolverGPU):閉源 GUI、無 CLI/console → 只能離線手動研究,**不可 live 選用**(故 disabled)。
收斂度:accuracy 越低 / max_iteration 越多 → 越收斂、越準、越慢。
"""
import tkinter as tk

# 收斂度預設:名稱 → (accuracy 可剝削度%, max_iteration)
_PRESETS = {
    "快速":  (1.0, 20),
    "平衡":  (0.5, 50),
    "精準":  (0.2, 150),
}
_BG, _CARD, _FG, _DIM, _ACC = "#171a21", "#21262e", "#e6e6e6", "#8a8f99", "#4da3ff"


class SolverControlPanel(tk.Toplevel):
    def __init__(self, master, solver_cfg: dict):
        super().__init__(master)
        self.cfg = solver_cfg
        self.title("Solver 主控")
        self.attributes("-topmost", True)
        self.configure(bg=_BG, padx=14, pady=12)
        self.geometry("+40+360")
        self.resizable(False, False)

        tk.Label(self, text="⚙  Solver 主控", bg=_BG, fg=_FG,
                 font=("Microsoft JhengHei", 13, "bold")).pack(anchor="w", pady=(0, 10))

        # ── 引擎 ──
        eng = tk.Frame(self, bg=_BG); eng.pack(fill="x", pady=3)
        tk.Label(eng, text="引擎", bg=_BG, fg=_DIM, width=6, anchor="w").pack(side="left")
        self.engine_var = tk.StringVar(value=solver_cfg.get("engine", "cpu"))
        tk.Radiobutton(eng, text="CPU (live)", variable=self.engine_var, value="cpu",
                       bg=_BG, fg=_FG, selectcolor=_CARD, activebackground=_BG,
                       command=self._apply).pack(side="left")
        tk.Radiobutton(eng, text="GPU (GUI版·離線研究,不可 live)", variable=self.engine_var,
                       value="gpu", bg=_BG, fg=_DIM, selectcolor=_CARD,
                       state="disabled").pack(side="left", padx=(8, 0))

        # ── 收斂度(預設)──
        conv = tk.Frame(self, bg=_BG); conv.pack(fill="x", pady=3)
        tk.Label(conv, text="收斂度", bg=_BG, fg=_DIM, width=6, anchor="w").pack(side="left")
        self.preset_var = tk.StringVar(value=self._match_preset())
        for name in _PRESETS:
            tk.Radiobutton(conv, text=name, variable=self.preset_var, value=name,
                           bg=_BG, fg=_FG, selectcolor=_CARD, activebackground=_BG,
                           command=self._apply_preset).pack(side="left")

        # ── 細調 accuracy / iterations ──
        fine = tk.Frame(self, bg=_BG); fine.pack(fill="x", pady=3)
        tk.Label(fine, text="細調", bg=_BG, fg=_DIM, width=6, anchor="w").pack(side="left")
        tk.Label(fine, text="可剝削%", bg=_BG, fg=_FG).pack(side="left")
        self.acc_var = tk.DoubleVar(value=float(solver_cfg["accuracy"]))
        tk.Spinbox(fine, from_=0.1, to=3.0, increment=0.1, width=4, textvariable=self.acc_var,
                   command=self._apply, bg=_CARD, fg=_FG, justify="center").pack(side="left", padx=(2, 10))
        tk.Label(fine, text="迭代", bg=_BG, fg=_FG).pack(side="left")
        self.iter_var = tk.IntVar(value=int(solver_cfg["max_iteration"]))
        tk.Spinbox(fine, from_=10, to=500, increment=10, width=5, textvariable=self.iter_var,
                   command=self._apply, bg=_CARD, fg=_FG, justify="center").pack(side="left", padx=2)

        # ── 執行緒 ──
        thr = tk.Frame(self, bg=_BG); thr.pack(fill="x", pady=3)
        tk.Label(thr, text="執行緒", bg=_BG, fg=_DIM, width=6, anchor="w").pack(side="left")
        self.thr_var = tk.IntVar(value=int(solver_cfg["threads"]))
        tk.Spinbox(thr, from_=1, to=8, width=4, textvariable=self.thr_var,
                   command=self._apply, bg=_CARD, fg=_FG, justify="center").pack(side="left")
        tk.Label(thr, text="⚠ Windows >1 可能崩", bg=_BG, fg="#d08a00").pack(side="left", padx=(8, 0))

        # ── 狀態 ──
        self.status = tk.Label(self, text="", bg=_BG, fg=_ACC, font=("Consolas", 9))
        self.status.pack(anchor="w", pady=(10, 0))
        self._refresh_status()

    # ── 邏輯 ──
    def _match_preset(self):
        cur = (round(float(self.cfg["accuracy"]), 2), int(self.cfg["max_iteration"]))
        for name, v in _PRESETS.items():
            if (round(v[0], 2), v[1]) == cur:
                return name
        return ""

    def _apply_preset(self):
        acc, it = _PRESETS[self.preset_var.get()]
        self.acc_var.set(acc); self.iter_var.set(it)
        self._apply()

    def _apply(self):
        """把 UI 值寫回 solver_cfg(solver_worker 下次解前讀到)。"""
        try:
            self.cfg["engine"] = self.engine_var.get()
            self.cfg["accuracy"] = max(0.05, float(self.acc_var.get()))
            self.cfg["max_iteration"] = max(5, int(self.iter_var.get()))
            self.cfg["threads"] = max(1, int(self.thr_var.get()))
        except (tk.TclError, ValueError):
            return
        self.preset_var.set(self._match_preset())
        self._refresh_status()

    def _refresh_status(self):
        c = self.cfg
        self.status.config(text=f"目前: 可剝削{c['accuracy']}%  迭代{c['max_iteration']}  "
                                f"執行緒{c['threads']}  引擎{c['engine'].upper()}")
