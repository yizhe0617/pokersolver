"""
ui/control_panel.py
系統主控介面 (dashboard) — 多桌 GTO 教練主控台

功能:
  - tk.Tk 主視窗，讓使用者啟停 MultiTableCoach 並總覽所有牌桌狀態
  - 顯示各桌的街道、手牌、公牌、底池、GTO 建議、狀態
  - 整合 MultiTableCoach(在 daemon 執行緒中輪詢)
  - 提供 MultiHudManager 鉤子(若存在則同步更新 HUD)
  - 所有跨執行緒 UI 更新透過 self.after(0, ...) 排程

注意:
  - PokerHUD (hud/overlay.py) 本身是 tk.Tk root，多桌時不可直接多開。
    建議透過外部 MultiHudManager 管理多個 tk.Toplevel HUD。
  - 無顯示環境無法實跑，但 py_compile 需通過。
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Optional

from utils.logger import logger


# ─────────────────────────────────────────────────────────────────────────────
# 顏色主題(與 hud/overlay.py 保持風格一致)
# ─────────────────────────────────────────────────────────────────────────────
_COLORS = {
    "bg":          "#0d1117",
    "bg_card":     "#161b22",
    "bg_header":   "#1c2128",
    "accent":      "#58a6ff",
    "success":     "#3fb950",
    "warning":     "#d29922",
    "danger":      "#f85149",
    "text":        "#e6edf3",
    "text_dim":    "#8b949e",
    "border":      "#30363d",
}


class ControlPanel(tk.Tk):
    """
    多桌 GTO 教練主控台視窗。

    版面:
      - 頂部標題列
      - 控制列: Start/Stop 按鈕、title 關鍵字 Entry、迭代數 Spinbox
      - ttk.Treeview 牌桌清單
      - 底部狀態列

    屬性:
      solver_exe   : str  — TexasSolver 執行檔路徑
      template_dir : str|None — 牌張模板目錄
      hud_manager  : 可選的 MultiHudManager，需有 update(key, state, strategy) 方法
    """

    # Treeview 欄位定義: (欄位 id, 標題, 寬度)
    _COLUMNS = [
        ("window",  "視窗",   200),
        ("street",  "街道",    70),
        ("hand",    "手牌",    80),
        ("board",   "公牌",   140),
        ("pot",     "底池",    70),
        ("suggest", "GTO建議", 180),
        ("status",  "狀態",   100),
    ]

    def __init__(self, solver_exe: str, template_dir: Optional[str] = None):
        """
        初始化主控台。

        參數:
          solver_exe   : TexasSolver 執行檔完整路徑
          template_dir : 牌張模板目錄(傳給 MultiTableCoach)
        """
        super().__init__()
        self.solver_exe: str = solver_exe
        self.template_dir: Optional[str] = template_dir
        self.hud_manager = None          # 由外部掛上 MultiHudManager

        # MultiTableCoach 實例與背景執行緒
        self._coach = None               # MultiTableCoach
        self._coach_thread: Optional[threading.Thread] = None
        self._running: bool = False

        self._build_window()
        self._build_ui()
        self._refresh_status()

    # ─────────────────────────────────────────────────────────────────────────
    # 視窗設定
    # ─────────────────────────────────────────────────────────────────────────

    def _build_window(self):
        """設定主視窗外觀與基本屬性。"""
        self.title("多桌 GTO 教練 主控台")
        self.configure(bg=_COLORS["bg"])
        self.resizable(True, True)
        self.minsize(760, 420)
        # 初始置中
        self.geometry("900x520")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─────────────────────────────────────────────────────────────────────────
    # UI 建構
    # ─────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        """建構所有 UI 元件。"""
        self._build_header()
        self._build_control_row()
        self._build_table_view()
        self._build_statusbar()

    def _build_header(self):
        """頂部標題列。"""
        header = tk.Frame(self, bg=_COLORS["bg_header"], padx=12, pady=8)
        header.pack(fill=tk.X)

        tk.Label(
            header,
            text="♠ 多桌 GTO 教練 主控台",
            font=("Segoe UI", 15, "bold"),
            bg=_COLORS["bg_header"],
            fg=_COLORS["accent"],
        ).pack(side=tk.LEFT)

        # 右側版本標籤
        tk.Label(
            header,
            text="N8 德扑 / TexasSolver",
            font=("Segoe UI", 9),
            bg=_COLORS["bg_header"],
            fg=_COLORS["text_dim"],
        ).pack(side=tk.RIGHT, padx=4)

        # 分隔線
        tk.Frame(self, bg=_COLORS["border"], height=1).pack(fill=tk.X)

    def _build_control_row(self):
        """控制列: Start / Stop 按鈕 + 設定欄位。"""
        ctrl = tk.Frame(self, bg=_COLORS["bg_card"], padx=10, pady=8)
        ctrl.pack(fill=tk.X)

        # ── Start 按鈕 ──
        self.btn_start = tk.Button(
            ctrl,
            text="▶  啟動",
            font=("Segoe UI", 11, "bold"),
            bg=_COLORS["success"],
            fg="white",
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
            command=self._on_start,
        )
        self.btn_start.pack(side=tk.LEFT, padx=(0, 6))

        # ── Stop 按鈕 ──
        self.btn_stop = tk.Button(
            ctrl,
            text="■  停止",
            font=("Segoe UI", 11, "bold"),
            bg=_COLORS["danger"],
            fg="white",
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
            command=self._on_stop,
            state=tk.DISABLED,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 20))

        # ── title 關鍵字 ──
        tk.Label(
            ctrl,
            text="視窗關鍵字:",
            font=("Segoe UI", 10),
            bg=_COLORS["bg_card"],
            fg=_COLORS["text"],
        ).pack(side=tk.LEFT)

        self.var_title_key = tk.StringVar(value="德扑")
        tk.Entry(
            ctrl,
            textvariable=self.var_title_key,
            font=("Segoe UI", 10),
            width=10,
            bg=_COLORS["bg"],
            fg=_COLORS["text"],
            insertbackground=_COLORS["text"],
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=(4, 20))

        # ── 迭代數 ──
        tk.Label(
            ctrl,
            text="迭代數:",
            font=("Segoe UI", 10),
            bg=_COLORS["bg_card"],
            fg=_COLORS["text"],
        ).pack(side=tk.LEFT)

        self.var_iterations = tk.IntVar(value=15)
        tk.Spinbox(
            ctrl,
            from_=1,
            to=500,
            textvariable=self.var_iterations,
            font=("Segoe UI", 10),
            width=6,
            bg=_COLORS["bg"],
            fg=_COLORS["text"],
            relief=tk.FLAT,
            buttonbackground=_COLORS["bg_card"],
        ).pack(side=tk.LEFT, padx=(4, 0))

        # 分隔線
        tk.Frame(self, bg=_COLORS["border"], height=1).pack(fill=tk.X)

    def _build_table_view(self):
        """Treeview 牌桌清單。"""
        frame = tk.Frame(self, bg=_COLORS["bg"])
        frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # 設定 ttk 樣式(深色主題)
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure(
            "Dashboard.Treeview",
            background=_COLORS["bg_card"],
            fieldbackground=_COLORS["bg_card"],
            foreground=_COLORS["text"],
            rowheight=26,
            font=("Segoe UI", 10),
            bordercolor=_COLORS["border"],
            relief=tk.FLAT,
        )
        style.configure(
            "Dashboard.Treeview.Heading",
            background=_COLORS["bg_header"],
            foreground=_COLORS["accent"],
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
        )
        style.map(
            "Dashboard.Treeview",
            background=[("selected", _COLORS["accent"])],
            foreground=[("selected", "white")],
        )

        # 建立 Treeview
        col_ids = [c[0] for c in self._COLUMNS]
        self.tree = ttk.Treeview(
            frame,
            columns=col_ids,
            show="headings",
            style="Dashboard.Treeview",
            selectmode="browse",
        )

        for col_id, col_title, col_width in self._COLUMNS:
            self.tree.heading(col_id, text=col_title)
            self.tree.column(col_id, width=col_width, minwidth=50, anchor=tk.W)

        # 捲軸
        vsb = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(fill=tk.BOTH, expand=True)

        # 內部: 各桌 row_id 對映 dict
        self._row_ids: dict = {}   # key(str) -> treeview iid

    def _build_statusbar(self):
        """底部狀態列:桌數 / solver 路徑 / 運行中指示。"""
        tk.Frame(self, bg=_COLORS["border"], height=1).pack(fill=tk.X)

        bar = tk.Frame(self, bg=_COLORS["bg_header"], padx=10, pady=4)
        bar.pack(fill=tk.X, side=tk.BOTTOM)

        # 桌數
        self.lbl_table_count = tk.Label(
            bar,
            text="桌數: 0",
            font=("Segoe UI", 9),
            bg=_COLORS["bg_header"],
            fg=_COLORS["text_dim"],
        )
        self.lbl_table_count.pack(side=tk.LEFT, padx=(0, 20))

        # solver 路徑
        solver_short = (self.solver_exe[:50] + "…") if len(self.solver_exe) > 52 else self.solver_exe
        self.lbl_solver_path = tk.Label(
            bar,
            text=f"Solver: {solver_short}",
            font=("Segoe UI", 9),
            bg=_COLORS["bg_header"],
            fg=_COLORS["text_dim"],
        )
        self.lbl_solver_path.pack(side=tk.LEFT, padx=(0, 20))

        # 運行狀態
        self.lbl_running = tk.Label(
            bar,
            text="● 未啟動",
            font=("Segoe UI", 9, "bold"),
            bg=_COLORS["bg_header"],
            fg=_COLORS["text_dim"],
        )
        self.lbl_running.pack(side=tk.RIGHT)

    # ─────────────────────────────────────────────────────────────────────────
    # 控制按鈕事件
    # ─────────────────────────────────────────────────────────────────────────

    def _on_start(self):
        """Start 按鈕:建立 MultiTableCoach 並在 daemon 執行緒啟動。"""
        if self._running:
            return

        title_key = self.var_title_key.get().strip() or "德扑"
        max_iter = int(self.var_iterations.get())

        try:
            # 延遲匯入，避免在無顯示環境 import 時因其他依賴崩潰
            from capture.multi_table import MultiTableCoach

            self._coach = MultiTableCoach(
                self.solver_exe,
                template_dir=self.template_dir,
                title_key=title_key,
                solver_opts={"max_iteration": max_iter},
                on_result=self._on_result,
            )
        except Exception as exc:
            logger.error(f"建立 MultiTableCoach 失敗: {exc}", exc_info=True)
            messagebox.showerror("啟動失敗", f"無法建立 MultiTableCoach:\n{exc}")
            return

        self._running = True

        # daemon=True：主視窗關閉時執行緒自動結束
        self._coach_thread = threading.Thread(
            target=self._coach_run_wrapper,
            name="MultiTableCoach",
            daemon=True,
        )
        self._coach_thread.start()

        logger.info(f"MultiTableCoach 已啟動 (關鍵字='{title_key}', 迭代={max_iter})")
        self._refresh_status()

    def _coach_run_wrapper(self):
        """包裝 coach.run()，捕捉例外以防執行緒靜默崩潰。"""
        try:
            self._coach.run()
        except Exception as exc:
            logger.error(f"MultiTableCoach 執行緒異常: {exc}", exc_info=True)
        finally:
            # 確保 UI 狀態同步更新
            self._running = False
            self.after(0, self._refresh_status)

    def _on_stop(self):
        """Stop 按鈕:通知 coach 停止並等待執行緒結束。"""
        if not self._running or self._coach is None:
            return

        logger.info("停止 MultiTableCoach...")
        self._coach.stop()

        # 非阻塞 join：在背景等待，完成後再更新 UI
        def _wait_and_refresh():
            if self._coach_thread is not None:
                self._coach_thread.join(timeout=5.0)
            self._running = False
            self._coach = None
            self._coach_thread = None
            # 回到主執行緒更新 UI
            self.after(0, self._refresh_status)

        threading.Thread(target=_wait_and_refresh, daemon=True).start()

    # ─────────────────────────────────────────────────────────────────────────
    # MultiTableCoach 回呼
    # ─────────────────────────────────────────────────────────────────────────

    def _on_result(self, session, state: dict, result):
        """
        MultiTableCoach 的 on_result 回呼(在 coach 執行緒中被呼叫)。

        參數:
          session : TableSession — 觸發結果的牌桌 session
          state   : GameState dict
          result  : SolverResult(.success, .strategy, .error)

        所有 UI 更新透過 self.after(0, ...) 排程到主執行緒。
        """
        key = session.window.title

        # 準備更新資料(在非 UI 執行緒計算好，避免 UI 執行緒阻塞)
        row_data = self._build_row_data(key, state, result)

        # 排程到主執行緒更新 Treeview
        self.after(0, self._update_row, key, row_data)

        # 若有外部 HUD 管理器，於主執行緒建立/定位該桌浮動 HUD 並更新
        if self.hud_manager is not None:
            strategy = result.strategy if result.success and result.strategy else {}
            try:
                rect = session.window.rect
            except Exception:
                rect = None
            self.after(0, self._hud_sync, key, rect, state, strategy)

    def _hud_sync(self, key, rect, state, strategy):
        """在主執行緒建立/定位該桌浮動 HUD 並更新(由 _on_result 排程)。"""
        if self.hud_manager is None:
            return
        try:
            if rect is not None:
                self.hud_manager.ensure(key, rect)
            self.hud_manager.update(key, state, strategy)
        except Exception as exc:
            logger.warning(f"HUD 同步失敗: {exc}")

    @staticmethod
    def _build_row_data(key: str, state: dict, result) -> dict:
        """
        從 state / result 提取 Treeview 所需的顯示文字。
        此方法在非 UI 執行緒執行，不可操作 tkinter 元件。
        """
        # 街道
        street = state.get("street", "") if state else ""

        # 手牌
        hero_cards = state.get("hero_cards", []) if state else []
        hand_str = " ".join(c for c in hero_cards if c) if hero_cards else "--"

        # 公牌
        board = state.get("board", []) if state else []
        board_str = " ".join(c for c in board if c) if board else "--"

        # 底池
        pot = state.get("pot", 0.0) if state else 0.0
        pot_str = f"{pot:.1f}" if pot else "--"

        # GTO 建議: 取 frequency 最大的 action 的 display
        suggest_str = "--"
        status_str = "等待"
        if result is not None:
            if result.success and result.strategy:
                actions = result.strategy.get("actions", [])
                if actions:
                    top_action = max(actions, key=lambda a: a.get("frequency", 0), default=None)
                    if top_action:
                        freq_pct = top_action.get("frequency", 0) * 100
                        suggest_str = f"{top_action.get('display', '')} ({freq_pct:.0f}%)"
                status_str = "完成"
            else:
                err = getattr(result, "error", None) or "求解失敗"
                suggest_str = f"⚠ {err}"
                status_str = "錯誤"

        return {
            "window":  key,
            "street":  street,
            "hand":    hand_str,
            "board":   board_str,
            "pot":     pot_str,
            "suggest": suggest_str,
            "status":  status_str,
        }

    def _update_row(self, key: str, row_data: dict):
        """
        在主執行緒更新或新增 Treeview 中對應桌的列。
        由 self.after(0, ...) 排程呼叫。
        """
        values = tuple(row_data[c] for c, _, _ in self._COLUMNS)

        if key in self._row_ids:
            iid = self._row_ids[key]
            self.tree.item(iid, values=values)
        else:
            # 新牌桌:插入新列
            iid = self.tree.insert("", tk.END, values=values)
            self._row_ids[key] = iid

        # 同步更新狀態列桌數
        self.lbl_table_count.config(text=f"桌數: {len(self._row_ids)}")

    def _remove_row(self, key: str):
        """移除已關閉牌桌的列(在主執行緒呼叫)。"""
        if key in self._row_ids:
            iid = self._row_ids.pop(key)
            self.tree.delete(iid)
            self.lbl_table_count.config(text=f"桌數: {len(self._row_ids)}")

    # ─────────────────────────────────────────────────────────────────────────
    # 狀態列更新
    # ─────────────────────────────────────────────────────────────────────────

    def _refresh_status(self):
        """依 self._running 更新按鈕狀態與狀態列文字。"""
        if self._running:
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self.lbl_running.config(text="● 運行中", fg=_COLORS["success"])
        else:
            self.btn_start.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)
            self.lbl_running.config(text="● 未啟動", fg=_COLORS["text_dim"])
            # 清空 Treeview(避免顯示過期桌)
            self._clear_rows()

    def _clear_rows(self):
        """清除 Treeview 所有列。"""
        for iid in list(self._row_ids.values()):
            try:
                self.tree.delete(iid)
            except tk.TclError:
                pass
        self._row_ids.clear()
        self.lbl_table_count.config(text="桌數: 0")

    # ─────────────────────────────────────────────────────────────────────────
    # 視窗關閉
    # ─────────────────────────────────────────────────────────────────────────

    def _on_close(self):
        """主視窗關閉時安全停止 coach，再銷毀視窗。"""
        if self._running and self._coach is not None:
            self._coach.stop()
            # 短暫等待執行緒(最多 2 秒)，避免 solver 進程殭屍
            if self._coach_thread is not None:
                self._coach_thread.join(timeout=2.0)
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# 便捷啟動函式
# ─────────────────────────────────────────────────────────────────────────────

def launch(solver_exe: str, template_dir: Optional[str] = None) -> None:
    """
    建立 ControlPanel 並進入 mainloop。
    為整合者提供的單一入口函式。

    參數:
      solver_exe   : TexasSolver 執行檔路徑
      template_dir : 牌張模板目錄(可選)
    """
    panel = ControlPanel(solver_exe=solver_exe, template_dir=template_dir)
    logger.info("ControlPanel 啟動")
    panel.mainloop()
