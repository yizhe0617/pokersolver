"""
hud/multi_hud.py
每桌浮動 HUD 管理模組

設計目標：
  tkinter 只允許一個 tk.Tk root，因此多桌 HUD 使用
  「單一隱藏 root + 每桌一個 tk.Toplevel」架構。

執行緒安全：
  MultiTableCoach 的 on_result 回呼在背景 solver 執行緒中觸發，
  而 tkinter 僅能在主執行緒操作 UI。
  所有 UI 變更皆透過 self.root.after(0, lambda: ...) 排程到主執行緒，
  確保不會發生跨執行緒 UI 競態。

整合方式：
    manager = MultiHudManager()               # 建立隱藏 root
    coach = MultiTableCoach(solver_exe, on_result=manager.make_on_result())
    import threading
    t = threading.Thread(target=coach.run, daemon=True)
    t.start()
    manager.start()                           # 阻塞：進入 tkinter 主迴圈
"""

import tkinter as tk
from tkinter import font as tkfont
from typing import Dict, Optional, Tuple, Callable
import threading
import logging

from utils.logger import logger


# ────────────────────────────────────────
# 顏色主題（與 overlay.py 一致）
# ────────────────────────────────────────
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
    "bar_bg":      "#21262d",
}

_ACTION_COLOR = {
    "fold":  "#f85149",
    "call":  "#3fb950",
    "check": "#8b949e",
    "raise": "#58a6ff",
    "bet":   "#a371f7",
    "allin": "#ff7b72",
}

# HUD 視窗寬度（像素）
_HUD_WIDTH  = 320
# HUD 視窗高度（像素），依內容動態調整，此為初始高度
_HUD_HEIGHT = 260
# HUD 相對於牌桌視窗右上角的水平偏移（避免遮住牌桌）
_HUD_X_OFFSET = 4
# HUD 相對於牌桌視窗頂端的垂直偏移
_HUD_Y_OFFSET = 0


class _HudEntry:
    """
    單張牌桌 HUD 的內部資料結構。
    封裝一個 tk.Toplevel 視窗及其所有子 Label 元件。
    不對外直接暴露；由 MultiHudManager 管理其生命週期。
    """

    def __init__(self, toplevel: tk.Toplevel):
        self.win = toplevel          # tk.Toplevel 實例
        # 下列屬性在 _build_ui() 中賦值
        self.lbl_title:    Optional[tk.Label] = None
        self.lbl_status:   Optional[tk.Label] = None
        self.lbl_hand:     Optional[tk.Label] = None
        self.lbl_board:    Optional[tk.Label] = None
        self.lbl_pot:      Optional[tk.Label] = None
        self.lbl_action:   Optional[tk.Label] = None
        self.bars_frame:   Optional[tk.Frame] = None
        self.lbl_ev:       Optional[tk.Label] = None
        # 動態建立的頻率條 widget（每次更新策略時重建）
        self._bar_widgets: list = []

    def destroy(self):
        """銷毀 Toplevel 視窗及所有子元件。"""
        try:
            self.win.destroy()
        except tk.TclError:
            pass  # 已被銷毀則靜默忽略


def _build_ui(entry: _HudEntry) -> None:
    """
    在給定的 _HudEntry.win（tk.Toplevel）內建構 HUD UI 元件。
    此函式只在主執行緒中呼叫（由 ensure() 或 after() 排程）。
    """
    C = _COLORS
    win = entry.win
    fs = 11  # 基礎字體大小

    font_title  = tkfont.Font(family="Segoe UI", size=fs,   weight="bold")
    font_body   = tkfont.Font(family="Segoe UI", size=fs)
    font_small  = tkfont.Font(family="Segoe UI", size=fs-1)
    font_action = tkfont.Font(family="Segoe UI", size=fs+1, weight="bold")

    # ── 標題列 ──────────────────────────────
    header = tk.Frame(win, bg=C["bg_header"], padx=6, pady=4)
    header.pack(fill=tk.X)

    entry.lbl_title = tk.Label(
        header, text="♠ GTO Advisor", font=font_title,
        bg=C["bg_header"], fg=C["accent"]
    )
    entry.lbl_title.pack(side=tk.LEFT)

    entry.lbl_status = tk.Label(
        header, text="●", font=font_small,
        bg=C["bg_header"], fg=C["text_dim"]
    )
    entry.lbl_status.pack(side=tk.RIGHT)

    # 拖曳支援：抓住標題列可移動 Toplevel
    def _on_click(event):
        win._drag_x = event.x_root - win.winfo_x()
        win._drag_y = event.y_root - win.winfo_y()

    def _on_drag(event):
        x = event.x_root - win._drag_x
        y = event.y_root - win._drag_y
        win.geometry(f"+{x}+{y}")

    header.bind("<Button-1>", _on_click)
    header.bind("<B1-Motion>", _on_drag)

    # ── 分隔線 ──────────────────────────────
    tk.Frame(win, bg=C["border"], height=1).pack(fill=tk.X)

    # ── 手牌資訊區 ──────────────────────────
    info = tk.Frame(win, bg=C["bg_card"], padx=6, pady=5)
    info.pack(fill=tk.X)

    entry.lbl_hand = tk.Label(
        info, text="手牌: --  位置: --",
        font=font_body, bg=C["bg_card"], fg=C["text"]
    )
    entry.lbl_hand.pack(anchor=tk.W)

    entry.lbl_board = tk.Label(
        info, text="公牌: --",
        font=font_body, bg=C["bg_card"], fg=C["text_dim"]
    )
    entry.lbl_board.pack(anchor=tk.W)

    entry.lbl_pot = tk.Label(
        info, text="底池: --  有效籌碼: --",
        font=font_small, bg=C["bg_card"], fg=C["text_dim"]
    )
    entry.lbl_pot.pack(anchor=tk.W)

    # ── 分隔線 ──────────────────────────────
    tk.Frame(win, bg=C["border"], height=1).pack(fill=tk.X)

    # ── 建議行動區 ──────────────────────────
    suggest = tk.Frame(win, bg=C["bg"], padx=6, pady=5)
    suggest.pack(fill=tk.X)

    tk.Label(
        suggest, text="建議行動", font=font_small,
        bg=C["bg"], fg=C["text_dim"]
    ).pack(anchor=tk.W)

    entry.lbl_action = tk.Label(
        suggest, text="等待牌局...",
        font=font_action, bg=C["bg"], fg=C["text_dim"]
    )
    entry.lbl_action.pack(anchor=tk.W, pady=(0, 3))

    # ── 頻率條區域 ──────────────────────────
    entry.bars_frame = tk.Frame(win, bg=C["bg"], padx=6, pady=2)
    entry.bars_frame.pack(fill=tk.X)

    # ── 分隔線 ──────────────────────────────
    tk.Frame(win, bg=C["border"], height=1).pack(fill=tk.X)

    # ── 底部統計列 ──────────────────────────
    stats = tk.Frame(win, bg=C["bg_card"], padx=6, pady=4)
    stats.pack(fill=tk.X)

    entry.lbl_ev = tk.Label(
        stats, text="EV: --",
        font=font_small, bg=C["bg_card"], fg=C["text_dim"]
    )
    entry.lbl_ev.pack(side=tk.RIGHT)


class MultiHudManager:
    """
    多桌浮動 HUD 管理器。

    架構說明：
      - 只建立一個隱藏的 tk.Tk root（tkinter 限制：僅允許一個 root）。
      - 每張牌桌建立一個 tk.Toplevel 疊加視窗。
      - 所有 UI 操作須在主執行緒中執行。
      - 從背景執行緒呼叫 update()/remove() 時，皆透過 root.after(0, ...) 排程。

    用法（整合 MultiTableCoach）：
        manager = MultiHudManager()
        coach   = MultiTableCoach(solver_exe, on_result=manager.make_on_result())
        import threading
        threading.Thread(target=coach.run, daemon=True).start()
        manager.start()   # 阻塞，進入 tkinter 主迴圈

    外部迴圈用法（不阻塞）：
        manager = MultiHudManager()
        # ... 在迴圈中定期呼叫 ...
        manager.pump()   # 處理一次 tkinter 事件
    """

    def __init__(self, root: Optional[tk.Tk] = None):
        """
        初始化 MultiHudManager。

        Parameters
        ----------
        root : tk.Tk, optional
            傳入既有的 tk.Tk 實例（例如與 PokerHUD 共用）。
            若為 None，則自動建立一個新的隱藏 tk.Tk root。
            注意：程序中只能有一個 tk.Tk root。
        """
        if root is not None:
            # 接收外部 root，不自行建立（避免第二個 tk.Tk）
            self.root = root
            self._owns_root = False
        else:
            # 建立隱藏 root；無顯示環境下此 root 不顯示任何視窗
            self.root = tk.Tk()
            self.root.withdraw()          # 隱藏 root 視窗本身
            self.root.title("HUDManager") # 僅作識別用
            self._owns_root = True

        # key -> _HudEntry；key 由 MultiTableCoach 提供（通常為 "title@x,y"）
        self.huds: Dict[str, _HudEntry] = {}

        # 執行緒鎖：保護 self.huds 字典的讀寫
        # （tk 操作仍必須在主執行緒，但字典本身可能在多執行緒中存取）
        self._lock = threading.Lock()

        logger.debug("MultiHudManager 初始化完成（owns_root=%s）", self._owns_root)

    # ──────────────────────────────────────
    # 內部：建立 Toplevel
    # ──────────────────────────────────────

    def _create_toplevel(self, key: str, window_rect: Tuple[int, int, int, int]) -> _HudEntry:
        """
        在主執行緒中建立一個新的 Toplevel HUD 視窗。

        Parameters
        ----------
        key         : 牌桌識別鍵
        window_rect : (left, top, width, height) 牌桌視窗的螢幕位置
        """
        left, top, width, height = window_rect
        # HUD 定位在牌桌視窗右上角旁
        hud_x = left + width + _HUD_X_OFFSET
        hud_y = top  + _HUD_Y_OFFSET

        win = tk.Toplevel(self.root)
        win.title(f"HUD:{key[:20]}")
        win.configure(bg=_COLORS["bg"])
        win.overrideredirect(True)            # 無邊框（覆蓋式視窗）
        win.attributes("-topmost",  True)     # 永遠置頂
        win.attributes("-alpha",    0.9)      # 深色半透明
        win.resizable(False, False)
        win.geometry(f"{_HUD_WIDTH}x{_HUD_HEIGHT}+{hud_x}+{hud_y}")

        # 拖曳初始化屬性
        win._drag_x = 0
        win._drag_y = 0

        entry = _HudEntry(win)
        _build_ui(entry)

        logger.info("建立 HUD 視窗 [%s] 於 (%d, %d)", key[:30], hud_x, hud_y)
        return entry

    # ──────────────────────────────────────
    # 公開介面
    # ──────────────────────────────────────

    def ensure(self, key: str, window_rect: Tuple[int, int, int, int]) -> "_HudEntry":
        """
        取得或建立指定牌桌的 HUD Toplevel 視窗。

        若該 key 已有 HUD，直接回傳；否則建立新的。
        此方法只能在主執行緒呼叫（tkinter 要求）。

        Parameters
        ----------
        key         : 牌桌識別鍵（與 MultiTableCoach 的 session key 一致）
        window_rect : (left, top, width, height) 牌桌視窗位置

        Returns
        -------
        _HudEntry 物件（內含 Toplevel 及各 Label）
        """
        with self._lock:
            if key not in self.huds:
                entry = self._create_toplevel(key, window_rect)
                self.huds[key] = entry
            return self.huds[key]

    def update(self, key: str, state: dict, strategy: Optional[dict]) -> None:
        """
        更新指定牌桌 HUD 的顯示內容。

        執行緒安全：可從任何執行緒呼叫；UI 變更透過 after(0) 排程到主執行緒。

        Parameters
        ----------
        key      : 牌桌識別鍵
        state    : GameState dict（欄位：hero_cards, board, pot, effective_stack 等）
        strategy : SolverResult.strategy dict（含 actions 清單）；
                   傳入 None 表示計算中，顯示「計算中…」。
        """
        # 在背景執行緒呼叫時，排程到主執行緒執行
        self.root.after(0, lambda: self._do_update(key, state, strategy))

    def _do_update(self, key: str, state: dict, strategy: Optional[dict]) -> None:
        """
        實際執行 HUD 更新（在主執行緒中）。
        若 key 不存在於 self.huds，代表 ensure() 尚未呼叫，記錄警告並略過。
        """
        with self._lock:
            entry = self.huds.get(key)
        if entry is None:
            logger.warning("update() 呼叫時 key=%s 尚無對應 HUD，略過", key[:30])
            return

        C = _COLORS

        # ── 手牌資訊更新 ─────────────────────
        hero_cards: list = state.get("hero_cards") or []
        board:      list = state.get("board")      or []
        pot:        float = float(state.get("pot", 0.0))
        eff_stack:  float = float(state.get("effective_stack", 0.0))
        hero_role:  str   = state.get("hero_role", "")

        # 位置名稱優先顯示（若有），fallback 到 hero_role；低信心標「?」(誠實)
        position:   str   = state.get("position", "")
        pos_label        = position if position else (hero_role or "--")
        if state.get("pos_confidence") == "low":
            pos_label += "?"

        # 對手數（YOLO 卡背偵測;None=未偵測）
        n_opp = state.get("n_opponents")
        opp_str = f"  對手:{n_opp}" if n_opp is not None else ""

        # 手牌字串（無花色符號轉換，保持原始格式如 'As','Kh'）
        hand_str = " ".join(hero_cards) if hero_cards else "--"
        entry.lbl_hand.config(text=f"手牌: {hand_str}  位置: {pos_label}{opp_str}")

        # 公牌字串
        board_str = " ".join(c for c in board if c) if board else "preflop"
        entry.lbl_board.config(text=f"公牌: {board_str}")

        # 底池/有效籌碼（加括號標示資料來源：[OCR] / [預設]）
        pot_source: str = state.get("pot_source", "default")
        src_tag         = "[OCR]" if pot_source == "ocr" else "[預設]"
        entry.lbl_pot.config(text=f"底池: {pot:.1f} {src_tag}  籌碼: {eff_stack:.0f}")

        # ── 策略更新 ─────────────────────────
        if strategy is None:
            # 計算中：顯示占位文字，狀態燈變橙色
            entry.lbl_action.config(text="計算中…", fg=C["text_dim"])
            entry.lbl_status.config(fg="#f0a500")
            entry.lbl_ev.config(text="EV: --", fg=C["text_dim"])
            self._clear_bars(entry)
        else:
            actions = sorted(
                strategy.get("actions", []),
                key=lambda a: a.get("frequency", 0.0),
                reverse=True
            )

            if actions:
                top        = actions[0]
                top_action = top.get("action", "unknown")
                top_freq   = top.get("frequency", 0.0) * 100
                top_disp   = top.get("display", top_action)
                color      = _ACTION_COLOR.get(top_action, C["accent"])
                entry.lbl_action.config(
                    text=f"{top_disp}  ({top_freq:.0f}%)",
                    fg=color
                )
                entry.lbl_status.config(fg=C["success"])
            else:
                entry.lbl_action.config(text="無行動資訊", fg=C["text_dim"])
                entry.lbl_status.config(fg=C["text_dim"])

            # 重建頻率條
            self._rebuild_bars(entry, actions)

            # EV 更新
            ev = strategy.get("ev")
            if ev is not None:
                ev_color = C["success"] if ev >= 0 else C["danger"]
                entry.lbl_ev.config(text=f"EV: {ev:+.2f}", fg=ev_color)
            else:
                entry.lbl_ev.config(text="EV: --", fg=C["text_dim"])

    def _clear_bars(self, entry: _HudEntry) -> None:
        """清除頻率條（在主執行緒中）。"""
        for w in entry._bar_widgets:
            try:
                w.destroy()
            except tk.TclError:
                pass
        entry._bar_widgets.clear()

    def _rebuild_bars(self, entry: _HudEntry, actions: list) -> None:
        """
        重建行動頻率條（在主執行緒中）。

        每次更新策略時先清除舊有元件，再依新的 actions 清單建立。
        """
        self._clear_bars(entry)
        C    = _COLORS
        barw = _HUD_WIDTH - 60  # 頻率條可用寬度

        for act in actions:
            freq = act.get("frequency", 0.0)
            if freq < 0.01:
                continue  # 頻率過低（<1%）不顯示

            action_type = act.get("action", "")
            display     = act.get("display", action_type)
            bar_color   = _ACTION_COLOR.get(action_type, C["accent"])

            row = tk.Frame(entry.bars_frame, bg=C["bg"])
            row.pack(fill=tk.X, pady=1)
            entry._bar_widgets.append(row)

            # 行動名稱 Label
            lbl = tk.Label(
                row, text=display,
                font=tkfont.Font(family="Segoe UI", size=9),
                bg=C["bg"], fg=C["text"], width=16, anchor=tk.W
            )
            lbl.pack(side=tk.LEFT)
            entry._bar_widgets.append(lbl)

            # 背景條
            bar_bg = tk.Frame(row, bg=C["bar_bg"], height=10, width=barw)
            bar_bg.pack(side=tk.LEFT, padx=3)
            bar_bg.pack_propagate(False)
            entry._bar_widgets.append(bar_bg)

            # 填充條
            fill_w = max(2, int(barw * freq))
            bar_fill = tk.Frame(bar_bg, bg=bar_color, height=10, width=fill_w)
            bar_fill.place(x=0, y=0)
            entry._bar_widgets.append(bar_fill)

            # 百分比文字
            pct = tk.Label(
                row, text=f"{freq*100:.0f}%",
                font=tkfont.Font(family="Segoe UI", size=9),
                bg=C["bg"], fg=bar_color, width=5
            )
            pct.pack(side=tk.LEFT)
            entry._bar_widgets.append(pct)

    def remove(self, key: str) -> None:
        """
        銷毀指定牌桌的 HUD 視窗。

        執行緒安全：可從任何執行緒呼叫；銷毀操作透過 after(0) 排程。

        Parameters
        ----------
        key : 牌桌識別鍵
        """
        self.root.after(0, lambda: self._do_remove(key))

    def _do_remove(self, key: str) -> None:
        """實際執行 HUD 銷毀（在主執行緒中）。"""
        with self._lock:
            entry = self.huds.pop(key, None)
        if entry is not None:
            entry.destroy()
            logger.info("銷毀 HUD 視窗 [%s]", key[:30])

    def pump(self) -> None:
        """
        處理一次 tkinter 事件佇列。

        供外部非阻塞主迴圈呼叫；每次輪詢後呼叫一次，
        確保 after() 排程的 UI 更新能被執行。
        """
        try:
            self.root.update()
        except tk.TclError as exc:
            # root 已被銷毀（程式結束流程中）
            logger.debug("pump() TclError（可能是程式結束）: %s", exc)

    def start(self) -> None:
        """
        啟動 tkinter 主事件迴圈（阻塞）。

        整合模式下，在主執行緒呼叫此方法；背景執行緒執行 MultiTableCoach.run()。
        若 root 由外部傳入（_owns_root=False），則由外部負責 mainloop，此處為 no-op。
        """
        if self._owns_root:
            logger.info("MultiHudManager 進入 tkinter 主迴圈")
            self.root.mainloop()
        else:
            logger.debug("MultiHudManager.start() 略過：root 由外部管理")

    def mainloop(self) -> None:
        """start() 的別名，方便使用。"""
        self.start()

    # ──────────────────────────────────────
    # 整合輔助：生成 on_result 回呼
    # ──────────────────────────────────────

    def make_on_result(self) -> Callable:
        """
        生成適合傳給 MultiTableCoach(on_result=...) 的回呼函式。

        回呼簽名：on_result(session, state: dict, result)
        其中 result.success(bool), result.strategy(dict), result.error。
        執行緒安全：此回呼在 solver 背景執行緒中觸發，
        內部透過 after(0) 排程 UI 更新到主執行緒。

        用法：
            manager = MultiHudManager()
            coach   = MultiTableCoach(solver_exe, on_result=manager.make_on_result())
        """
        manager = self  # 閉包參照

        def _on_result(session, state: dict, result) -> None:
            """
            MultiTableCoach 的 on_result 回呼。
            在 solver 背景執行緒中被呼叫。

            Parameters
            ----------
            session : TableSession（含 .window: TableWindow）
            state   : GameState dict
            result  : SolverResult（含 .success, .strategy, .error）
            """
            try:
                # 取得牌桌視窗 rect，供 ensure() 定位 HUD
                win   = session.window
                rect  = (win.left, win.top, win.width, win.height)
                # key 與 MultiTableCoach._key() 一致
                key   = f"{win.title}@{win.left},{win.top}"

                # ensure() 在主執行緒才能呼叫（建立 Toplevel）
                # 透過 after(0) 排程：先 ensure，再 update
                def _main_thread_update():
                    manager.ensure(key, rect)
                    if result.success and result.strategy:
                        manager._do_update(key, state, result.strategy)
                    elif not result.success:
                        # 求解失敗：顯示錯誤訊息於 lbl_action
                        with manager._lock:
                            entry = manager.huds.get(key)
                        if entry is not None:
                            err = getattr(result, "error", "求解失敗")
                            entry.lbl_action.config(
                                text=f"⚠ {err}", fg=_COLORS["warning"]
                            )
                            entry.lbl_status.config(fg=_COLORS["warning"])
                    else:
                        # 成功但無策略：計算中狀態
                        manager._do_update(key, state, None)

                manager.root.after(0, _main_thread_update)

            except Exception as exc:
                logger.error("make_on_result 回呼發生例外: %s", exc, exc_info=True)

        return _on_result

    def close(self) -> None:
        """
        銷毀所有 HUD 視窗，並（若擁有 root）銷毀 root。
        適合程式結束時呼叫。
        """
        def _do_close():
            keys = list(self.huds.keys())
            for k in keys:
                self._do_remove(k)
            if self._owns_root:
                try:
                    self.root.destroy()
                except tk.TclError:
                    pass
        self.root.after(0, _do_close)
