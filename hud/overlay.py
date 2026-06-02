"""
hud/overlay.py
HUD 透明疊加視窗 — 使用 tkinter 實作永遠置頂的透明視窗

特點：
- 可設定透明度
- 永遠置頂（topmost）
- 可拖曳移動
- 不干擾底層視窗操作（Windows 需要設定 WS_EX_TRANSPARENT 才能做到點擊穿透，
  這裡提供一個「最小化互動」的設計：雙擊隱藏/顯示）
"""

import tkinter as tk
from tkinter import font as tkfont
from typing import Optional, Dict
import threading

from utils.logger import logger


class PokerHUD(tk.Tk):
    """
    撲克策略建議 HUD 主視窗
    在主執行緒中運行（tkinter 要求）
    """

    # 顏色主題
    COLORS = {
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
        "bar_fold":    "#f85149",
        "bar_call":    "#3fb950",
        "bar_raise":   "#58a6ff",
        "bar_bet":     "#a371f7",
        "bar_check":   "#8b949e",
    }

    ACTION_COLOR = {
        "fold":  "#f85149",
        "call":  "#3fb950",
        "check": "#8b949e",
        "raise": "#58a6ff",
        "bet":   "#a371f7",
        "allin": "#ff7b72",
    }

    def __init__(self, config: dict = None):
        super().__init__()
        self.cfg = config or {}
        self._dragging = False
        self._drag_x = 0
        self._drag_y = 0

        self._build_window()
        self._build_ui()
        self._show_idle()

    # ──────────────────────────────
    # 視窗設定
    # ──────────────────────────────

    def _build_window(self):
        """設定視窗屬性"""
        self.title("Poker GTO Advisor")
        self.configure(bg=self.COLORS["bg"])
        self.overrideredirect(True)   # 無邊框
        self.attributes("-topmost", True)
        opacity = self.cfg.get("opacity", 0.92)
        self.attributes("-alpha", opacity)
        self.resizable(False, False)

        # 初始位置
        hud_pos = self.cfg.get("position", "topright")
        self._set_initial_position(hud_pos)

        # 拖曳支援
        self.bind("<Button-1>", self._on_click)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<Double-Button-1>", self._toggle_compact)

    def _set_initial_position(self, position: str):
        """設定初始位置"""
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w, h = 320, 280

        positions = {
            "topleft":     (10, 10),
            "topright":    (sw - w - 10, 10),
            "bottomleft":  (10, sh - h - 50),
            "bottomright": (sw - w - 10, sh - h - 50),
        }

        if position == "custom":
            x = self.cfg.get("custom_x", sw - w - 10)
            y = self.cfg.get("custom_y", 10)
        else:
            x, y = positions.get(position, (sw - w - 10, 10))

        self.geometry(f"{w}x{h}+{x}+{y}")

    # ──────────────────────────────
    # UI 建構
    # ──────────────────────────────

    def _build_ui(self):
        """建構 HUD UI 元件"""
        C = self.COLORS
        fs = self.cfg.get("font_size", 13)

        # 字體
        self.font_title  = tkfont.Font(family="Segoe UI", size=fs-1, weight="bold")
        self.font_body   = tkfont.Font(family="Segoe UI", size=fs-1)
        self.font_small  = tkfont.Font(family="Segoe UI", size=fs-2)
        self.font_action = tkfont.Font(family="Segoe UI", size=fs+1, weight="bold")
        self.font_cards  = tkfont.Font(family="Segoe UI", size=fs+2, weight="bold")

        # ── 標題列 ──
        header = tk.Frame(self, bg=C["bg_header"], padx=8, pady=5)
        header.pack(fill=tk.X)

        tk.Label(header, text="♠ GTO Advisor", font=self.font_title,
                 bg=C["bg_header"], fg=C["accent"]).pack(side=tk.LEFT)

        self.lbl_status = tk.Label(header, text="●", font=self.font_small,
                                    bg=C["bg_header"], fg=C["text_dim"])
        self.lbl_status.pack(side=tk.RIGHT)

        # 拖曳綁定到標題列
        header.bind("<Button-1>", self._on_click)
        header.bind("<B1-Motion>", self._on_drag)

        # 分隔線
        tk.Frame(self, bg=C["border"], height=1).pack(fill=tk.X)

        # ── 手牌資訊列 ──
        info_frame = tk.Frame(self, bg=C["bg_card"], padx=8, pady=6)
        info_frame.pack(fill=tk.X)

        self.lbl_hand = tk.Label(info_frame, text="手牌: --  位置: --",
                                  font=self.font_body, bg=C["bg_card"], fg=C["text"])
        self.lbl_hand.pack(anchor=tk.W)

        self.lbl_board = tk.Label(info_frame, text="公牌: --",
                                   font=self.font_body, bg=C["bg_card"], fg=C["text_dim"])
        self.lbl_board.pack(anchor=tk.W)

        self.lbl_pot = tk.Label(info_frame, text="底池: --  有效籌碼: --",
                                 font=self.font_small, bg=C["bg_card"], fg=C["text_dim"])
        self.lbl_pot.pack(anchor=tk.W)

        # 分隔線
        tk.Frame(self, bg=C["border"], height=1).pack(fill=tk.X)

        # ── 主建議區 ──
        suggest_frame = tk.Frame(self, bg=C["bg"], padx=8, pady=6)
        suggest_frame.pack(fill=tk.X)

        self.lbl_suggest_title = tk.Label(suggest_frame, text="建議行動",
                                           font=self.font_small, bg=C["bg"], fg=C["text_dim"])
        self.lbl_suggest_title.pack(anchor=tk.W)

        self.lbl_main_action = tk.Label(suggest_frame, text="等待分析...",
                                         font=self.font_action, bg=C["bg"], fg=C["accent"])
        self.lbl_main_action.pack(anchor=tk.W, pady=(0, 4))

        # ── 行動頻率列 ──
        self.bars_frame = tk.Frame(self, bg=C["bg"], padx=8, pady=2)
        self.bars_frame.pack(fill=tk.X)
        self._action_bar_widgets = []

        # ── 底部統計列 ──
        tk.Frame(self, bg=C["border"], height=1).pack(fill=tk.X)
        stats_frame = tk.Frame(self, bg=C["bg_card"], padx=8, pady=5)
        stats_frame.pack(fill=tk.X)

        self.lbl_equity = tk.Label(stats_frame, text="Equity: --",
                                    font=self.font_small, bg=C["bg_card"], fg=C["text_dim"])
        self.lbl_equity.pack(side=tk.LEFT)

        self.lbl_ev = tk.Label(stats_frame, text="EV: --",
                                font=self.font_small, bg=C["bg_card"], fg=C["text_dim"])
        self.lbl_ev.pack(side=tk.RIGHT)

        # 計算中 spinner
        self.lbl_computing = tk.Label(self, text="",
                                       font=self.font_small, bg=C["bg"], fg=C["text_dim"])
        self.lbl_computing.pack(pady=2)

    # ──────────────────────────────
    # 狀態更新（執行緒安全）
    # ──────────────────────────────

    def update_hand_info(self, hero_cards: list, position: str,
                          board: list, pot: float, eff_stack: float,
                          big_blind: float = 1.0):
        """更新手牌資訊（可從任何執行緒呼叫）"""
        def _update():
            C = self.COLORS
            # 手牌顯示
            from utils.poker_utils import hand_to_display, card_to_display, SUIT_SYMBOLS
            if hero_cards:
                hand_str = hand_to_display(hero_cards)
            else:
                hand_str = "--"
            self.lbl_hand.config(text=f"手牌: {hand_str}  位置: {position or '--'}")

            # 公牌顯示
            if board:
                board_str = " ".join(card_to_display(c) for c in board if c)
            else:
                board_str = "preflop"
            self.lbl_board.config(text=f"公牌: {board_str}")

            # 底池/籌碼
            pot_bb = pot / big_blind if big_blind > 0 else pot
            eff_bb = eff_stack / big_blind if big_blind > 0 else eff_stack
            self.lbl_pot.config(text=f"底池: {pot_bb:.1f}BB  有效籌碼: {eff_bb:.0f}BB")

        self.after(0, _update)

    def show_computing(self, is_computing: bool = True):
        """顯示/隱藏計算中指示"""
        def _update():
            if is_computing:
                self.lbl_computing.config(text="⟳ 正在計算 GTO 策略...")
                self.lbl_main_action.config(text="計算中...", fg=self.COLORS["text_dim"])
                self.lbl_status.config(fg="#f0a500")
            else:
                self.lbl_computing.config(text="")
                self.lbl_status.config(fg=self.COLORS["success"])
        self.after(0, _update)

    def update_strategy(self, strategy: dict):
        """
        更新策略顯示
        strategy 格式:
        {
            "actions": [
                {"action": "fold", "frequency": 0.0, "display": "棄牌 (Fold)"},
                {"action": "call", "frequency": 0.35, "display": "跟注 (Call)"},
                {"action": "raise", "frequency": 0.65, "display": "加注 150 (Raise)", "size": 150},
            ],
            "ev": 1.2
        }
        """
        def _update():
            C = self.COLORS
            actions = sorted(
                strategy.get("actions", []),
                key=lambda a: a.get("frequency", 0),
                reverse=True
            )

            if not actions:
                return

            # 主建議（頻率最高的行動）
            top = actions[0]
            top_action = top.get("action", "unknown")
            top_freq = top.get("frequency", 0) * 100
            top_display = top.get("display", top_action)
            color = self.ACTION_COLOR.get(top_action, C["accent"])
            self.lbl_main_action.config(
                text=f"✅ {top_display}  ({top_freq:.0f}%)",
                fg=color
            )

            # 清除舊的頻率列
            for w in self._action_bar_widgets:
                w.destroy()
            self._action_bar_widgets.clear()

            # 繪製各行動頻率條
            bar_w = 280
            for act in actions:
                freq = act.get("frequency", 0)
                if freq < 0.01:
                    continue
                action_type = act.get("action", "")
                display = act.get("display", action_type)
                bar_color = self.ACTION_COLOR.get(action_type, C["accent"])

                row = tk.Frame(self.bars_frame, bg=C["bg"])
                row.pack(fill=tk.X, pady=1)
                self._action_bar_widgets.append(row)

                # 動作名稱
                tk.Label(row, text=display, font=self.font_small,
                         bg=C["bg"], fg=C["text"], width=18, anchor=tk.W
                         ).pack(side=tk.LEFT)

                # 頻率條背景
                bar_bg = tk.Frame(row, bg=C["bar_bg"], height=12, width=bar_w)
                bar_bg.pack(side=tk.LEFT, padx=4)
                bar_bg.pack_propagate(False)

                fill_w = max(4, int(bar_w * freq))
                bar_fill = tk.Frame(bar_bg, bg=bar_color, height=12, width=fill_w)
                bar_fill.place(x=0, y=0)
                self._action_bar_widgets.append(bar_bg)

                # 頻率百分比
                tk.Label(row, text=f"{freq*100:.0f}%", font=self.font_small,
                         bg=C["bg"], fg=bar_color, width=5
                         ).pack(side=tk.LEFT)

            # 更新 EV
            ev = strategy.get("ev", None)
            if ev is not None and self.cfg.get("show_ev", True):
                ev_color = C["success"] if ev >= 0 else C["danger"]
                self.lbl_ev.config(text=f"EV: {ev:+.2f}BB", fg=ev_color)

        self.after(0, _update)

    def update_equity(self, equity: float):
        """更新勝率顯示"""
        def _update():
            if equity < 0:
                return
            color = self.COLORS["success"] if equity >= 0.5 else self.COLORS["danger"]
            self.lbl_equity.config(text=f"Equity: {equity*100:.1f}%", fg=color)
        self.after(0, _update)

    def show_error(self, message: str):
        """顯示錯誤訊息"""
        def _update():
            self.lbl_main_action.config(text=f"⚠ {message}", fg=self.COLORS["warning"])
            self.lbl_computing.config(text="")
        self.after(0, _update)

    # ──────────────────────────────
    # 初始畫面
    # ──────────────────────────────

    def _show_idle(self):
        """顯示等待狀態"""
        self.lbl_status.config(fg=self.COLORS["text_dim"])
        self.lbl_main_action.config(
            text="等待牌局...",
            fg=self.COLORS["text_dim"]
        )

    # ──────────────────────────────
    # 拖曳 & 互動
    # ──────────────────────────────

    def _on_click(self, event):
        self._drag_x = event.x_root - self.winfo_x()
        self._drag_y = event.y_root - self.winfo_y()

    def _on_drag(self, event):
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.geometry(f"+{x}+{y}")

    def _toggle_compact(self, event=None):
        """雙擊切換緊湊/完整模式"""
        if self.winfo_height() > 60:
            self.geometry(f"320x30+{self.winfo_x()}+{self.winfo_y()}")
        else:
            self.geometry(f"320x280+{self.winfo_x()}+{self.winfo_y()}")

    def run(self):
        """啟動 HUD 主迴圈"""
        logger.info("HUD 啟動")
        self.mainloop()
