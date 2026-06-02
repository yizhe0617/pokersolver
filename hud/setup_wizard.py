"""
hud/setup_wizard.py
初始設定嚮導 — 引導使用者框選螢幕區域

使用方式：
  python main.py --setup

功能：
1. 顯示全螢幕半透明遮罩
2. 讓使用者拖曳框選各個區域（手牌、公牌、底池、籌碼...）
3. 儲存座標到 config.yaml
4. 可截圖指定區域的單張牌作為模板
"""

import tkinter as tk
from tkinter import ttk, messagebox
import yaml
import os
from pathlib import Path
from typing import Optional, Tuple, Dict, Callable
import time

from utils.logger import logger


class RegionSelector(tk.Toplevel):
    """
    全螢幕框選視窗
    使用者可以拖曳選取螢幕上的矩形區域
    """

    def __init__(self, parent, title: str = "框選區域",
                 instruction: str = "拖曳滑鼠選取區域，完成後放開"):
        super().__init__(parent)
        self.title_text = title
        self.instruction = instruction
        self.selection: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)

        self._start_x = 0
        self._start_y = 0
        self._rect_id = None

        self._build()

    def _build(self):
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()

        self.geometry(f"{sw}x{sh}+0+0")
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.35)
        self.configure(bg="navy")

        # 提示文字
        self.canvas = tk.Canvas(self, bg="navy", cursor="crosshair",
                                 highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.create_text(
            sw // 2, 40,
            text=f"【{self.title_text}】{self.instruction}",
            fill="white", font=("Segoe UI", 16, "bold"),
            tags="help"
        )
        self.canvas.create_text(
            sw // 2, 70,
            text="按 ESC 取消",
            fill="#aaaaaa", font=("Segoe UI", 12),
            tags="help"
        )

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Escape>", lambda e: self.destroy())

    def _on_press(self, event):
        self._start_x = event.x_root
        self._start_y = event.y_root
        if self._rect_id:
            self.canvas.delete(self._rect_id)

    def _on_drag(self, event):
        if self._rect_id:
            self.canvas.delete(self._rect_id)
        x0 = self._start_x
        y0 = self._start_y
        x1 = event.x_root
        y1 = event.y_root
        self._rect_id = self.canvas.create_rectangle(
            x0, y0, x1, y1,
            outline="#00ff88", width=2, fill="", dash=(4, 4)
        )

    def _on_release(self, event):
        x0 = min(self._start_x, event.x_root)
        y0 = min(self._start_y, event.y_root)
        x1 = max(self._start_x, event.x_root)
        y1 = max(self._start_y, event.y_root)
        w = x1 - x0
        h = y1 - y0
        if w > 10 and h > 10:
            self.selection = (x0, y0, w, h)
            self.destroy()
        else:
            messagebox.showwarning("框選太小", "請拖曳出更大的區域")

    def get_selection(self) -> Optional[Tuple[int, int, int, int]]:
        """回傳 (x, y, width, height)"""
        return self.selection


class SetupWizard:
    """
    設定嚮導主程式
    引導使用者完成所有區域的框選
    """

    STEPS = [
        {
            "key": "hero_cards",
            "title": "框選：你的手牌",
            "instruction": "請拖曳框選顯示你兩張手牌的區域",
            "required": True,
        },
        {
            "key": "board_cards",
            "title": "框選：公牌區域",
            "instruction": "請拖曳框選翻牌/轉牌/河牌顯示的區域（選大一點）",
            "required": True,
        },
        {
            "key": "pot",
            "title": "框選：底池大小",
            "instruction": "請拖曳框選底池數字顯示的區域",
            "required": False,
        },
        {
            "key": "hero_stack",
            "title": "框選：你的籌碼",
            "instruction": "請拖曳框選你的籌碼數字顯示的區域",
            "required": False,
        },
    ]

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config()
        self.root = tk.Tk()
        self.root.withdraw()  # 隱藏主視窗

    def _load_config(self) -> dict:
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            return {}

    def _save_config(self):
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, allow_unicode=True, default_flow_style=False)
        logger.info(f"設定已儲存: {self.config_path}")

    def run(self):
        """執行設定嚮導"""
        if "regions" not in self.config:
            self.config["regions"] = {}

        logger.info("啟動設定嚮導")

        for i, step in enumerate(self.STEPS):
            # 提示視窗
            result = messagebox.askyesno(
                f"設定嚮導 ({i+1}/{len(self.STEPS)})",
                f"即將設定：{step['title']}\n\n"
                f"{step['instruction']}\n\n"
                f"點選「是」開始框選，「否」跳過此步驟。",
                parent=self.root
            )

            if not result:
                if step["required"]:
                    messagebox.showwarning("必要設定", f"{step['title']} 為必要設定，請完成框選")
                    # 重試
                    result = True
                    i -= 1
                    continue
                else:
                    continue

            # 等一下讓提示框消失
            self.root.after(500)
            self.root.update()
            time.sleep(0.6)

            # 打開框選視窗
            selector = RegionSelector(self.root, step["title"], step["instruction"])
            self.root.wait_window(selector)

            sel = selector.get_selection()
            if sel:
                x, y, w, h = sel
                self.config["regions"][step["key"]] = {
                    "x": x, "y": y, "width": w, "height": h
                }
                logger.info(f"已設定 {step['key']}: x={x}, y={y}, w={w}, h={h}")
                messagebox.showinfo("設定完成", f"✅ {step['title']} 設定成功！")
            else:
                logger.warning(f"跳過 {step['key']}")

        # 設定 solver 路徑
        self._setup_solver_path()

        # 儲存設定
        self._save_config()
        messagebox.showinfo("設定完成",
                            "✅ 所有設定已完成並儲存！\n\n"
                            "現在可以執行 python main.py 啟動工具。\n\n"
                            "提示：啟動後需要為你使用的撲克平台建立卡牌模板圖片。")
        self.root.destroy()

    def _setup_solver_path(self):
        """設定 TexasSolver 路徑"""
        from tkinter import filedialog
        result = messagebox.askyesno(
            "設定 TexasSolver",
            "是否要指定 TexasSolver 的執行檔路徑？\n\n"
            "（如果尚未下載，可以稍後在 config.yaml 中手動填寫）\n\n"
            "下載地址: https://github.com/bupticybee/TexasSolver/releases"
        )
        if result:
            path = filedialog.askopenfilename(
                title="選擇 console_solver.exe",
                filetypes=[("執行檔", "*.exe"), ("所有檔案", "*.*")]
            )
            if path:
                if "solver" not in self.config:
                    self.config["solver"] = {}
                self.config["solver"]["executable"] = path.replace("\\", "/")
                logger.info(f"Solver 路徑: {path}")
