"""
capture/multi_table.py
多牌桌自動教練編排。

流程(每張 N8 牌桌獨立):
  視窗截圖 → read_table 組 GameState JSON → 若局面有變 → 該桌專屬常駐 solver 求解
  → 回呼(預設記錄;接 HUD 時覆寫 on_result)。

設計決策(已與使用者確認):
  - 版面自適應:window_finder 取視窗 rect + table_detector 視窗內輪廓偵測。
  - 多桌求解:每桌一個 PersistentSolverRunner(各單執行緒)→ 並行、避開多緒崩潰。
  - 多桌 HUD:每桌一個浮動 HUD(由上層建立並掛到 session)。
  - 目標客戶端:N8 绿色体验场德扑(title 關鍵字「德扑」)。

TableSession.process(img) 為純感知+求解,可用合成圖測試;
MultiTableCoach.run() 為實際視窗輪詢迴圈,需 N8 客戶端執行中。
"""

import os
import time
import tempfile
from typing import Dict, List, Optional, Callable

from utils.logger import logger
from capture.window_finder import find_poker_windows, grab_window_np, TableWindow
from capture.card_recognizer import CardRecognizer
from capture.ocr_reader import OCRReader
from capture.table_reader import read_table
from solver.persistent_solver import PersistentSolverRunner
from solver.json_runner import solve_state, build_current_street_commands


class TableSession:
    """單張牌桌的狀態 + 專屬常駐 solver。"""

    def __init__(self, window: TableWindow, recognizer: CardRecognizer, ocr: OCRReader,
                 solver_exe: str, *, perception: dict = None, solver_opts: dict = None,
                 timeout: int = 80):
        self.window = window
        self.recognizer = recognizer        # 共用(模板載一次)
        self.ocr = ocr                      # 共用
        self.solver = PersistentSolverRunner(solver_exe, timeout=timeout)  # 每桌一進程
        self.perception = perception or {}
        self.solver_opts = solver_opts or {}
        self.last_key = None
        self.hud = None                     # 由上層掛上(每桌一個)

    def read_state(self, img=None) -> Optional[Dict]:
        if img is None:
            img = grab_window_np(self.window)
        if img is None:
            return None
        return read_table(img, self.recognizer, self.ocr, **self.perception)

    def is_new(self, state: Optional[Dict]) -> bool:
        key = (tuple(state["hero_cards"]), tuple(state["board"])) if state else None
        if key == self.last_key:
            return False
        self.last_key = key
        return True

    def process(self, img=None):
        """讀取 →(若局面有變)同步求解。回傳 (state, result|None)。(測試/簡易用)"""
        state = self.read_state(img)
        if state is None or not self.is_new(state):
            return state, None
        return state, solve_state(state, self.solver, **self.solver_opts)

    def trigger_async(self, on_result: Callable, img=None) -> Optional[Dict]:
        """讀取 →(若局面有變)非同步求解(該桌專屬進程 → 跨桌可並行)。回傳 state。"""
        state = self.read_state(img)
        if state is None or not self.is_new(state):
            return state
        out = os.path.join(
            tempfile.gettempdir(),
            f"strat_{abs(hash(self.window.title)) % 99999}.json",
        ).replace("\\", "/")
        cmds = build_current_street_commands(state, out, **self.solver_opts)
        self.solver.solve_async(
            cmds,
            callback=lambda r: on_result(self, state, r),
            output_file=out,
            hero_cards=state["hero_cards"],
        )
        return state

    def close(self):
        self.solver.close()


class MultiTableCoach:
    """編排多張牌桌:同步視窗、輪詢、各自求解。"""

    def __init__(self, solver_exe: str, *, template_dir: str = None, title_key: str = "德扑",
                 perception: dict = None, solver_opts: dict = None, poll_interval: float = 0.7,
                 on_result: Callable = None):
        self.solver_exe = solver_exe
        self.title_key = title_key
        self.recognizer = (CardRecognizer(template_dir=template_dir)
                           if template_dir else CardRecognizer())
        self.ocr = OCRReader()
        self.perception = perception or {}
        self.solver_opts = solver_opts or {}
        self.poll_interval = poll_interval
        self.on_result = on_result or self._default_on_result
        self.sessions: Dict[str, TableSession] = {}
        self._stop = False

    @staticmethod
    def _key(w: TableWindow) -> str:
        return f"{w.title}@{w.left},{w.top}"

    def sync_windows(self) -> List[TableSession]:
        """依目前視窗,建立新桌 / 更新位置 / 關閉消失的桌。"""
        seen = set()
        for w in find_poker_windows(self.title_key):
            k = self._key(w)
            seen.add(k)
            if k not in self.sessions:
                logger.info(f"新牌桌: {w.title[:30]}")
                self.sessions[k] = TableSession(
                    w, self.recognizer, self.ocr, self.solver_exe,
                    perception=self.perception, solver_opts=self.solver_opts)
            else:
                self.sessions[k].window = w
        for k in list(self.sessions):
            if k not in seen:
                logger.info(f"牌桌關閉: {k[:30]}")
                self.sessions.pop(k).close()
        return list(self.sessions.values())

    def tick(self):
        # 各桌非同步觸發求解 → 每桌專屬常駐進程,跨桌並行(不互相阻塞)
        for sess in self.sync_windows():
            try:
                sess.trigger_async(self.on_result)
            except Exception as e:
                logger.error(f"處理牌桌失敗: {e}", exc_info=True)

    def _default_on_result(self, sess: TableSession, state: Dict, result):
        if result.success and result.strategy:
            acts = result.strategy.get("actions", [])
            top = max(acts, key=lambda a: a.get("frequency", 0), default=None)
            disp = top["display"] if top else "-"
            logger.info(f"[{sess.window.title[:18]}] {state['board']} {state['hero_cards']} → {disp}")

    def run(self):
        logger.info(f"多桌教練啟動(關鍵字「{self.title_key}」)")
        try:
            while not self._stop:
                self.tick()
                time.sleep(self.poll_interval)
        finally:
            self.close()

    def stop(self):
        self._stop = True

    def close(self):
        for s in self.sessions.values():
            s.close()
        self.sessions.clear()
