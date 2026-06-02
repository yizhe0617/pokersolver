"""
solver/persistent_solver.py
常駐版 TexasSolver 介面。

與 TexasSolverRunner 不同:保持「一個 console_solver 進程常駐」,
字典(card5_dic_zipped.bin)只在啟動時載入一次,之後同一進程
連續處理多次求解,省去每手的「進程啟動 + 字典載入」開銷。

實測(單執行緒、當前街道、30 迭代):
  fresh(每手重啟)≈ 15s
  warm (常駐)     ≈ 13s   穩定、結果一致、不崩潰
省下的主要是進程啟動/字典載入(其餘為 CFR 計算,常駐無法加速)。

協定:console_solver 互動模式 `while(cin) getline -> processCommand`。
完成偵測:每次求解的指令尾端附一個無效「哨兵」指令,求解器會回印
`command not recognized: <哨兵>`,讀到該行即代表本次 dump_result 已完成。

注意:常駐進程一次只能處理一筆求解,本類別以 lock 串行化;
若需要「取消上一筆、立即開新求解」(HUD 連續更新情境),
請見 solve_async 的說明(目前為串行,等前一筆結束)。
"""

import os
import time
import queue
import threading
import subprocess
from pathlib import Path
from typing import Optional, List, Callable

from utils.logger import logger
from solver.texas_solver import TexasSolverRunner, SolverResult


class PersistentSolverRunner:
    """常駐 TexasSolver 執行器(介面與 TexasSolverRunner 相容)"""

    READY_MARK = "__POKERSOLVER_READY__"
    DONE_PREFIX = "__POKERSOLVER_DONE__"

    def __init__(self, executable: str, timeout: int = 60):
        self.executable = executable
        self.timeout = timeout
        self._proc: Optional[subprocess.Popen] = None
        self._q: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._req_id = 0
        # 重用 TexasSolverRunner 的 JSON 解析邏輯,避免重複實作
        self._parser = TexasSolverRunner(executable, timeout)

    # ── 進程生命週期 ──────────────────────────────
    def is_available(self) -> bool:
        return Path(self.executable).exists()

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reader(self, proc: subprocess.Popen):
        """背景執行緒:把 stdout 逐行丟進 queue"""
        try:
            for line in proc.stdout:
                self._q.put(line)
        except Exception:
            pass

    def _start(self):
        """啟動常駐進程並等待字典載入完成"""
        logger.info("啟動常駐 TexasSolver 進程(載入牌力字典中)...")
        # 重要:Popen 參數需與一次性版本一致(勿設 cwd / bufsize=1,
        # 否則每手求解會異常變慢約 2.5 倍 — 實測證實)
        self._proc = subprocess.Popen(
            [self.executable],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._q = queue.Queue()
        threading.Thread(target=self._reader, args=(self._proc,), daemon=True).start()

        # 送出就緒哨兵:它會在建構子(載字典)完成後才被處理
        try:
            self._proc.stdin.write(self.READY_MARK + "\n")
            self._proc.stdin.flush()
        except OSError as e:
            logger.error(f"無法寫入常駐求解器: {e}")
            self._kill()
            return

        if self._wait_marker(self.READY_MARK, self.timeout):
            logger.info("常駐 TexasSolver 就緒")
        else:
            logger.error("常駐求解器啟動逾時 / 進程結束")
            self._kill()

    def _wait_marker(self, marker: str, timeout: float) -> bool:
        """讀 stdout 直到看到指定哨兵字串(或逾時 / 進程結束)"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._q.get(timeout=0.2)
            except queue.Empty:
                if not self._alive():
                    return False
                continue
            if marker in line:
                return True
        return False

    def _kill(self):
        try:
            if self._proc:
                self._proc.kill()
        except Exception:
            pass
        self._proc = None

    def close(self):
        """關閉常駐進程(程式結束時呼叫)"""
        with self._lock:
            try:
                if self._alive():
                    self._proc.stdin.close()
                    self._proc.wait(timeout=5)
            except Exception:
                pass
            self._kill()

    # ── 求解 ─────────────────────────────────────
    def solve_sync(self, commands: str, output_file: str = None,
                   hero_cards: Optional[List[str]] = None) -> SolverResult:
        """同步求解(會阻塞)。介面與 TexasSolverRunner.solve_sync 相容。"""
        result = SolverResult()
        if not self.is_available():
            result.error = f"找不到 solver: {self.executable}"
            logger.error(result.error)
            return result

        with self._lock:
            if not self._alive():
                self._start()
            if not self._alive():
                result.error = "常駐求解器無法啟動"
                return result

            self._req_id += 1
            marker = f"{self.DONE_PREFIX}{self._req_id}"

            # 先清掉舊輸出檔,避免讀到上一次的結果
            if output_file and os.path.exists(output_file):
                try:
                    os.remove(output_file)
                except OSError:
                    pass

            start = time.perf_counter()
            try:
                self._proc.stdin.write(commands + "\n" + marker + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                result.error = f"寫入常駐求解器失敗(進程可能已死): {e}"
                logger.error(result.error)
                self._kill()
                return result

            ok = self._wait_marker(marker, self.timeout)
            result.elapsed_seconds = time.perf_counter() - start

            if not ok:
                result.error = "常駐求解逾時或進程結束"
                logger.warning(result.error)
                if not self._alive():
                    self._kill()  # 下次 solve 會自動重啟
                return result

            if output_file and os.path.exists(output_file):
                result.strategy = self._parser._parse_output_file(output_file, hero_cards)
                result.success = result.strategy is not None
            else:
                result.error = f"策略檔不存在: {output_file}"
                logger.warning(result.error)

            logger.info(f"常駐求解完成,耗時 {result.elapsed_seconds:.1f}s,成功={result.success}")
            return result

    def solve_async(self, commands: str,
                    callback: Callable[[SolverResult], None],
                    output_file: str = None,
                    hero_cards: Optional[List[str]] = None):
        """
        非同步求解,完成後呼叫 callback(result)。
        注意:常駐進程一次只處理一筆求解,本方法以 lock 串行化;
        若上一筆仍在跑,本筆會等它結束(不像 TexasSolverRunner 會中斷上一筆)。
        HUD 連續更新情境建議在呼叫端自行做「丟棄過期回呼」。
        """
        def run():
            result = self.solve_sync(commands, output_file, hero_cards)
            callback(result)

        threading.Thread(target=run, daemon=True).start()
