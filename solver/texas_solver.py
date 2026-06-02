"""
solver/texas_solver.py
TexasSolver subprocess 介面

非同步呼叫 TexasSolver console 版，避免阻塞 UI。
使用 threading 在背景執行求解，完成後呼叫 callback。
"""

import subprocess
import threading
import tempfile
import time
import os
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List

from utils.logger import logger


class SolverResult:
    """求解結果容器"""
    def __init__(self):
        self.success: bool = False
        self.strategy: Optional[Dict] = None  # 解析後的策略
        self.raw_output: str = ""
        self.error: str = ""
        self.elapsed_seconds: float = 0.0

    def get_recommended_action(self) -> Optional[Dict]:
        """取得頻率最高的建議行動"""
        if not self.strategy:
            return None
        actions = self.strategy.get("actions", [])
        if not actions:
            return None
        return max(actions, key=lambda a: a.get("frequency", 0))

    def get_action_frequencies(self) -> Dict[str, float]:
        """取得所有行動的頻率"""
        if not self.strategy:
            return {}
        return {
            a["action"]: a.get("frequency", 0.0)
            for a in self.strategy.get("actions", [])
        }


class TexasSolverRunner:
    """
    TexasSolver 執行器
    
    用法：
        runner = TexasSolverRunner(executable="C:/TexasSolver/console_solver.exe")
        runner.solve_async(commands, callback=on_result, timeout=30)
    """

    def __init__(self, executable: str, timeout: int = 30):
        self.executable = executable
        self.timeout = timeout
        self._running = False
        self._current_thread: Optional[threading.Thread] = None
        self._current_proc: Optional[subprocess.Popen] = None
        self._request_id = 0

    def is_available(self) -> bool:
        """檢查 solver 是否存在"""
        return Path(self.executable).exists()

    def solve_sync(self, commands: str, output_file: str = None, hero_cards: Optional[List[str]] = None) -> SolverResult:
        """
        同步執行求解（會阻塞）
        commands: solver 命令字串（多行，已含 dump_result 命令）
        output_file: 策略輸出 JSON 路徑（由 config_generator 一起傳入）
        """
        result = SolverResult()
        start = time.perf_counter()

        if not self.is_available():
            result.error = f"找不到 solver: {self.executable}"
            logger.error(result.error)
            return result

        logger.info(f"啟動 TexasSolver...")
        logger.debug(f"命令:\n{commands}")

        try:
            # 使用 Popen 以便在 solve_async 中可以隨時 terminate() 它
            proc = subprocess.Popen(
                [self.executable],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding='utf-8',
                errors='replace'
            )
            self._current_proc = proc

            try:
                stdout, stderr = proc.communicate(input=commands, timeout=self.timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(proc.args, self.timeout, output=stdout, stderr=stderr)
            finally:
                self._current_proc = None

            result.raw_output = stdout + stderr
            result.elapsed_seconds = time.perf_counter() - start

            if returncode == 0:
                if output_file and os.path.exists(output_file):
                    result.strategy = self._parse_output_file(output_file, hero_cards)
                    result.success = result.strategy is not None
                else:
                    logger.warning(f"策略檔不存在: {output_file}")
                logger.info(f"求解完成，耗時 {result.elapsed_seconds:.1f}s，成功={result.success}")
            else:
                result.error = f"Solver 返回錯誤碼 {returncode}: {stderr[:300]}"
                logger.error(result.error)

        except subprocess.TimeoutExpired:
            result.error = f"求解超時 ({self.timeout}s)"
            logger.warning(result.error)
        except FileNotFoundError:
            result.error = f"無法執行 solver: {self.executable}"
            logger.error(result.error)
        except Exception as e:
            result.error = str(e)
            logger.error(f"求解異常: {e}")

        return result

    def solve_async(self, commands: str,
                    callback: Callable[[SolverResult], None],
                    output_file: str = None,
                    hero_cards: Optional[List[str]] = None):
        """
        非同步執行求解，完成後呼叫 callback(result)
        若已有求解在運行，會終止上一次執行並重新開始，避免 race condition 和不同步問題。
        """
        self._request_id += 1
        req_id = self._request_id

        if self._running:
            logger.info(f"取消上一次求解 (Request ID: {req_id-1})，開始新求解 (Request ID: {req_id})")
            if self._current_proc:
                try:
                    logger.info("終止先前執行中的 Solver 進程...")
                    self._current_proc.terminate()
                except Exception as e:
                    logger.warning(f"無法終止進程: {e}")

        def run():
            self._running = True
            try:
                result = self.solve_sync(commands, output_file, hero_cards)
                # 只有當 req_id 與最新的 self._request_id 匹配時才觸發 UI 回呼
                if self._request_id == req_id:
                    callback(result)
                else:
                    logger.info(f"捨棄過期或已被取消的 Solver 回呼 (Request ID: {req_id})")
            finally:
                if self._request_id == req_id:
                    self._running = False

        self._current_thread = threading.Thread(target=run, daemon=True)
        self._current_thread.start()

    def _parse_output_file(self, json_path: str, hero_cards: Optional[List[str]] = None) -> Optional[Dict]:
        """
        解析 TexasSolver 輸出的 JSON 策略檔
        
        TexasSolver 輸出格式示例：
        {
          "actions": ["fold", "call", "raise:150"],
          "strategy": [[0.0, 0.3, 0.7], ...],  // 每個手牌的策略
          ...
        }
        """
        import json
        try:
            if not os.path.exists(json_path):
                logger.warning(f"策略檔案不存在: {json_path}")
                return None

            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            return self._process_strategy(data, hero_cards)

        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失敗: {e}")
            return None
        except Exception as e:
            logger.error(f"讀取策略檔失敗: {e}")
            return None

    @staticmethod
    def _process_strategy(raw: Dict, hero_cards: Optional[List[str]] = None) -> Dict:
        """
        處理 TexasSolver 的原始輸出，轉換為易用格式
        回傳：
        {
            "actions": [
                {"action": "fold",  "frequency": 0.0, "ev": -0.5},
                {"action": "call",  "frequency": 0.3, "ev": 0.8},
                {"action": "raise", "frequency": 0.7, "ev": 1.2, "size": 150},
            ],
            "ev": 1.0,
            "raw": { ... }
        }
        """
        processed = {
            "actions": [],
            "ev": 0.0,
            "raw": raw
        }

        try:
            # TexasSolver 的動作列表
            action_list = raw.get("actions", [])
            
            # 取得 strategy_node (含有 'actions' 和 'strategy' 的 dict)
            strategy_node = raw.get("strategy", {})
            if isinstance(strategy_node, dict):
                strategy_data = strategy_node.get("strategy", {})
            else:
                strategy_data = {}

            # 確定要使用的頻率列表
            freqs = None
            if hero_cards and len(hero_cards) == 2 and isinstance(strategy_data, dict):
                # 取得所有可能的 combo 鍵
                from onlinepoker_coach.cards import combo_keys
                possible_keys = combo_keys(hero_cards)
                for pk in possible_keys:
                    if pk in strategy_data:
                        freqs = strategy_data[pk]
                        logger.info(f"找到英雄手牌 {hero_cards} (key: {pk}) 的策略: {freqs}")
                        break
            
            # 如果沒找到或沒有 hero_cards，則計算平均值
            if freqs is None and isinstance(strategy_data, dict) and strategy_data:
                import numpy as np
                all_freqs = list(strategy_data.values())
                if all_freqs:
                    freqs = np.mean(all_freqs, axis=0).tolist()
                    logger.info("未找到特定手牌的策略，使用所有 Combo 的平均策略")

            if freqs and action_list:
                total = sum(freqs)
                if total > 0:
                    freqs = [f / total for f in freqs]

                for i, action_str in enumerate(action_list):
                    freq = float(freqs[i]) if i < len(freqs) else 0.0
                    action_dict = _parse_action_str(action_str, freq)
                    processed["actions"].append(action_dict)

            # EV 資訊
            processed["ev"] = raw.get("ev", 0.0)

        except Exception as e:
            logger.error(f"策略處理失敗: {e}", exc_info=True)
            # 回傳簡化版
            processed["actions"] = [{"action": "unknown", "frequency": 1.0, "ev": 0}]

        return processed


def _parse_action_str(action_str: str, frequency: float) -> Dict:
    """解析單個動作字串"""
    action_str = action_str.strip()
    # 支援冒號與空格分隔，例如 "raise:150" 或 "BET 25.000000"
    if ":" in action_str:
        parts = action_str.split(":")
    else:
        parts = action_str.split()
        
    action_type = parts[0].lower()
    size = 0.0
    if len(parts) > 1:
        try:
            size = float(parts[1])
        except ValueError:
            pass

    display_map = {
        "fold":  "棄牌 (Fold)",
        "call":  "跟注 (Call)",
        "check": "過牌 (Check)",
        "raise": f"加注 {size:.0f} (Raise)" if size > 0 else "加注 (Raise)",
        "bet":   f"下注 {size:.0f} (Bet)" if size > 0 else "下注 (Bet)",
        "allin": "全押 (All-in)",
        "all-in": "全押 (All-in)",
    }

    return {
        "action": action_type,
        "size": size,
        "frequency": frequency,
        "display": display_map.get(action_type, action_str),
        "ev": 0.0  # TexasSolver 可能在不同位置輸出 EV
    }
