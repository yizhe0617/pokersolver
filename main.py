"""
main.py
撲克 GTO 策略助手 — 主程式入口

使用方式：
  python main.py           # 正常啟動
  python main.py --setup   # 執行設定嚮導
  python main.py --manual  # 手動輸入模式（不需要螢幕識別）
  python main.py --test    # 測試模式（用假資料測試 HUD）
"""

import argparse
import sys
import threading
import time
import yaml
from pathlib import Path

# Windows 終端常為 cp950,輸出 ♠♦ 等字元會 UnicodeEncodeError → 統一改用 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

from utils.logger import setup_logger, logger
from utils.poker_utils import get_street, estimate_equity_vs_random


def load_config(path: str = "config.yaml") -> dict:
    """載入設定檔"""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        logger.info(f"設定檔載入成功: {path}")
        return cfg
    except FileNotFoundError:
        logger.warning(f"找不到設定檔 {path}，使用預設值。請執行 python main.py --setup")
        return {}


def run_setup():
    """執行設定嚮導"""
    from hud.setup_wizard import SetupWizard
    wizard = SetupWizard()
    wizard.run()


def run_test_mode():
    """
    測試模式：用假資料測試 HUD 顯示效果
    不需要螢幕識別，不需要 TexasSolver
    """
    import tkinter as tk
    from hud.overlay import PokerHUD

    logger.info("啟動測試模式")

    cfg = load_config()
    hud_cfg = cfg.get("hud", {})
    hud = PokerHUD(config=hud_cfg)

    def simulate():
        """模擬牌局流程"""
        time.sleep(1.5)

        # 更新手牌資訊
        hud.update_hand_info(
            hero_cards=["As", "Kh"],
            position="BTN",
            board=["7h", "2d", "9c"],
            pot=12.0,
            eff_stack=97.0,
            big_blind=1.0
        )

        time.sleep(0.5)
        hud.show_computing(True)
        time.sleep(2.5)  # 模擬求解時間

        # 模擬求解結果
        fake_strategy = {
            "actions": [
                {"action": "bet",   "frequency": 0.62, "display": "下注 75% (Bet)",  "size": 9.0},
                {"action": "check", "frequency": 0.30, "display": "過牌 (Check)",    "size": 0},
                {"action": "bet",   "frequency": 0.08, "display": "下注 33% (Bet)",  "size": 4.0},
            ],
            "ev": 0.83
        }
        hud.show_computing(False)
        hud.update_strategy(fake_strategy)
        hud.update_equity(0.71)

        time.sleep(4)

        # 模擬轉牌
        hud.update_hand_info(
            hero_cards=["As", "Kh"],
            position="BTN",
            board=["7h", "2d", "9c", "Ah"],
            pot=24.0,
            eff_stack=88.0,
            big_blind=1.0
        )
        hud.show_computing(True)
        time.sleep(2.0)

        fake_strategy2 = {
            "actions": [
                {"action": "bet",   "frequency": 0.75, "display": "下注 75% (Bet)", "size": 18.0},
                {"action": "check", "frequency": 0.20, "display": "過牌 (Check)", "size": 0},
                {"action": "bet",   "frequency": 0.05, "display": "下注 33% (Bet)", "size": 8.0},
            ],
            "ev": 1.42
        }
        hud.show_computing(False)
        hud.update_strategy(fake_strategy2)
        hud.update_equity(0.85)

    sim_thread = threading.Thread(target=simulate, daemon=True)
    sim_thread.start()

    hud.run()


def run_manual_mode():
    """
    手動輸入模式：
    不依賴螢幕識別，通過 GUI 表單輸入牌局資訊
    再呼叫 solver 給出建議
    """
    import tkinter as tk
    from tkinter import ttk, messagebox
    from hud.overlay import PokerHUD
    from game_state.state_manager import GameState, ActionType
    from solver.config_generator import SolverConfigGenerator
    from solver.texas_solver import TexasSolverRunner

    cfg = load_config()

    # ── 啟動 HUD ──
    hud_cfg = cfg.get("hud", {})
    hud = PokerHUD(config=hud_cfg)

    # ── 建立輸入面板 ──
    input_win = tk.Toplevel(hud)
    input_win.title("手動輸入牌局資訊")
    input_win.geometry("400x520+50+50")
    input_win.configure(bg="#0d1117")
    input_win.resizable(False, False)

    C = {
        "bg": "#0d1117", "bg2": "#161b22", "fg": "#e6edf3",
        "fg2": "#8b949e", "accent": "#58a6ff", "btn": "#21262d",
        "entry_bg": "#21262d", "border": "#30363d"
    }

    def lbl(parent, text, **kw):
        return tk.Label(parent, text=text, bg=C["bg"], fg=C["fg2"],
                        font=("Segoe UI", 10), **kw)

    def entry(parent, default="", width=10):
        e = tk.Entry(parent, bg=C["entry_bg"], fg=C["fg"],
                     insertbackground=C["fg"], relief=tk.FLAT,
                     font=("Segoe UI", 11), width=width)
        e.insert(0, default)
        return e

    def section(parent, text):
        f = tk.Frame(parent, bg=C["bg2"], pady=6, padx=10)
        f.pack(fill=tk.X, padx=10, pady=(8, 0))
        tk.Label(f, text=text, bg=C["bg2"], fg=C["accent"],
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W)
        return f

    # 標題
    tk.Label(input_win, text="♠ 輸入牌局資訊", bg=C["bg"], fg=C["accent"],
             font=("Segoe UI", 14, "bold")).pack(pady=(15, 5))

    # 手牌
    s1 = section(input_win, "你的手牌")
    r1 = tk.Frame(s1, bg=C["bg2"])
    r1.pack(fill=tk.X, pady=4)
    lbl(r1, "手牌 1:").pack(side=tk.LEFT)
    e_card1 = entry(r1, "As", width=5)
    e_card1.pack(side=tk.LEFT, padx=5)
    lbl(r1, "手牌 2:").pack(side=tk.LEFT)
    e_card2 = entry(r1, "Kh", width=5)
    e_card2.pack(side=tk.LEFT, padx=5)
    lbl(r1, "(如: As Kh 7d)").pack(side=tk.LEFT)

    # 位置
    s2 = section(input_win, "位置與基本資訊")
    r2a = tk.Frame(s2, bg=C["bg2"])
    r2a.pack(fill=tk.X, pady=2)
    lbl(r2a, "你的位置:").pack(side=tk.LEFT)
    pos_var = tk.StringVar(value="BTN")
    pos_cb = ttk.Combobox(r2a, textvariable=pos_var, width=8,
                           values=["UTG", "UTG+1", "HJ", "CO", "BTN", "SB", "BB"])
    pos_cb.pack(side=tk.LEFT, padx=5)
    lbl(r2a, "對手位置:").pack(side=tk.LEFT)
    vil_var = tk.StringVar(value="BB")
    ttk.Combobox(r2a, textvariable=vil_var, width=8,
                  values=["UTG", "HJ", "CO", "BTN", "SB", "BB"]).pack(side=tk.LEFT, padx=5)

    r2b = tk.Frame(s2, bg=C["bg2"])
    r2b.pack(fill=tk.X, pady=2)
    lbl(r2b, "有效籌碼(BB):").pack(side=tk.LEFT)
    e_stack = entry(r2b, "100", width=8)
    e_stack.pack(side=tk.LEFT, padx=5)
    lbl(r2b, "底池(BB):").pack(side=tk.LEFT)
    e_pot = entry(r2b, "6.5", width=8)
    e_pot.pack(side=tk.LEFT, padx=5)

    # 公牌
    s3 = section(input_win, "公牌（翻牌前留空）")
    r3 = tk.Frame(s3, bg=C["bg2"])
    r3.pack(fill=tk.X, pady=4)
    lbl(r3, "公牌:").pack(side=tk.LEFT)
    e_board = entry(r3, "", width=20)
    e_board.pack(side=tk.LEFT, padx=5)
    lbl(r3, "(如: 7h 2d 9c)").pack(side=tk.LEFT)

    # 求解按鈕
    def on_solve():
        try:
            card1 = e_card1.get().strip()
            card2 = e_card2.get().strip()
            pos = pos_var.get()
            vil_pos = vil_var.get()
            stack_bb = float(e_stack.get())
            pot_bb = float(e_pot.get())
            board_str = e_board.get().strip()
            board = board_str.split() if board_str else []
            big_blind = cfg.get("game", {}).get("big_blind", 1.0)

            # 建立 GameState
            state = GameState(big_blind=big_blind)
            state.add_player(pos, stack_bb * big_blind, is_hero=True)
            state.add_player(vil_pos, stack_bb * big_blind)
            state.set_hero_cards([card1, card2])
            state.set_board(board)
            state.set_pot(pot_bb * big_blind)

            # 更新 HUD
            hud.update_hand_info(
                hero_cards=[card1, card2], position=pos,
                board=board, pot=pot_bb, eff_stack=stack_bb,
                big_blind=1.0
            )

            # 計算 equity
            equity = estimate_equity_vs_random(card1, card2, board)
            if equity > 0:
                hud.update_equity(equity)

            # 呼叫 solver
            solver_cfg = cfg.get("solver", {})
            executable = solver_cfg.get("executable", "")
            if not executable or not Path(executable).exists():
                messagebox.showwarning(
                    "Solver 未設定",
                    "找不到 TexasSolver！\n\n"
                    "請先下載 TexasSolver 並在 config.yaml 中設定 solver.executable 路徑。\n"
                    "下載: https://github.com/bupticybee/TexasSolver/releases"
                )
                return

            hud.show_computing(True)

            gen = SolverConfigGenerator(
                bet_sizes=solver_cfg.get("bet_sizes",   [50, 75, 100]),
                raise_sizes=solver_cfg.get("raise_sizes", [60, 100, 200]),
                max_iterations=solver_cfg.get("iterations", 200),
                thread_num=solver_cfg.get("thread_num", 1),
                current_street_only=solver_cfg.get("current_street_only", True),
            )
            result = gen.generate_commands(state)
            if not result:
                hud.show_error("無法產生 solver 設定")
                return
            commands, output_path = result

            runner = TexasSolverRunner(
                executable=executable,
                timeout=solver_cfg.get("timeout", 30)
            )

            def on_result(result):
                hud.show_computing(False)
                if result.success and result.strategy:
                    hud.update_strategy(result.strategy)
                else:
                    hud.show_error(result.error or "求解失敗")

            runner.solve_async(commands, callback=on_result, output_file=output_path, hero_cards=[card1, card2])

        except ValueError as e:
            messagebox.showerror("輸入錯誤", f"請確認輸入格式正確\n{e}")
        except Exception as e:
            logger.error(f"求解錯誤: {e}", exc_info=True)
            messagebox.showerror("錯誤", str(e))

    btn_frame = tk.Frame(input_win, bg=C["bg"])
    btn_frame.pack(pady=15)

    tk.Button(
        btn_frame, text="🔍  分析策略", command=on_solve,
        bg=C["accent"], fg="white", font=("Segoe UI", 12, "bold"),
        relief=tk.FLAT, padx=20, pady=8, cursor="hand2"
    ).pack(side=tk.LEFT, padx=5)

    tk.Button(
        btn_frame, text="清除", command=lambda: hud._show_idle(),
        bg=C["btn"], fg=C["fg2"], font=("Segoe UI", 10),
        relief=tk.FLAT, padx=10, pady=8
    ).pack(side=tk.LEFT, padx=5)

    hud.run()


def run_auto_mode():
    """
    自動模式：自動截圖識別牌局，並呼叫 solver
    需要先完成 setup 設定
    """
    from capture.screen_capture import ScreenCapture, region_from_config
    from capture.card_recognizer import CardRecognizer
    from capture.ocr_reader import OCRReader
    from game_state.state_manager import GameState
    from solver.config_generator import SolverConfigGenerator
    from solver.texas_solver import TexasSolverRunner
    from hud.overlay import PokerHUD

    cfg = load_config()
    regions_cfg = cfg.get("regions", {})

    if not regions_cfg.get("hero_cards"):
        logger.error("尚未設定截圖區域！請先執行 python main.py --setup")
        print("\n❌ 尚未設定截圖區域！請先執行：\n\n  python main.py --setup\n")
        sys.exit(1)

    # 初始化各模組
    hud_cfg = cfg.get("hud", {})
    hud = PokerHUD(config=hud_cfg)

    rec_cfg = cfg.get("recognition", {})
    capture = ScreenCapture(monitor_index=rec_cfg.get("monitor_index", 1))
    recognizer = CardRecognizer(threshold=rec_cfg.get("template_threshold", 0.82))
    ocr = OCRReader(lang=rec_cfg.get("ocr_lang", "en"))

    state = GameState(
        big_blind=cfg.get("game", {}).get("big_blind", 1.0),
        total_players=cfg.get("game", {}).get("players", 6)
    )

    solver_cfg = cfg.get("solver", {})
    gen = SolverConfigGenerator(
        bet_sizes=solver_cfg.get("bet_sizes",   [50, 75, 100]),
        raise_sizes=solver_cfg.get("raise_sizes", [60, 100, 200]),
        max_iterations=solver_cfg.get("iterations", 200),
        thread_num=solver_cfg.get("thread_num", 1),
        current_street_only=solver_cfg.get("current_street_only", True),
    )
    runner = TexasSolverRunner(
        executable=solver_cfg.get("executable", ""),
        timeout=solver_cfg.get("timeout", 30)
    )

    if not runner.is_available():
        logger.warning("TexasSolver 未設定或找不到，部分功能將停用")

    interval_ms = hud_cfg.get("update_interval_ms", 500)
    interval_s = interval_ms / 1000.0

    last_cards = None
    last_board = None

    def detection_loop():
        nonlocal last_cards, last_board
        while True:
            try:
                # ── 截圖並識別手牌 ──
                hero_region = region_from_config(regions_cfg, "hero_cards")
                hero_img = capture.capture_region_np(hero_region)
                if hero_img is not None:
                    cards = recognizer.recognize_hero_hand(hero_img)
                    valid_cards = [c for c in cards if c is not None]
                    if len(valid_cards) == 2 and valid_cards != last_cards:
                        last_cards = valid_cards
                        state.set_hero_cards(valid_cards)

                # ── 截圖並識別公牌 ──
                board_region = region_from_config(regions_cfg, "board_cards")
                board_img = capture.capture_region_np(board_region)
                if board_img is not None:
                    board = recognizer.recognize_board(board_img)
                    valid_board = [c for c in board if c is not None]
                    if valid_board != last_board:
                        last_board = valid_board
                        state.set_board(valid_board)

                # ── OCR 識別底池 ──
                pot_region = region_from_config(regions_cfg, "pot")
                pot_img = capture.capture_region_np(pot_region)
                if pot_img is not None:
                    pot = ocr.read_number(ocr.preprocess_for_ocr(pot_img))
                    if pot:
                        state.set_pot(pot)

                # ── 更新 HUD 資訊 ──
                summary = state.to_summary_dict()
                hud.update_hand_info(
                    hero_cards=summary["hero_cards"],
                    position=summary["hero_position"] or "?",
                    board=summary["board"],
                    pot=summary["pot"],
                    eff_stack=summary["effective_stack"],
                    big_blind=summary["big_blind"]
                )

                # ── 若狀態有變化且 solver 可用，重新求解 ──
                if state.is_ready_for_solver() and runner.is_available():
                    result = gen.generate_commands(state)
                    if result:
                        commands, output_path = result
                        hud.show_computing(True)

                        def on_result(r):
                            hud.show_computing(False)
                            if r.success:
                                hud.update_strategy(r.strategy)
                                equity = estimate_equity_vs_random(
                                    last_cards[0], last_cards[1],
                                    last_board or []
                                )
                                if equity > 0:
                                    hud.update_equity(equity)
                            else:
                                hud.show_error(r.error)

                        runner.solve_async(commands, callback=on_result, output_file=output_path, hero_cards=last_cards)

            except Exception as e:
                logger.error(f"Detection loop error: {e}", exc_info=True)

            time.sleep(interval_s)

    detect_thread = threading.Thread(target=detection_loop, daemon=True)
    detect_thread.start()
    logger.info("自動識別模式啟動")
    hud.run()


def run_multi_mode():
    """
    多桌自動模式:啟動主控台(dashboard)+ 每桌浮動 HUD。
    自動偵測所有 N8 牌桌 → 各自感知/求解 → 顯示 GTO 建議。
    需先備妥卡牌模板(capture/templates/);可用 capture.template_builder 從真實截圖自動裁切。
    """
    cfg = load_config()
    solver_exe = cfg.get("solver", {}).get("executable", "")
    from ui.control_panel import ControlPanel
    from hud.multi_hud import MultiHudManager

    panel = ControlPanel(solver_exe=solver_exe, template_dir=None)
    # 每桌浮動 HUD 與主控台共用同一個 tkinter root,避免多個 tk.Tk
    panel.hud_manager = MultiHudManager(root=panel)
    logger.info("多桌主控台啟動")
    panel.mainloop()


def run_detect_mode():
    """即時偵測畫框(測試辨識 / 校正用):抓 N8 視窗 → 畫框顯示。按 q 離開。"""
    from capture.detect_overlay import run
    run(title_key="德扑")


def _resolve_weights(cli_weights: str = None):
    """依序解析 YOLO 權重路徑(優先級高→低),回傳第一個存在的字串路徑;找不到回 None:
      1) --weights 參數
      2) config.yaml 的 yolo.weights
      3) <repo>/weights/best.pt        ← 丟檔即用(最簡單)
      4) <repo 上層>/runs/{n8real_cp,n8real,n8cards}/weights/best.pt  ← 訓練輸出(相對 repo,跨機台通用)
    """
    from pathlib import Path
    here = Path(__file__).resolve().parent
    cands = []
    if cli_weights:
        cands.append((cli_weights, "--weights"))
    try:
        w = (load_config().get("yolo") or {}).get("weights")
        if w:
            cands.append((w, "config.yaml:yolo.weights"))
    except Exception:
        pass
    cands.append((str(here / "weights" / "best.pt"), "weights/ 資料夾"))
    for name in ("n8real_cp", "n8real", "n8cards"):
        cands.append((str(here.parent / "runs" / name / "weights" / "best.pt"), f"runs/{name}"))
    for path, src in cands:
        if path and Path(path).exists():
            logger.info("YOLO 權重來源(%s):%s", src, path)
            return path
    return None


def run_stream_mode(advisor: bool = True, weights: str = None):
    """即時串流:OBS 虛擬攝影機 → YOLO 辨識 → (advisor) 接 solver 出 GTO 建議。
    權重解析見 _resolve_weights(--weights > config > weights/ > runs/);無權重則退回 band 辨識。
    需先在 OBS 點「啟動虛擬攝影機」。按 q 離開、s 存檔。"""
    weights = _resolve_weights(weights)
    if weights and advisor:
        logger.info(f"YOLO+Solver HUD 建議模式 → {weights}")
        from capture.stream_advisor import run_advisor_hud
        run_advisor_hud(weights)        # 桌面透明置頂浮窗顯示建議
    elif weights:
        logger.info(f"YOLO 偵測模式(無 solver)→ {weights}")
        from capture.stream_overlay import run_yolo
        run_yolo(weights)
    else:
        logger.info("未找到 YOLO 權重 → 使用 band 辨識(可先訓練 vision.train_yolo)")
        from capture.stream_overlay import run
        run()


# ──────────────────────────────
# 主程式入口
# ──────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="線上撲克 GTO 策略助手",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用說明:
  python main.py           自動模式（需先完成 setup）
  python main.py --setup   執行初始設定嚮導
  python main.py --manual  手動輸入模式（推薦新手）
  python main.py --test    測試 HUD 顯示效果（不需要 solver）
        """
    )
    parser.add_argument("--setup",  action="store_true", help="執行設定嚮導")
    parser.add_argument("--manual", action="store_true", help="手動輸入模式")
    parser.add_argument("--test",   action="store_true", help="測試 HUD 模式")
    parser.add_argument("--multi",  action="store_true", help="多桌自動模式(主控台 + 每桌 HUD)")
    parser.add_argument("--detect", action="store_true", help="即時偵測畫框(測試辨識,需 N8 開啟)")
    parser.add_argument("--stream", action="store_true", help="即時串流多桌偵測(OBS 虛擬攝影機)")
    parser.add_argument("--weights", default=None, help="YOLO 權重路徑(覆蓋自動搜尋;供 --stream)")
    parser.add_argument("--log",    default="INFO", help="日誌級別 (DEBUG/INFO/WARNING)")
    args = parser.parse_args()

    # 設定日誌
    cfg = load_config()
    log_cfg = cfg.get("logging", {})
    setup_logger(
        log_file=log_cfg.get("file", "logs/poker_advisor.log"),
        level=args.log or log_cfg.get("level", "INFO")
    )

    print("""
╔═══════════════════════════════════════╗
║    ♠ 線上撲克 GTO 策略助手  ♦         ║
║    Powered by TexasSolver             ║
╚═══════════════════════════════════════╝
    """)

    if args.setup:
        run_setup()
    elif args.test:
        run_test_mode()
    elif args.manual:
        run_manual_mode()
    elif args.multi:
        run_multi_mode()
    elif args.detect:
        run_detect_mode()
    elif args.stream:
        run_stream_mode(weights=args.weights)
    else:
        run_auto_mode()
