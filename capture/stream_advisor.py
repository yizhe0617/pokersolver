"""
capture/stream_advisor.py
即時串流 → YOLO 辨識 → (preflop)範圍建議 / (postflop)TexasSolver → GTO 建議疊加。

架構:
  - 主執行緒:抓 frame + YOLO 偵測(快,GPU ~10-30ms)+ 畫框/建議 + 顯示 → 即時不卡。
  - 背景執行緒:對「翻後完整局面」(hero 2 張 + board 3-5 張)呼叫 solver(~2-3s),結果快取。
  - 同一局面(以 hero+board 當 key)只解一次;solver 慢故不每 frame 解。

翻前/翻後分流:
  - preflop(board 空 + 2 手牌)→ advise_preflop() 查圖表 + estimate_position_6max()
    推算位置 → 顯示「位置 + 開牌/棄牌建議 + range%」;不呼叫 solver。
  - postflop(board≥3 + 2 手牌)→ OCR 讀 pot/stack → _build_state → solver 解算。
  - 位置偵測帶入 hero_role(ip/oop)讓翻後也更準。

OCR fallback 三層:
  1. read_number 回 None → 用預設值。
  2. 數值不合理 → 用預設值。
  3. import 失敗 → 全程預設值。

按鍵:q 離開、s 存檔。
"""
import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import yaml

from utils.logger import logger
from capture.virtual_cam import VirtualCam
from vision.detect_yolo import CardYOLO, group_by_table
from solver.persistent_solver import PersistentSolverRunner
from solver.json_runner import solve_state

GENERIC_RANGE = ("AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,"
                 "AKs,AQs,AJs,ATs,A9s,A5s,A4s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,"
                 "AKo,AQo,AJo,ATo,KQo,KJo,QJo")

_DEFAULT_POT   = 10.0
_DEFAULT_STACK = 100.0

# OCR ROI（相對桌框 crop 的比例：x_start, y_start, width_frac, height_frac）
_POT_ROI   = (0.20, 0.36, 0.60, 0.14)
_STACK_ROI = (0.28, 0.85, 0.44, 0.15)

# ─── 延遲初始化 OCR 單例 ───────────────────────────────────────
_OCR = None
_OCR_LOCK = threading.Lock()


def _get_ocr():
    """延遲初始化 OCRReader（僅初始化一次）。失敗時回 None。"""
    global _OCR
    if _OCR is not None:
        return _OCR
    with _OCR_LOCK:
        if _OCR is not None:
            return _OCR
        try:
            from capture.ocr_reader import OCRReader
            _OCR = OCRReader()
            logger.info("OCRReader 初始化完成")
        except Exception as e:
            logger.warning("OCRReader 初始化失敗(將使用預設值): %s", e)
            _OCR = None
    return _OCR


def _crop_roi(img, roi_frac):
    """依比例 ROI 裁切圖片。roi_frac=(x_frac, y_frac, w_frac, h_frac)"""
    H, W = img.shape[:2]
    xf, yf, wf, hf = roi_frac
    x0 = int(W * xf)
    y0 = int(H * yf)
    x1 = min(W, int(x0 + W * wf))
    y1 = min(H, int(y0 + H * hf))
    return img[y0:y1, x0:x1]


def _validate_pot(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    return v if 0.5 <= v <= 5000.0 else None


def _validate_stack(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    return v if 1.0 <= v <= 50000.0 else None


def _read_pot_ocr(crop) -> Optional[float]:
    """讀桌面底池(BB)，失敗回 None。"""
    try:
        ocr = _get_ocr()
        if ocr is None:
            return None
        roi = _crop_roi(crop, _POT_ROI)
        if roi is None or roi.size == 0:
            return None
        processed = ocr.preprocess_for_ocr(roi)
        v = ocr.read_number(processed)
        return _validate_pot(v)
    except Exception as e:
        logger.debug("_read_pot_ocr 失敗: %s", e)
        return None


def _read_stack_ocr(crop) -> Optional[float]:
    """讀 hero 座位籌碼(BB)，失敗回 None。"""
    try:
        ocr = _get_ocr()
        if ocr is None:
            return None
        roi = _crop_roi(crop, _STACK_ROI)
        if roi is None or roi.size == 0:
            return None
        processed = ocr.preprocess_for_ocr(roi)
        v = ocr.read_number(processed)
        return _validate_stack(v)
    except Exception as e:
        logger.debug("_read_stack_ocr 失敗: %s", e)
        return None


def _street(board):
    return {3: "flop", 4: "turn", 5: "river"}.get(len(board))


def _build_state(hero, board, hero_role="ip", pot=_DEFAULT_POT,
                 stack=_DEFAULT_STACK, position=""):
    """建構 solver state dict。position 欄位僅供 HUD 顯示，不影響求解。"""
    return {
        "hand_id":        "live",
        "street":         _street(board),
        "hero_role":      hero_role,
        "hero_cards":     list(hero),
        "board":          list(board),
        "pot":            pot,
        "effective_stack": stack,
        "ranges":         {"oop": GENERIC_RANGE, "ip": GENERIC_RANGE},
        "position":       position,
        "pot_source":     "default",
    }


def _dedupe(cards):
    """同一格內 YOLO 偶爾重複偵測同張牌 → 去重保順序。"""
    seen, out = set(), []
    for c in cards:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def run_advisor(weights: str, scale: float = 0.6, conf: float = 0.45):
    """非 HUD 的舊版即時建議模式（向後相容，未改動）。"""
    cfg = {}
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    try:
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) or {}
    except Exception:
        pass
    solver_exe = cfg.get("solver", {}).get("executable", "")
    if not solver_exe or not os.path.exists(solver_exe):
        logger.error(f"找不到 solver 執行檔:{solver_exe}")
        print("✗ config.yaml 的 solver.executable 無效")
        return

    cam = VirtualCam()
    if not cam.ok:
        print("✗ 找不到攝影機,請先在 OBS 啟動虛擬攝影機")
        return
    det = CardYOLO(weights, conf=conf)

    advice = {}
    solve_q = queue.Queue()
    stop = {"v": False}

    def worker():
        runner = PersistentSolverRunner(solver_exe, timeout=90)
        while not stop["v"]:
            try:
                key, state = solve_q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                res = solve_state(state, runner)
                advice[key] = res.get_recommended_action() if res.success else {"display": "(解算失敗)"}
            except Exception as e:
                logger.error(f"求解錯誤: {e}")
                advice[key] = {"display": "(求解錯誤)"}

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    logger.info("建議模式啟動:q 離開、s 存檔")
    print("YOLO+Solver 即時建議中… q 離開、s 存檔")

    seen = {}
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.02); continue
            dets = det.detect(frame)
            tables = group_by_table(frame, dets)
            vis = frame.copy()
            for lab, c, (x, y, w, h) in dets:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 255), 2)
                cv2.putText(vis, lab, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            now = time.time()
            for ti, t in enumerate(tables):
                tx, ty, tw, th = t["box"]
                s = seen.setdefault(ti, {})
                for c in _dedupe(t["hero"]):
                    s[c] = (now, "hero")
                for c in _dedupe(t["board"]):
                    s[c] = (now, "board")
                s = {c: v for c, v in s.items() if now - v[0] <= 2.0}
                seen[ti] = s
                hero = sorted([c for c, (tm, r) in s.items() if r == "hero"])
                board = sorted([c for c, (tm, r) in s.items() if r == "board"])
                cv2.putText(vis, f"Hero:{hero} Board:{board}", (tx + 4, max(18, ty + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 255, 60), 2)
                if len(hero) == 2 and 3 <= len(board) <= 5:
                    key = (tuple(hero), tuple(board))
                    if key not in advice:
                        advice[key] = {"display": "(求解中…)"}
                        solve_q.put((key, _build_state(hero, board)))
                    disp = advice[key].get("display", "?")
                    cv2.putText(vis, f">> {disp}", (tx + 4, ty + 48),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2)
            disp_img = cv2.resize(vis, None, fx=scale, fy=scale)
            cv2.imshow("N8 YOLO+Solver 建議 (q=quit s=save)", disp_img)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                cv2.imwrite(f"advice_{int(time.time())}.png", vis)
    finally:
        stop["v"] = True
        cam.release()
        cv2.destroyAllWindows()


def _strategy_for_hud(res):
    """把 SolverResult 轉成 MultiHudManager.update 要的 strategy 格式。"""
    rec = res.get_recommended_action() or {}
    freqs = res.get_action_frequencies() or {}
    actions = []
    for a, f in freqs.items():
        disp = rec.get("display") if rec.get("action") == a else a
        actions.append({"action": a, "frequency": f, "display": disp})
    if not actions and rec:
        actions = [{"action": rec.get("action"), "frequency": rec.get("frequency", 0.0),
                    "display": rec.get("display", "?")}]
    return {"actions": actions, "ev": rec.get("ev")}


def run_advisor_hud(weights: str, conf: float = 0.45):
    """桌面 HUD 版:辨識/求解在背景執行緒,建議顯示在透明置頂可拖曳的浮窗(非 cv2 視窗)。
    翻前 → 範圍建議(不 solve)；翻後 → OCR pot/stack → solver。
    Esc 或 Ctrl+C 結束;滑鼠拖曳移動 HUD。"""
    from hud.multi_hud import MultiHudManager
    from capture.position_detector import (
        detect_button, estimate_position_6max, estimate_position_hybrid,
    )
    from solver.preflop_advisor import advise_preflop
    from solver.multiway_advisor import advise_multiway
    from capture.table_state import read_to_call

    cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
    try:
        _scfg = (yaml.safe_load(open(cfg_path, encoding="utf-8")) or {}).get("solver", {})
        solver_exe = _scfg.get("executable", "")
    except Exception:
        _scfg, solver_exe = {}, ""
    if not solver_exe or not os.path.exists(solver_exe):
        print("✗ config.yaml 的 solver.executable 無效"); return
    # 可即時調整的 solver 設定(主控面板改它,solver_worker 每次解前讀)。
    # GPU 版(TexasSolverGPU)閉源 GUI 無 CLI → 不可 live 驅動,engine 僅 'cpu'。
    solver_cfg = {
        "engine":        "cpu",
        "accuracy":      float(_scfg.get("accuracy", 0.5)),
        "max_iteration": int(_scfg.get("iterations", 30)),
        "threads":       int(_scfg.get("thread_num", 1)),
        "bet_sizes":     tuple(_scfg.get("bet_sizes", [50, 75])),
        "raise_sizes":   tuple(_scfg.get("raise_sizes", [60])),
    }

    cam = VirtualCam()
    if not cam.ok:
        print("✗ 找不到攝影機,請先在 OBS 啟動虛擬攝影機"); return
    det = CardYOLO(weights, conf=conf, imgsz=1280)
    hud = MultiHudManager()

    # 啟動時在背景執行緒預先暖機 OCR（不阻塞主流程）
    threading.Thread(target=_get_ocr, daemon=True).start()

    advice = {}            # spot_key -> strategy dict
    solve_q = queue.Queue()
    stop = {"v": False}
    latest = {}            # tkey -> (rect, state, strategy)
    table_seen = {}        # tkey -> 最後偵測到的時間;pump 用來移除消失的桌(動態多桌)

    def solver_worker():
        runner = PersistentSolverRunner(solver_exe, timeout=90)
        while not stop["v"]:
            try:
                spot, state = solve_q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                # 每次解前讀主控面板的即時設定(收斂度/執行緒/下注尺寸)
                res = solve_state(state, runner,
                                  max_iteration=solver_cfg["max_iteration"],
                                  accuracy=solver_cfg["accuracy"],
                                  threads=solver_cfg["threads"],
                                  bet_sizes=solver_cfg["bet_sizes"],
                                  raise_sizes=solver_cfg["raise_sizes"])
                advice[spot] = _strategy_for_hud(res) if res.success else {
                    "actions": [{"action": "err", "frequency": 0.0, "display": "求解失敗"}]}
            except Exception as e:
                logger.error(f"求解錯誤: {e}")
                advice[spot] = {"actions": [{"action": "err", "frequency": 0.0, "display": "求解錯誤"}]}

    def capture_worker():
        seen = {}         # tkey → 卡牌去抖累積
        backs_seen = {}   # (hero,board) → 對手數,快取避免每幀重跑 1920 推論
        pos_cache = {}    # tkey → {hero_key,hero_role,pos_name,confidence};一手內快取上次有效位置
        slots = {}        # tkey → HUD 視窗槽位(穩定配置)
        last_log = 0.0
        while not stop["v"]:
            try:
                frame = cam.read()
                if frame is None:
                    time.sleep(0.02); continue
                tables = det.detect_tables_two_stage(frame)
                now = time.time()
                if now - last_log > 2.0:
                    last_log = now
                    logger.info("偵測 %dx%d → %s", frame.shape[1], frame.shape[0],
                                [(t["box"][:2], t["hero"], t["board"]) for t in tables])
            except Exception as e:
                logger.error("capture_worker 例外: %s", e, exc_info=True)
                time.sleep(0.2)
                continue

            for t in tables:
                # ── 穩定位置 key(桌數/順序變動也不亂)+ HUD 槽位(動態多桌)──
                bx, by, bw, bh = t["box"]
                tkey = f"t_{(bx + bw // 2) // 250}_{(by + bh // 2) // 250}"
                table_seen[tkey] = now
                if tkey not in slots:
                    used = set(slots.values())
                    slots[tkey] = next(i for i in range(16) if i not in used)
                rect = (60, 60 + slots[tkey] * 240, 300, 220)

                # ── 去抖 ──────────────────────────────────────────────────
                s = seen.setdefault(tkey, {})
                for c in _dedupe(t["hero"]):
                    s[c] = (now, "hero")
                for c in _dedupe(t["board"]):
                    s[c] = (now, "board")
                # 去抖窗:板牌一手內穩定(只增不減)→ 放長 5s 防間歇性漏偵;英雄牌 2s(棄牌變化快)
                s = {c: v for c, v in s.items()
                     if now - v[0] <= (5.0 if v[1] == "board" else 2.0)}
                seen[tkey] = s
                hero  = sorted([c for c, (tm, r) in s.items() if r == "hero"])
                board = sorted([c for c, (tm, r) in s.items() if r == "board"])

                # ── ① 位置偵測（混合式：盲注為主+按鈕為輔）────────────
                pos_confidence = "low"
                try:
                    crop = frame[by:by + bh, bx:bx + bw]
                    btn  = detect_button(crop)
                    ocr  = _get_ocr()
                    hero_role, pos_name, pos_confidence = estimate_position_hybrid(
                        crop, ocr, button=btn,
                    )
                    # fallback：若 hybrid 回傳 None（OCR 和按鈕都失敗）
                    if hero_role is None:
                        hero_role, pos_name = estimate_position_6max(crop, btn)
                        pos_confidence = "low"
                except Exception as e:
                    logger.debug("位置偵測失敗: %s", e)
                    hero_role, pos_name, pos_confidence = "ip", None, "low"

                # ── 位置快取:盲注入底池後 OCR 讀不到 → 沿用同一手牌上次有效(high/medium)位置 ──
                hero_key_now = tuple(hero)
                pc = pos_cache.get(tkey)
                if pos_confidence in ("high", "medium"):
                    pos_cache[tkey] = {"hero_key": hero_key_now, "hero_role": hero_role,
                                       "pos_name": pos_name, "confidence": pos_confidence}
                elif pos_confidence == "low" and pc is not None:
                    if hero_key_now and pc["hero_key"] == hero_key_now:
                        hero_role, pos_name, pos_confidence = (
                            pc["hero_role"], pc["pos_name"], pc["confidence"])  # 同手牌→沿用
                    elif hero_key_now and pc["hero_key"] != hero_key_now:
                        del pos_cache[tkey]                                     # 新一手→清快取
                    # hero 暫時偵測不到(空)→ 不動快取

                # ── ② preflop 分流 ─────────────────────────────────────
                if len(hero) == 2 and len(board) == 0:
                    # 翻前：查圖表，不呼叫 solver
                    # 低信心時傳 None pos_name，讓 advise_preflop 顯示「位置不確定」
                    effective_pos = pos_name if pos_confidence != "low" else None
                    strategy = advise_preflop(hero, effective_pos, _DEFAULT_STACK)
                    # 多人翻前:數對手(卡背,快取 key 含空 board);≥2 對手→建議加「多人N人」前綴(不改 RFI)
                    bkey_pf = (tuple(hero), ())
                    if bkey_pf not in backs_seen:
                        try:
                            backs_seen[bkey_pf] = det.count_opponents(frame[by:by + bh, bx:bx + bw])[0]
                        except Exception:
                            backs_seen[bkey_pf] = 0
                    n_opp_pf = backs_seen[bkey_pf]
                    if n_opp_pf >= 2:
                        strategy = dict(strategy)
                        strategy["actions"] = [
                            dict(a, display=f"[對手{n_opp_pf}人] " + (a.get("display") or ""))
                            for a in strategy.get("actions", [])]
                        strategy["n_opponents"] = n_opp_pf
                    if pos_confidence == "low":
                        # 在 strategy 中加入位置不確定的提示
                        strategy = dict(strategy)
                        strategy["pos_uncertain"] = True
                    state = {
                        "hero_cards":      hero,
                        "board":           [],
                        "pot":             _DEFAULT_POT,
                        "pot_source":      "default",
                        "effective_stack": _DEFAULT_STACK,
                        "hero_role":       hero_role,
                        "position":        pos_name or "",
                        "range_pct":       strategy.get("range_pct", 0.0),
                        "pos_confidence":  pos_confidence,
                        "n_opponents":     n_opp_pf,
                    }
                    latest[tkey] = (rect, state, strategy)

                # ── ③ postflop 分流 ────────────────────────────────────
                elif len(hero) == 2 and 3 <= len(board) <= 5:
                    # OCR 讀 pot/stack（失敗 fallback 預設）
                    try:
                        crop_pf = frame[by:by + bh, bx:bx + bw]
                        pot_bb   = _read_pot_ocr(crop_pf) or _DEFAULT_POT
                        stack_bb = _read_stack_ocr(crop_pf) or _DEFAULT_STACK
                        pot_src  = "ocr" if pot_bb != _DEFAULT_POT else "default"
                    except Exception:
                        pot_bb, stack_bb, pot_src = _DEFAULT_POT, _DEFAULT_STACK, "default"

                    # 翻後 hero_role：低信心時 fallback 幾何判斷
                    if pos_confidence == "low":
                        fallback_role, _ = estimate_position_6max(crop, btn)
                        hero_role_pf = fallback_role
                    else:
                        hero_role_pf = hero_role

                    # 數對手(卡背,快取 per spot);≥2 對手(3+人)→ 多人啟發式,否則單挑 solver
                    bkey = (tuple(hero), tuple(board))
                    if bkey not in backs_seen:
                        try:
                            backs_seen[bkey] = det.count_opponents(frame[by:by + bh, bx:bx + bw])[0]
                        except Exception:
                            backs_seen[bkey] = 0
                    n_opp = backs_seen[bkey]

                    if n_opp >= 2:
                        # ── 多人:勝率+底池賠率啟發式(非 GTO,低信心),不進 solver ──
                        spot = (tuple(hero), tuple(board), n_opp)
                        if spot not in advice:
                            try:
                                to_call, _ = read_to_call(frame, t["box"], _get_ocr())
                            except Exception:
                                to_call = None
                            advice[spot] = advise_multiway(
                                hero, board, n_opp, pot_bb, to_call, hero_role_pf)
                        state = {
                            "hero_cards": hero, "board": board, "pot": pot_bb,
                            "pot_source": pot_src, "effective_stack": stack_bb,
                            "hero_role": hero_role_pf, "position": pos_name or "",
                            "range_pct": 0.0, "pos_confidence": "low", "n_opponents": n_opp,
                        }
                        latest[tkey] = (rect, state, advice[spot])
                    else:
                        # ── 單挑:既有 solver 路徑 ──
                        spot = (tuple(hero), tuple(board))
                        if spot not in advice:
                            advice[spot] = None   # 佔位：計算中
                            state_for_solver = _build_state(
                                hero, board, hero_role_pf, pot_bb, stack_bb, pos_name or "")
                            state_for_solver["pot_source"] = pot_src
                            solve_q.put((spot, state_for_solver))
                        state = {
                            "hero_cards":      hero,
                            "board":           board,
                            "pot":             pot_bb,
                            "pot_source":      pot_src,
                            "effective_stack": stack_bb,
                            "hero_role":       hero_role_pf,
                            "position":        pos_name or "",
                            "range_pct":       0.0,
                            "pos_confidence":  pos_confidence,
                            "n_opponents":     n_opp,
                        }
                        latest[tkey] = (rect, state, advice.get(spot))   # None=計算中

                # ── ④ 等待中 ───────────────────────────────────────────
                else:
                    strategy = {"actions": [{"action": "wait", "frequency": 0.0,
                                             "display": "等 2 手牌 + 公牌"}], "ev": None}
                    state = {
                        "hero_cards":      hero,
                        "board":           board,
                        "pot":             _DEFAULT_POT,
                        "pot_source":      "default",
                        "effective_stack": _DEFAULT_STACK,
                        "hero_role":       hero_role,
                        "position":        pos_name or "",
                        "range_pct":       0.0,
                        "pos_confidence":  pos_confidence,
                    }
                    latest[tkey] = (rect, state, strategy)

            # ── 動態多桌:消失 >4s 的桌 → 移除 HUD + 清各快取/槽位 ──
            for k in list(slots.keys()):
                if now - table_seen.get(k, 0) > 4.0:
                    hud.remove(k)                       # 主執行緒銷毀(after(0),執行緒安全)
                    for d in (slots, seen, pos_cache, latest, table_seen):
                        d.pop(k, None)

            time.sleep(0.03)

    threading.Thread(target=solver_worker, daemon=True).start()
    threading.Thread(target=capture_worker, daemon=True).start()

    # 主控面板(收斂度/執行緒/引擎選擇),即時改 solver_cfg → solver_worker 下次解套用
    try:
        from ui.solver_panel import SolverControlPanel
        SolverControlPanel(hud.root, solver_cfg)
    except Exception as e:
        logger.warning("主控面板建立失敗(不影響 HUD): %s", e)

    def pump():
        """主執行緒:把背景緒算好的 latest 套用到 HUD(ensure+更新),並檢查結束。"""
        if stop["v"]:
            hud.root.quit(); return
        for tkey, (rect, state, strat) in list(latest.items()):
            hud.ensure(tkey, rect)
            hud._do_update(tkey, state, strat)
        hud.root.after(120, pump)

    hud.root.after(120, pump)
    hud.root.bind_all("<Escape>", lambda e: stop.__setitem__("v", True))
    logger.info("HUD 建議模式啟動（preflop 圖表 / postflop OCR+solver）")
    print("✓ HUD 已啟動(透明置頂、可拖曳)。點 HUD 後按 Esc 或 Ctrl+C 結束")
    try:
        hud.mainloop()
    finally:
        stop["v"] = True
        cam.release()


if __name__ == "__main__":
    default_weights = Path(__file__).resolve().parent.parent / "weights" / "best.pt"
    run_advisor_hud(str(default_weights))
