"""
vision/detect_yolo.py
執行期推論:用訓練好的 YOLO 偵測整張串流畫面所有卡牌(框+類別),
再依牌桌位置歸組為各桌的 hero / board。

可載 .pt(需 torch)或 .onnx(onnxruntime,輕量)。偵測本身 scale/版面無關,
不靠固定 band;歸組只用「卡在哪張桌、在桌的上中或底部」這種相對位置。

SAHI 模式(detect_tables_sahi):
  把每桌 crop 切成重疊小塊(預設 416×416、50% overlap)各自推論,
  再以 cross-label NMS 合併框 → 讓約 30px 的小英雄牌相對放大,
  解決全圖單次推論時小牌信心不足、被 NMS 壓掉的問題。
  ry 以桌框高度(table_h)為分母,避免 pad 擴展使 hero 門檻偏移。

兩階段模式(detect_tables_two_stage):【推薦】
  Stage 1:imgsz=1280 全桌 crop → 穩定抓 board + 偶有一張 hero。
  Stage 2:對每個高信心 hero 框用「canvas 放大」精辨;再對推斷的配對位置
           (向左一個卡寬)同樣 canvas 偵測 → 抓到被遮擋/過小的第二張 hero。
  優點:不靠固定 ROI、不重訓模型、對多桌天然 scale。
  核心發現:96×104px 的 6c 卡片在 480×480 綠背景畫布中 conf=0.98(直接推論 conf≈0)。
"""
from typing import List, Dict, Tuple, Optional

import numpy as np

from capture.stream_reader import segment_tables

# ---------- SAHI 工具函式 ----------

def _iou(a: Tuple, b: Tuple) -> float:
    """計算兩個框 (lab, conf, x1, y1, x2, y2) 的 IoU。"""
    ix1 = max(a[2], b[2]); iy1 = max(a[3], b[3])
    ix2 = min(a[4], b[4]); iy2 = min(a[5], b[5])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (a[4]-a[2])*(a[5]-a[3]) + (b[4]-b[2])*(b[5]-b[3]) - inter
    return inter / ua if ua > 0 else 0.0


def _nms_cross(dets: List[Tuple], iou_thresh: float = 0.45) -> List[Tuple]:
    """Cross-label NMS:高信心框壓掉任何與它 IoU > thresh 的框(不限同類)。"""
    dets = sorted(dets, key=lambda d: -d[1])
    kept: List[Tuple] = []
    suppressed: set = set()
    for i, d in enumerate(dets):
        if i in suppressed:
            continue
        kept.append(d)
        for j in range(i + 1, len(dets)):
            if j not in suppressed and _iou(d, dets[j]) > iou_thresh:
                suppressed.add(j)
    return kept


def _pick_best(cards: List[Tuple]) -> List[Tuple]:
    """相同 label 留最高 conf 的一張;依 x 由左到右排序。"""
    best: Dict[str, Tuple] = {}
    for cx, lab, conf in cards:
        if lab not in best or conf > best[lab][1]:
            best[lab] = (cx, conf)
    return sorted([(cx, lab) for lab, (cx, conf) in best.items()], key=lambda t: t[0])


class CardYOLO:
    def __init__(self, weights: str, conf: float = 0.45, imgsz: int = 960):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame: np.ndarray) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        """回傳 [(label, conf, (x,y,w,h)), ...](label 如 'Kd')。"""
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=0, verbose=False)[0]
        names = r.names
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            out.append((names[int(b.cls[0])], float(b.conf[0]), (x1, y1, x2 - x1, y2 - y1)))
        return out

    def count_opponents(self, table_bgr: np.ndarray, conf: float = 0.45,
                        imgsz: int = 1920, exclude_hero: bool = True) -> Tuple[int, list]:
        """數對手「卡背對」(class 'back')→ 回 (對手數, [confidences])。
        供 multiway 判斷活躍人數。back(成對)比單牌大,需 imgsz≥1920 才偵得到(1280 全漏)。
        模型須為含 'back' 類別的 53 類權重(cp4+)。
        exclude_hero:排除底部中央(hero 自己的明牌偶被誤判成 back),避免 opp 多算。"""
        if "back" not in getattr(self.model, "names", {}).values():
            return 0, []
        H, W = table_bgr.shape[:2]
        r = self.model.predict(table_bgr, conf=conf, imgsz=imgsz, device=0, verbose=False)[0]
        names = r.names
        confs = []
        for b in r.boxes:
            if names[int(b.cls[0])] != "back":
                continue
            if exclude_hero:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                if cy > 0.70 and 0.30 < cx < 0.70:   # hero 區(底部中央 face-up)→ 不算對手
                    continue
            confs.append(float(b.conf[0]))
        return len(confs), confs

    def _detect_sahi_on_crop(
        self,
        crop: np.ndarray,
        table_h: int,
        tile_size: int = 416,
        overlap: float = 0.5,
        sahi_conf: float = 0.35,
        sahi_imgsz: int = 640,
        hero_ry: float = 0.45,
        board_ry_lo: float = 0.18,
        nms_iou: float = 0.45,
    ) -> Tuple[List[str], List[str]]:
        """SAHI 核心:在單桌 crop 內切片推論 + NMS → (board_labels, hero_labels)。

        Args:
            crop:       桌框 crop(含底部 pad)。
            table_h:    原始桌框高度(不含 pad),用於 ry 門檻計算。
            tile_size:  方形切片邊長(預設 416)。
            overlap:    切片重疊比例(預設 0.5)。
            sahi_conf:  切片推論的信心門檻(可低於全圖 conf)。
            sahi_imgsz: 切片推論的 imgsz。
            hero_ry:    hero 區起始 ry(以 table_h 為分母),預設 0.45。
            board_ry_lo:board 區起始 ry,預設 0.18。
            nms_iou:    cross-label NMS 的 IoU 門檻。
        Returns:
            (board_labels, hero_labels) 均由左到右排序。
        """
        ch, cw = crop.shape[:2]
        stride = max(1, int(tile_size * (1 - overlap)))

        # 產生 tile 起始座標;最後一個 tile 確保完整覆蓋邊緣
        def _tile_starts(total: int, tile: int, st: int) -> List[int]:
            starts = list(range(0, max(1, total - tile + 1), st))
            if total >= tile and (not starts or starts[-1] + tile < total):
                starts.append(total - tile)
            elif not starts:
                starts = [0]
            return starts

        all_dets: List[Tuple] = []
        for ty in _tile_starts(ch, tile_size, stride):
            for tx in _tile_starts(cw, tile_size, stride):
                tile = crop[ty:min(ch, ty + tile_size), tx:min(cw, tx + tile_size)]
                r = self.model.predict(
                    tile, conf=sahi_conf, imgsz=sahi_imgsz, device=0, verbose=False
                )[0]
                for b in r.boxes:
                    bx1, by1, bx2, by2 = [int(v) for v in b.xyxy[0].tolist()]
                    lab = r.names[int(b.cls[0])]
                    conf = float(b.conf[0])
                    # 轉回 crop 座標
                    all_dets.append((lab, conf, tx + bx1, ty + by1, tx + bx2, ty + by2))

        final = _nms_cross(all_dets, iou_thresh=nms_iou)

        TOP_BORDER = 2  # detect_tables 對桌框加的 2px 上邊框
        hero_raw: List[Tuple] = []
        board_raw: List[Tuple] = []
        for lab, conf, cx1, cy1, cx2, cy2 in final:
            cy = (cy1 + cy2) / 2.0
            ry = (cy - TOP_BORDER) / max(1, table_h)
            cx = (cx1 + cx2) / 2.0
            if ry >= hero_ry:
                hero_raw.append((cx, lab, conf))
            elif ry >= board_ry_lo:
                board_raw.append((cx, lab, conf))

        board_pairs = _pick_best(board_raw)
        hero_pairs = _pick_best(hero_raw)

        board_labels = [lab for _, lab in board_pairs]
        # 取底部最多 2 張(y 最大):先按 ry 排,取後兩張再重排 x
        hero_by_x = [lab for _, lab in hero_pairs][:2]

        return board_labels, hero_by_x

    def detect_tables(self, frame: np.ndarray) -> List[Dict]:
        """**逐桌裁切後再辨識**(對齊單桌訓練資料)→ 各桌分 hero/board。
        比 group_by_table(整張偵測再分配)穩:模型只看單桌、尺度與訓練一致。"""
        from capture.stream_reader import segment_tables
        H, W = frame.shape[:2]
        boxes = segment_tables(frame) or [(0, 0, W, H)]
        out = []
        for (x, y, w, h) in boxes:
            pad = int(h * 0.12)
            x0, x1 = max(0, x - 2), min(W, x + w + 2)
            y0, y1 = max(0, y - 2), min(H, y + h + pad)
            crop = frame[y0:y1, x0:x1]
            ch = max(1, crop.shape[0])
            hero, board = [], []
            for lab, c, (dx, dy, dw, dh) in self.detect(crop):
                ry = (dy + dh / 2.0) / ch
                gx = x0 + dx
                if 0.32 <= ry < 0.62:
                    hero.append((gx, lab, ry))
                elif 0.08 <= ry < 0.32:
                    board.append((gx, lab))
            hero2 = sorted(hero, key=lambda t: -t[2])[:2]      # 底部最多 2 張當英雄
            out.append({
                "box": (x, y, w, h),
                "hero": [l for gx, l, ry in sorted(hero2)],
                "board": [l for gx, l in sorted(board)],
            })
        return out

    def detect_tables_sahi(
        self,
        frame: np.ndarray,
        tile_size: int = 416,
        overlap: float = 0.5,
        sahi_conf: float = 0.35,
        sahi_imgsz: int = 640,
        hero_ry: float = 0.45,
    ) -> List[Dict]:
        """SAHI 版本:逐桌裁切 → 切片推論 + NMS → 分 hero/board。

        解決「英雄底牌過小(~30px)在全圖推論時漏偵」問題。
        tile_size=416 + overlap=0.5 → 每桌約 9 個 tile(816×777 crop),
        小牌在 tile 內佔比從 ~3% 升至 ~10%,信心顯著提升。

        多桌 scale:每桌獨立切片,桌越小 tile 數越少,GPU 負擔線性縮減。

        Parameters:
            frame:      完整串流畫面。
            tile_size:  切片邊長(px)。
            overlap:    重疊比例 [0, 1)。
            sahi_conf:  切片推論信心門檻(建議 0.30-0.40)。
            sahi_imgsz: 切片送入 YOLO 的 imgsz。
            hero_ry:    hero 區起始 ry(以桌框 h 為分母,預設 0.45)。
        Returns:
            List[Dict]: 同 detect_tables 格式,每桌含 box/hero/board。
        """
        H, W = frame.shape[:2]
        boxes = segment_tables(frame) or [(0, 0, W, H)]
        out = []
        for (x, y, w, h) in boxes:
            pad = int(h * 0.12)
            x0, x1 = max(0, x - 2), min(W, x + w + 2)
            y0, y1 = max(0, y - 2), min(H, y + h + pad)
            crop = frame[y0:y1, x0:x1]
            board_labels, hero_labels = self._detect_sahi_on_crop(
                crop=crop,
                table_h=h,
                tile_size=tile_size,
                overlap=overlap,
                sahi_conf=sahi_conf,
                sahi_imgsz=sahi_imgsz,
                hero_ry=hero_ry,
            )
            out.append({
                "box": (x, y, w, h),
                "hero": hero_labels,
                "board": board_labels,
            })
        return out


    # ---------- Two-stage 工具 ----------

    @staticmethod
    def _canvas_detect_patch(
        patch: np.ndarray,
        model,
        canvas_size: int = 480,
        imgsz: int = 640,
        conf: float = 0.25,
    ) -> List[Tuple[str, float]]:
        """把小卡片 patch 置中放入 canvas_size×canvas_size 綠色畫布後推論。

        核心原理:YOLO11n 在輸入影像中卡片太小時 feature map 格解析度不足,
        conf 趨近 0;置入大畫布後卡片佔比提升到約 20%,conf 可達 0.97+。
        綠色背景模擬訓練時的氈面環境,避免 domain shift。
        """
        import cv2
        ph, pw = patch.shape[:2]
        if ph == 0 or pw == 0:
            return []
        bg = np.full((canvas_size, canvas_size, 3), [40, 120, 40], dtype=np.uint8)
        cy_off = max(0, (canvas_size - ph) // 2)
        cx_off = max(0, (canvas_size - pw) // 2)
        bg[cy_off:cy_off + min(ph, canvas_size),
           cx_off:cx_off + min(pw, canvas_size)] = patch[:min(ph, canvas_size),
                                                         :min(pw, canvas_size)]
        r = model.predict(bg, conf=conf, imgsz=imgsz, device=0, verbose=False)[0]
        names = r.names
        return [(names[int(b.cls[0])], round(float(b.conf[0]), 3)) for b in r.boxes]

    def detect_tables_two_stage(
        self,
        frame: np.ndarray,
        pass1_imgsz: int = 1280,
        pass1_conf: float = 0.20,
        canvas_size: int = 480,
        canvas_imgsz: int = 640,
        canvas_conf: float = 0.25,
        hero_ry: float = 0.45,
        board_ry_lo: float = 0.15,
        hero_conf_min: float = 0.30,
        pair_trigger_conf: float = 0.55,
        hero_bh_min: int = 20,
        hero_bw_min: int = 40,
    ) -> List[Dict]:
        """兩階段小英雄牌偵測:解決被遮/過小導致單次推論漏抓的問題。

        Stage 1:全桌 crop 以 imgsz=1280 推論 → 穩定抓 board;有時抓到 hero 之一。
        Stage 2:
          a) 對每個 hero 框:canvas 放大精辨,確認/修正 label。
          b) 對「推斷配對位置」(向左一個卡寬)做 canvas 偵測 → 抓第二張。

        不靠固定 ROI、不重訓模型。多桌可 scale:每桌獨立兩階段,GPU 負擔線性。

        Parameters:
            frame:           完整串流畫面(BGR)。
            pass1_imgsz:     Stage 1 的 YOLO imgsz(預設 1280)。
            pass1_conf:      Stage 1 信心門檻(預設 0.20,低閾值擴大 hero 候選範圍)。
            canvas_size:     Stage 2 畫布邊長(預設 480)。
            canvas_imgsz:    Stage 2 YOLO imgsz(預設 640)。
            canvas_conf:     Stage 2 信心門檻(預設 0.25)。
            hero_ry:         hero 區起始 ry(相對 crop 高),預設 0.45。
            board_ry_lo:     board 區起始 ry,預設 0.15。
            hero_conf_min:   Stage 1 hero 框要進入 Stage 2 的最低 conf(預設 0.30)。
            pair_trigger_conf: 觸發配對推斷的最低 conf(預設 0.55,避免低信心假正)。
            hero_bh_min:     hero 框最小高度(px),過濾雜訊框(預設 20)。
            hero_bw_min:     hero 框最小寬度(px),過濾右邊緣細條雜訊(預設 40)。
        Returns:
            List[Dict] 同 detect_tables 格式:每桌含 box / hero / board。
        """
        import cv2
        H, W = frame.shape[:2]
        boxes = segment_tables(frame) or [(0, 0, W, H)]
        out = []

        for (x, y, w, h) in boxes:
            pad = int(h * 0.12)
            x0, x1 = max(0, x - 2), min(W, x + w + 2)
            y0, y1 = max(0, y - 2), min(H, y + h + pad)
            crop = frame[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if ch == 0 or cw == 0:
                out.append({"box": (x, y, w, h), "hero": [], "board": []})
                continue

            # ── Stage 1:全桌 crop 推論 ──────────────────────────────────────
            r1 = self.model.predict(
                crop, conf=pass1_conf, imgsz=pass1_imgsz, device=0, verbose=False
            )[0]
            names = r1.names
            board: List[str] = []
            hero_raw: List[Dict] = []

            for b in r1.boxes:
                x1b, y1b, x2b, y2b = [int(v) for v in b.xyxy[0].tolist()]
                ry = (y1b + y2b) / 2.0 / ch
                label = names[int(b.cls[0])]
                conf_v = float(b.conf[0])
                bh_px = y2b - y1b
                bw_px = x2b - x1b

                if label == "back":      # 對手卡背由 count_opponents 處理,不當公牌/英雄牌
                    continue
                if ry < 0.05 or ry > 0.95:
                    continue
                if ry >= hero_ry:
                    hero_raw.append({
                        "label": label, "conf": conf_v,
                        "x1": x1b, "y1": y1b, "x2": x2b, "y2": y2b,
                        "cx": (x1b + x2b) // 2, "bw": bw_px, "bh": bh_px, "ry": ry,
                    })
                elif ry >= board_ry_lo:
                    board.append(label)

            # 過濾 hero:尺寸合理(bh & bw 最小值)+ 最低信心 → 取信心最高 2 張
            hero_valid = [h for h in hero_raw
                          if h["bh"] >= hero_bh_min
                          and h["bw"] >= hero_bw_min
                          and h["conf"] >= hero_conf_min]
            hero_valid = sorted(hero_valid, key=lambda h: -h["conf"])[:2]

            # ── Stage 2a:canvas 精辨每個 hero 框 ────────────────────────────
            hero_final: List[Dict] = []
            seen_labels: set = set()

            for hc in hero_valid:
                patch = crop[hc["y1"]:hc["y2"], hc["x1"]:hc["x2"]]
                canvas_res = self._canvas_detect_patch(
                    patch, self.model, canvas_size, canvas_imgsz, canvas_conf
                )
                if canvas_res and canvas_res[0][0] != "back":
                    label_use, conf_use = canvas_res[0]
                else:
                    label_use, conf_use = hc["label"], hc["conf"]

                if label_use != "back" and label_use not in seen_labels:
                    hero_final.append({
                        "label": label_use, "cx": hc["cx"], "conf": conf_use,
                        "y1": hc["y1"], "y2": hc["y2"], "bw": hc["bw"], "bh": hc["bh"],
                        "source": "yolo+canvas",
                    })
                    seen_labels.add(label_use)

            # ── Stage 2b:配對推斷(向左一個卡寬找第二張 hero) ──────────────
            for hf in list(hero_final):
                if hf["conf"] < pair_trigger_conf:
                    continue  # 主牌信心不足 → 不推斷
                if len(hero_final) >= 2:
                    break  # 已有兩張 → 不需繼續

                bw_est = max(hf["bw"], 20)
                bh_est = max(hf["bh"], 20)
                pair_cx = hf["cx"] - int(bw_est * 1.05)
                if pair_cx < 0:
                    continue

                px0 = max(0, pair_cx - bw_est // 2 - 5)
                px1 = min(cw, pair_cx + bw_est // 2 + 5)
                py0 = max(0, hf["y1"] - 5)
                py1 = min(ch, hf["y2"] + 5)

                pair_patch = crop[py0:py1, px0:px1]
                canvas_pair = self._canvas_detect_patch(
                    pair_patch, self.model, canvas_size, canvas_imgsz, canvas_conf
                )
                if canvas_pair:
                    best_label, best_conf = max(canvas_pair, key=lambda t: t[1])
                    if best_label != "back" and best_label not in seen_labels:
                        hero_final.append({
                            "label": best_label, "cx": pair_cx,
                            "conf": best_conf, "source": "pair-inferred",
                        })
                        seen_labels.add(best_label)

            hero_labels = [h["label"] for h in sorted(hero_final, key=lambda h: h["cx"])]
            out.append({
                "box": (x, y, w, h),
                "hero": hero_labels,
                "board": sorted(board),
            })

        return out


def group_by_table(frame: np.ndarray,
                   dets: List[Tuple[str, float, Tuple[int, int, int, int]]]) -> List[Dict]:
    """把偵測到的卡依牌桌歸組,並分 hero(底部)/board(中央)。"""
    tables = segment_tables(frame)
    if not tables:                       # 單桌填滿整張畫面時綠氈分割會濾掉 → 整張當一桌
        H, W = frame.shape[:2]
        tables = [(0, 0, W, H)]
    results = []
    for (tx, ty, tw, th) in tables:
        hero, board = [], []
        for label, conf, (x, y, w, h) in dets:
            cx, cy = x + w / 2, y + h / 2
            if not (tx <= cx <= tx + tw and ty <= cy <= ty + th * 1.15):
                continue
            ry = (cy - ty) / th     # 卡中心在桌內的相對高度
            if 0.24 <= ry <= 0.58:
                board.append((cx, label))
            elif ry >= 0.66:
                hero.append((cx, label))
        hero = [l for _, l in sorted(hero)]
        board = [l for _, l in sorted(board)]
        results.append({"box": (tx, ty, tw, th), "hero": hero, "board": board})
    return results
