"""
vision/train_yolo.py
用 ultralytics 訓練 N8 卡牌偵測 YOLO(52 類)。需 torch GPU。

訓練完成後權重在 runs/<name>/weights/best.pt;可用 detect_yolo 推論,
或匯出 ONNX:  YOLO('best.pt').export(format='onnx')  → 執行期跑 onnxruntime-GPU(輕量)。

效能旋鈕與實測(2026-06,RTX 5070 Ti 16G / Windows / Py3.9):
  - workers=0  : **預設且必須**。此機台 workers>0 會崩潰:
                 `cache='ram'` + 多進程 spawn 要把整個 RAM 快取 pickle 給 worker
                 → `_pickle.UnpicklingError: pickle data was truncated` / `OSError 22`。
                 故 Windows + cache='ram' 一律 workers=0(序列載入)。
                 (未測選項:cache='disk' + workers>0 或許可繞過,屬日後實驗。)
  - batch=16   : 預設。imgsz=960 下 VRAM 上限約 16(auto-batch `-1` 只給 11、更慢),
                 16 已是此卡甜蜜點(cp2 實證可跑)。
  - cache='ram': 影像快取 RAM(預設),省每 epoch 解碼。
  - amp=True   : 混合精度(預設),省 VRAM、提速。
  - 真要更快只剩降 imgsz(犧牲小牌精度),不建議。

用法:
  PYTHONPATH=. python -m vision.train_yolo --data C:/pokersolver/realset/cp_dataset/data.yaml \
      --name n8real_cp3 --epochs 80
"""
import argparse


def train(data: str, model: str = "yolo11n.pt", epochs: int = 60,
          imgsz: int = 960, batch: int = 16, name: str = "n8cards",
          workers: int = 0, cache="ram", patience: int = 15,
          device: int = 0, amp: bool = True):
    from ultralytics import YOLO
    m = YOLO(model)
    m.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,          # -1 = 自動批次(吃滿 ~60% VRAM)
        device=device,
        project="C:/pokersolver/runs",
        name=name,
        patience=patience,
        workers=workers,      # 多進程預取;Windows 卡住就設 0
        cache=cache,          # 'ram'/'disk'/False
        amp=amp,              # 混合精度
        verbose=True,
        exist_ok=True,
    )
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="C:/pokersolver/dataset/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16, help="預設 16(此卡甜蜜點);-1=自動批次(較慢)")
    ap.add_argument("--name", default="n8cards")
    ap.add_argument("--workers", type=int, default=0, help="預設 0;此機 workers>0 + cache=ram 會崩,勿改")
    ap.add_argument("--cache", default="ram", help="'ram'/'disk'/False")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true", help="關閉混合精度")
    args = ap.parse_args()
    cache = False if str(args.cache).lower() in ("false", "0", "none") else args.cache
    train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.name,
          workers=args.workers, cache=cache, patience=args.patience,
          device=args.device, amp=not args.no_amp)
