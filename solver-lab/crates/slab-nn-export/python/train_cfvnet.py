#!/usr/bin/env python3
"""Tier B CFVnet 訓練 + ONNX 匯出骨架(M-B1)。

讀 `slab-nn-export` 產出的 `<prefix>.bin` + `<prefix>.json` → 訓練 river CFVnet → 匯出 ONNX。
**這支腳本是骨架**:在有 PyTorch/CUDA 的機器上可直接跑;Rust 端不依賴它。

────────────────────────────────────────────────────────────────────────────
資料格式(manifest schema "slab-nn-export/v1")
  flat little-endian f32,每筆 RECORD_FLOATS = input_dim + 2*output_dim = 5572 個 float:
    x[0           : 2920]   = PBS 輸入(input_dim)
    y[2920        : 4246]   = Y_oop = 每手 CFV ÷ pot(output_dim=1326)
    y[4246        : 5572]   = Y_ip
  PBS 段(x)細節見 slab-nn/src/pbs.rs:r_oop[1326] + r_ip[1326] + board[5*52] + street[3]
            + position[2] + pot_frac + spr + rake。

**記憶體**:以 `np.memmap` 對 `.bin` 做**惰性映射**(不整包載入 RAM)→ 支援**遠大於 RAM** 的資料集
  (1M 樣本 = 22GB > 31GB RAM 的整包載入會 OOM)。標準化統計**串流**算、每 batch 由 memmap **按需 gather**。
  小資料集靠 OS page cache 等同 in-RAM(零額外成本)。

────────────────────────────────────────────────────────────────────────────
go/no-go 裁決(2026-06-16,使用者):**主關卡是 TB-2 exploitability,不是這裡的裸 RMSE。**
  把訓練好的 CFVnet 邊界值 splice 進 Rust 端 river DDLS → 量結果策略對精確 Tier A+ 解的
  可剝削度 / local-BR gap ≤ 2% pot(尺度無關)。
  本腳本的 RMSE 僅「訓練進度信號」→ 故同時印**相對 RMSE(÷標籤 std)**,因 per-hand CFV÷pot
  量級僅 ~±0.01 pot(`expected_value_per_hand` 已 ÷num_combinations,非 DeepStack 的 O(pot))。
  → 目標 ONNX 直接輸出 CFV-尺度預測(de-standardization 已 bake 進模型),供 Rust `ort` 推論。
  **經驗(2026-06-16)**:10k 樣本 rel-RMSE 卡 1.0(均值預測器);300k → 0.83 且未收斂 → 瓶頸是資料量。

────────────────────────────────────────────────────────────────────────────
用法
  pip install torch numpy onnx onnxruntime
  python train_cfvnet.py --data ../../../data/river_train_1m --epochs 200 --out cfvnet_1m
產出:<out>.pt(checkpoint)、<out>.onnx(自含 de-standardization → 輸出 CFV 尺度)。

決定性推論(study UI;設計書 §3.4.8 / H8):Rust 端用 CPU EP 或 deterministic cuDNN + 關 TF32
+ 固定 (spot, model_hash) 快取;ONNX 只含 GEMM/LayerNorm/GELU(無隨機),本身決定性。
"""

import argparse
import json
import math
import sys

# Windows console 預設 cp950 → 中文與 '«' 等字元 print 會 UnicodeEncodeError(訓練跑完最後一行崩潰、
# 中文輸出亂碼)。強制 stdout/stderr 走 utf-8(Py3.7+;失敗則略過)。
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as e:  # 骨架:torch 缺席時給清楚指引而非堆疊追蹤
    raise SystemExit("需要 PyTorch:`pip install torch numpy`") from e


# ── 資料(memmap,不整包載入)────────────────────────────────────────────────
def read_manifest(prefix: str) -> dict:
    with open(prefix + ".json", "r", encoding="utf-8") as f:
        m = json.load(f)
    assert m["dtype"] == "f32" and m["byte_order"] == "little_endian"
    return m


def open_memmap(prefix: str, manifest: dict):
    """惰性映射整個 `.bin`(`mode='r'`;行按需讀 → 支援 >RAM 資料集)。回 `(mm[N, rec], N)`。"""
    rec = manifest["record_floats"]
    mm = np.memmap(prefix + ".bin", dtype="<f4", mode="r")
    assert mm.size % rec == 0, f"{prefix}.bin 大小非 record_floats={rec} 的整數倍"
    n = mm.size // rec
    if n != manifest["num_samples"]:
        print(f"[warn] manifest num_samples={manifest['num_samples']} != 實際 {n}")
    return mm.reshape(n, rec), n


def streaming_label_stats(mm, idx, in_dim, out2, chunk):
    """串流(分塊)算 train Y 的 per-column mean/std + 全域 scalar std(供標準化 + rel-RMSE 分母)。
    避免把 (N, out2) 全載入 RAM(1M×2652×4 ≈ 10GB)。float64 累積防數值漂移。"""
    n = len(idx)
    s1 = np.zeros(out2, dtype=np.float64)
    s2 = np.zeros(out2, dtype=np.float64)
    for st in range(0, n, chunk):
        rows = np.asarray(mm[idx[st : st + chunk], in_dim:], dtype=np.float64)
        s1 += rows.sum(axis=0)
        s2 += (rows * rows).sum(axis=0)
    mean = s1 / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    std = np.sqrt(var)
    tot_n = float(n) * out2
    tot_mean = s1.sum() / tot_n
    label_std = math.sqrt(max(s2.sum() / tot_n - tot_mean * tot_mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32), label_std


# ── 模型 ────────────────────────────────────────────────────────────────────
class CfvNet(nn.Module):
    """MLP(LayerNorm + GELU)。輸出層 bake de-standardization → 直接吐 CFV 尺度。

    y_mean / y_std 為 registered buffer(從訓練集算)→ ONNX 自含,Rust 端無需再反正規化。
    訓練時用 `forward(x, raw=True)` 取標準化空間預測;推論/匯出用 `forward(x)` 取 CFV 尺度。
    """

    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int,
                 y_mean: torch.Tensor, y_std: torch.Tensor):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU()]
            d = width
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(d, out_dim)
        # de-standardization buffers(非可訓練)
        self.register_buffer("y_mean", y_mean)
        self.register_buffer("y_std", y_std)

    def forward(self, x, raw: bool = False):
        z = self.head(self.backbone(x))  # 標準化空間
        if raw:
            return z
        return z * self.y_std + self.y_mean  # CFV 尺度


# ── 零和投影(可選;DeepStack §3.1.4 均勻純量版,預設不啟用)──────────────────
def zero_sum_project(x: np.ndarray, cfv_oop: np.ndarray, cfv_ip: np.ndarray,
                     n_combos: int = 1326):
    """uniform-scalar 零和修正:G_p=Σ range_p·v_p、error=(G1+G2)/2、各手 v_p -= error。
    rake=0 時遊戲零和;此投影縮小違反量。**PoC 預設不套**(留作 Rust DDLS 端或後續強化)。
    """
    r_oop = x[:, 0:n_combos]
    r_ip = x[:, n_combos:2 * n_combos]
    g1 = (r_oop * cfv_oop).sum(axis=1, keepdims=True)
    g2 = (r_ip * cfv_ip).sum(axis=1, keepdims=True)
    err = 0.5 * (g1 + g2)
    return cfv_oop - err, cfv_ip - err


# ── 訓練 ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Tier B river CFVnet 訓練 + ONNX 匯出(骨架;memmap)")
    ap.add_argument("--data", required=True, help="資料 prefix(讀 <prefix>.bin/.json)")
    ap.add_argument("--out", default="cfvnet", help="輸出 prefix(<out>.pt / <out>.onnx)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help=">0 則只取前 N 筆(快速 smoke)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stat-chunk", type=int, default=16384, help="標準化串流分塊列數")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--in-gpu", action="store_true",
                    help="整包載入資料→GPU 常駐(消 per-batch 磁碟 gather + H2D;適合 ≲12GB 資料,1M=22GB 勿用)")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast(MLP matmul ~1.5-2×;Ampere/Blackwell+)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    manifest = read_manifest(args.data)
    mm, n_total = open_memmap(args.data, manifest)
    in_dim = manifest["input_dim"]
    out2 = 2 * manifest["output_dim"]
    n = n_total if args.limit <= 0 else min(args.limit, n_total)
    print(f"資料(memmap):{n}/{n_total} 筆,X={in_dim},Y={out2}(schema {manifest['schema']})")

    # train/val split(決定性 shuffle;只存 int 索引,不複製資料)
    perm = np.random.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    dev = torch.device(args.device)
    in_gpu = args.in_gpu and dev.type == "cuda"

    # 資料常駐策略:--in-gpu → 整包搬上 GPU(消 per-batch 磁碟 gather + H2D);否則 memmap 按需 gather。
    X_gpu = Y_gpu = None
    if in_gpu:
        full = np.asarray(mm[:n])  # materialize n×rec f32 到 RAM(再上 GPU)
        X_gpu = torch.from_numpy(np.ascontiguousarray(full[:, :in_dim])).to(dev)
        Y_gpu = torch.from_numpy(np.ascontiguousarray(full[:, in_dim:])).to(dev)
        del full
        gb = (X_gpu.numel() + Y_gpu.numel()) * 4 / 1e9
        print(f"資料常駐 GPU:{gb:.1f} GB(X+Y);per-batch 零磁碟 I/O")

    # 標籤標準化統計(in_gpu → 直接 GPU 算 train-only;否則串流 over train。eps 防 always-zero combo std=0)
    if in_gpu:
        idx_t = torch.as_tensor(tr_idx, device=dev, dtype=torch.long)
        Ytr = Y_gpu[idx_t]
        y_mean = Ytr.mean(0).cpu()
        y_std = Ytr.std(0, unbiased=False).clamp_min(1e-8).cpu()
        label_std = float(Ytr.std(unbiased=False))
        del Ytr
    else:
        ym_np, ys_np, label_std = streaming_label_stats(mm, tr_idx, in_dim, out2, args.stat_chunk)
        ys_np = np.maximum(ys_np, 1e-8)
        y_mean = torch.from_numpy(ym_np)
        y_std = torch.from_numpy(ys_np)

    model = CfvNet(in_dim, out2, args.width, args.depth, y_mean, y_std).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    ymd, ysd = y_mean.to(dev), y_std.to(dev)

    def read_batch(idx_arr):
        if in_gpu:
            idx_t = torch.as_tensor(idx_arr, device=dev, dtype=torch.long)
            return X_gpu[idx_t], Y_gpu[idx_t]
        # memmap gather(sort → I/O 順序友善;batch 為集合,序不影響 SGD)→ 拷成連續 → GPU。
        rows = np.asarray(mm[np.sort(idx_arr)])
        xb = torch.from_numpy(rows[:, :in_dim]).to(dev)
        yb = torch.from_numpy(rows[:, in_dim:]).to(dev)
        return xb, yb

    use_amp = args.amp and dev.type == "cuda"
    best_rel = math.inf
    for ep in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(tr_idx)
        for st in range(0, len(tr_idx), args.batch):
            xb, yb = read_batch(tr_idx[st : st + args.batch])
            yb_std = (yb - ymd) / ysd
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model(xb, raw=True), yb_std)  # 標準化空間訓練(穩定)
            loss.backward()
            opt.step()

        # val(串流;單次前傳取 CFV 尺度,標準化空間誤差由反正規化導出)
        model.eval()
        se, se_std, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for st in range(0, len(val_idx), args.batch):
                xb, yb = read_batch(val_idx[st : st + args.batch])
                pred = model(xb)  # CFV 尺度
                se += float(((pred - yb) ** 2).sum())
                se_std += float((((pred - yb) / ysd) ** 2).sum())  # = 標準化空間平方誤差
                cnt += yb.numel()
        raw_rmse = math.sqrt(se / cnt)
        rel_rmse = raw_rmse / label_std if label_std > 0 else float("nan")
        std_rmse = math.sqrt(se_std / cnt)
        if rel_rmse < best_rel:
            best_rel = rel_rmse
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "manifest": manifest}, args.out + ".pt")
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"ep {ep:3d}  val 相對RMSE={rel_rmse:.4f}  raw RMSE={raw_rmse:.5f} pot  "
                  f"(標準化空間 RMSE={std_rmse:.4f})  best 相對RMSE={best_rel:.4f}")

    print(f"\n最佳 val 相對 RMSE = {best_rel:.4f}(裸 RMSE 僅進度信號;"
          f"go/no-go 看 Rust 端 TB-2 exploitability)")

    # ── ONNX 匯出(自含 de-standardization → 輸出 CFV 尺度)──
    model.eval()
    dummy = torch.zeros(1, in_dim, device=dev)
    torch.onnx.export(
        model, dummy, args.out + ".onnx",
        input_names=["pbs"], output_names=["cfv"],
        dynamic_axes={"pbs": {0: "batch"}, "cfv": {0: "batch"}},
        opset_version=17,
    )
    # 匯出後數值 sanity check:確認 .onnx 與 PyTorch 輸出一致 → de-standardization 確實 bake、
    # 且 torch.onnx.export 追蹤的是 forward(raw=False) 路徑(避免 signature 歧義靜默匯出標準化空間模型)。
    try:
        import onnxruntime as ort_rt

        sess = ort_rt.InferenceSession(args.out + ".onnx", providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {sess.get_inputs()[0].name: dummy.detach().cpu().numpy()})[0]
        with torch.no_grad():
            torch_out = model(dummy).cpu().numpy()
        max_diff = float(np.abs(onnx_out - torch_out).max())
        print(f"ONNX vs PyTorch max abs diff = {max_diff:.2e}(應 « 1e-3 → de-standardization 正確 bake)")
        assert max_diff < 1e-3, f"ONNX/PyTorch 輸出不符(max diff {max_diff:.2e})→ 匯出 bake 失效?"
    except ImportError:
        print("(未裝 onnxruntime → 跳過 ONNX/PyTorch 數值對比;建議 pip install onnxruntime 以驗 bake)")
    print(f"已寫 {args.out}.pt 與 {args.out}.onnx(輸出 [batch, {out2}] = cfv_oop|cfv_ip)")
    print("Rust 端:cfv[:1326]=Y_oop、cfv[1326:]=Y_ip(均 ÷pot 尺度);study 推論用 CPU EP。")


if __name__ == "__main__":
    main()
