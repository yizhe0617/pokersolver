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
  載入:  np.fromfile(bin, dtype='<f4').reshape(-1, RECORD_FLOATS)
  PBS 段(x)細節見 slab-nn/src/pbs.rs:r_oop[1326] + r_ip[1326] + board[5*52] + street[3]
            + position[2] + pot_frac + spr + rake。

────────────────────────────────────────────────────────────────────────────
go/no-go 裁決(2026-06-16,使用者):**主關卡是 TB-2 exploitability,不是這裡的裸 RMSE。**
  把訓練好的 CFVnet 邊界值 splice 進 Rust 端 river DDLS → 量結果策略對精確 Tier A+ 解的
  可剝削度 / local-BR gap ≤ 2% pot(尺度無關)。
  本腳本的 RMSE 僅「訓練進度信號」→ 故同時印**相對 RMSE(÷標籤 std)**,因 per-hand CFV÷pot
  量級僅 ~±0.01 pot(`expected_value_per_hand` 已 ÷num_combinations,非 DeepStack 的 O(pot))。
  → 目標 ONNX 直接輸出 CFV-尺度預測(de-standardization 已 bake 進模型),供 Rust `ort` 推論。

────────────────────────────────────────────────────────────────────────────
用法
  pip install torch numpy
  python train_cfvnet.py --data ../../../data/river_train --epochs 100 --out cfvnet
產出:<out>.pt(checkpoint)、<out>.onnx(自含 de-standardization → 輸出 CFV 尺度)。

決定性推論(study UI;設計書 §3.4.8 / H8):Rust 端用 CPU EP 或 deterministic cuDNN + 關 TF32
+ 固定 (spot, model_hash) 快取;ONNX 只含 GEMM/LayerNorm/GELU(無隨機),本身決定性。
"""

import argparse
import json
import math
import os

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as e:  # 骨架:torch 缺席時給清楚指引而非堆疊追蹤
    raise SystemExit("需要 PyTorch:`pip install torch numpy`") from e


# ── 資料載入 ────────────────────────────────────────────────────────────────
def load_dataset(prefix: str):
    """讀 <prefix>.json + <prefix>.bin → (X[N,input_dim], Y[N,2*output_dim], manifest)。"""
    with open(prefix + ".json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert manifest["dtype"] == "f32" and manifest["byte_order"] == "little_endian"
    rec = manifest["record_floats"]
    in_dim = manifest["input_dim"]
    flat = np.fromfile(prefix + ".bin", dtype="<f4")
    assert flat.size % rec == 0, f"{prefix}.bin 大小非 record_floats={rec} 的整數倍"
    data = flat.reshape(-1, rec)
    if data.shape[0] != manifest["num_samples"]:
        print(f"[warn] manifest num_samples={manifest['num_samples']} != 實際 {data.shape[0]}")
    x = data[:, :in_dim]
    y = data[:, in_dim:]
    return x, y, manifest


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
    ap = argparse.ArgumentParser(description="Tier B river CFVnet 訓練 + ONNX 匯出(骨架)")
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
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_np, y_np, manifest = load_dataset(args.data)
    if args.limit > 0:
        x_np, y_np = x_np[: args.limit], y_np[: args.limit]
    in_dim = manifest["input_dim"]
    out_dim = 2 * manifest["output_dim"]
    print(f"資料:{x_np.shape[0]} 筆,X={in_dim},Y={out_dim}(schema {manifest['schema']})")

    # train/val split(決定性 shuffle)
    n = x_np.shape[0]
    perm = np.random.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    # 標籤標準化統計(僅用訓練集;eps 防 always-zero combo 的 std=0)
    y_mean = y_tr.mean(dim=0)
    y_std = y_tr.std(dim=0).clamp_min(1e-8)
    # 訓練進度信號:相對 RMSE 的分母 = 全標籤 std(尺度無關門檻基準)
    label_std = float(y_tr.std().item())

    dev = torch.device(args.device)
    model = CfvNet(in_dim, out_dim, args.width, args.depth, y_mean, y_std).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch,
                           shuffle=True, drop_last=False)
    x_val_d, y_val_d = x_val.to(dev), y_val.to(dev)
    y_val_std = ((y_val_d - y_mean.to(dev)) / y_std.to(dev))

    best_rel = math.inf
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            yb_std = (yb - y_mean.to(dev)) / y_std.to(dev)
            opt.zero_grad()
            pred_std = model(xb, raw=True)        # 標準化空間訓練(穩定)
            loss = loss_fn(pred_std, yb_std)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_cfv = model(x_val_d)             # CFV 尺度
            raw_rmse = torch.sqrt(((pred_cfv - y_val_d) ** 2).mean()).item()
            rel_rmse = raw_rmse / label_std if label_std > 0 else float("nan")
            pred_std = model(x_val_d, raw=True)
            std_rmse = torch.sqrt(((pred_std - y_val_std) ** 2).mean()).item()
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
    print(f"已寫 {args.out}.pt 與 {args.out}.onnx(輸出 [batch, {out_dim}] = cfv_oop|cfv_ip)")
    print("Rust 端:cfv[:1326]=Y_oop、cfv[1326:]=Y_ip(均 ÷pot 尺度);study 推論用 CPU EP。")


if __name__ == "__main__":
    main()
