#!/usr/bin/env python3
"""Tier B CFVnet 訓練 + ONNX 匯出骨架(M-B1)。

讀 `slab-nn-export` 產出的一或多組 `<prefix>.bin` + `<prefix>.json` → 訓練 CFVnet → 匯出 ONNX。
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
  python train_cfvnet.py --data turn_exact turn_gpu250 --val-data turn_exact --out cfvnet_turn
產出:<out>.pt(checkpoint)、<out>.onnx(自含 de-standardization → 輸出 CFV 尺度)。

決定性推論(study UI;設計書 §3.4.8 / H8):Rust 端用 CPU EP 或 deterministic cuDNN + 關 TF32
+ 固定 (spot, model_hash) 快取;ONNX 只含 GEMM/LayerNorm/GELU(無隨機),本身決定性。
"""

import argparse
from bisect import bisect_right
import itertools
import json
import math
import os
import pickle
import sys
import warnings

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
    import torch.nn.functional as F
except ImportError as e:  # 骨架:torch 缺席時給清楚指引而非堆疊追蹤
    raise SystemExit("需要 PyTorch:`pip install torch numpy`") from e


# ── 資料(memmap,不整包載入)────────────────────────────────────────────────
MANIFEST_CONTRACT_FIELDS = (
    "schema", "input_dim", "output_dim", "record_floats", "dtype", "byte_order",
    "layout", "pot_normalized", "reach",
)


def _prefix_key(prefix: str) -> str:
    return os.path.normcase(os.path.abspath(prefix))


def read_manifest(prefix: str) -> dict:
    try:
        with open(prefix + ".json", "r", encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"無法讀取 manifest {prefix}.json: {e}") from e

    if not isinstance(m, dict):
        raise ValueError(f"manifest {prefix}.json 必須是 JSON object")
    required = set(MANIFEST_CONTRACT_FIELDS) | {"num_samples"}
    missing = sorted(required - m.keys())
    if missing:
        raise ValueError(f"manifest {prefix}.json 缺少欄位: {', '.join(missing)}")
    if m["schema"] != "slab-nn-export/v1":
        raise ValueError(f"manifest {prefix}.json schema 不支援: {m['schema']!r}")
    if m["dtype"] != "f32" or m["byte_order"] != "little_endian":
        raise ValueError(
            f"manifest {prefix}.json 必須為 little-endian f32; "
            f"實際 dtype={m['dtype']!r}, byte_order={m['byte_order']!r}"
        )
    for field in ("input_dim", "output_dim", "record_floats", "num_samples"):
        if not isinstance(m[field], int) or m[field] <= 0:
            raise ValueError(f"manifest {prefix}.json {field} 必須為正整數")
    expected_record = m["input_dim"] + 2 * m["output_dim"]
    if m["record_floats"] != expected_record:
        raise ValueError(
            f"manifest {prefix}.json record_floats={m['record_floats']} != "
            f"input_dim+2*output_dim={expected_record}"
        )
    if m["layout"] != ["x", "y_oop", "y_ip"]:
        raise ValueError(f"manifest {prefix}.json layout 不支援: {m['layout']!r}")
    if m["pot_normalized"] is not True:
        raise ValueError(f"manifest {prefix}.json 必須 pot_normalized=true")
    if m["reach"] != "unnormalized_initial_weights":
        raise ValueError(f"manifest {prefix}.json reach 契約不支援: {m['reach']!r}")
    if m.get("status") not in (None, "VALID"):
        raise ValueError(f"manifest {prefix}.json status invalid for training: {m['status']!r}")
    return m


def open_memmap(prefix: str, manifest: dict):
    """惰性映射整個 `.bin`(`mode='r'`;行按需讀 → 支援 >RAM 資料集)。回 `(mm[N, rec], N)`。"""
    rec = manifest["record_floats"]
    try:
        mm = np.memmap(prefix + ".bin", dtype="<f4", mode="r")
    except OSError as e:
        raise ValueError(f"無法讀取資料 {prefix}.bin: {e}") from e
    if mm.size % rec != 0:
        raise ValueError(f"{prefix}.bin 大小非 record_floats={rec} 的整數倍")
    n = mm.size // rec
    if n != manifest["num_samples"]:
        raise ValueError(
            f"{prefix}.bin 實際 records={n} != manifest num_samples={manifest['num_samples']}"
        )
    return mm.reshape(n, rec), n


def proportional_counts(sizes, limit):
    """依 shard 大小以 largest-remainder 分配 limit，並確保每 shard 至少一筆。"""
    sizes = np.asarray(sizes, dtype=np.int64)
    if sizes.ndim != 1 or len(sizes) == 0 or np.any(sizes <= 0):
        raise ValueError("shard sizes 必須是非空的正整數清單")
    target = min(int(limit), int(sizes.sum()))
    if target < len(sizes):
        raise ValueError(f"--limit={limit} 無法覆蓋 {len(sizes)} shards（每 shard 至少 1 筆）")

    raw = sizes.astype(np.float64) * target / sizes.sum()
    counts = np.floor(raw).astype(np.int64)
    counts[counts == 0] = 1
    while int(counts.sum()) > target:
        candidates = np.flatnonzero(counts > 1)
        i = max(candidates, key=lambda j: (counts[j] - raw[j], -int(j)))
        counts[i] -= 1
    while int(counts.sum()) < target:
        candidates = np.flatnonzero(counts < sizes)
        i = max(candidates, key=lambda j: (raw[j] - counts[j], -int(j)))
        counts[i] += 1
    return counts


class ShardedMemmap:
    """將多個 memmap 暴露為單一 global-index 資料集；只在批次讀取時複製 rows。"""

    def __init__(self, prefixes):
        self.prefixes = [str(p) for p in prefixes]
        if not self.prefixes:
            raise ValueError("至少需要一個 --data prefix")
        keys = [_prefix_key(p) for p in self.prefixes]
        if len(set(keys)) != len(keys):
            raise ValueError("--data 不可重複指定同一 prefix")

        self.manifests = [read_manifest(p) for p in self.prefixes]
        reference = self.manifests[0]
        for prefix, manifest in zip(self.prefixes[1:], self.manifests[1:]):
            mismatches = [
                f"{field}: {manifest[field]!r} != {reference[field]!r}"
                for field in MANIFEST_CONTRACT_FIELDS
                if manifest[field] != reference[field]
            ]
            if mismatches:
                raise ValueError(
                    f"manifest 契約不一致: {prefix}.json; " + "; ".join(mismatches)
                )

        opened = [open_memmap(p, m) for p, m in zip(self.prefixes, self.manifests)]
        self.memmaps = [item[0] for item in opened]
        self.sizes = np.asarray([item[1] for item in opened], dtype=np.int64)
        self.ends = np.cumsum(self.sizes)
        self.starts = self.ends - self.sizes
        self.total = int(self.ends[-1])
        self.record_floats = int(reference["record_floats"])
        self._prefix_to_shard = {key: i for i, key in enumerate(keys)}

    def shard_index(self, prefix):
        try:
            return self._prefix_to_shard[_prefix_key(prefix)]
        except KeyError as e:
            raise ValueError(f"--val-data {prefix!r} 必須同時出現在 --data") from e

    def row(self, global_index):
        i = int(global_index)
        if i < 0 or i >= self.total:
            raise IndexError(f"global index {i} 超出 [0, {self.total})")
        shard = bisect_right(self.ends, i)
        return self.memmaps[shard][i - self.starts[shard]]

    def read_rows(self, global_indices):
        indices = np.asarray(global_indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("global indices 必須為一維")
        if len(indices) == 0:
            return np.empty((0, self.record_floats), dtype=np.float32)
        if int(indices.min()) < 0 or int(indices.max()) >= self.total:
            raise IndexError(f"global indices 超出 [0, {self.total})")

        shard_ids = np.searchsorted(self.ends, indices, side="right")
        rows = np.empty((len(indices), self.record_floats), dtype=np.float32)
        for shard in np.unique(shard_ids):
            positions = np.flatnonzero(shard_ids == shard)
            local = indices[positions] - self.starts[shard]
            order = np.argsort(local)
            rows[positions[order]] = self.memmaps[shard][local[order]]
        return rows

    def select_indices(self, limit):
        if limit <= 0 or limit >= self.total:
            counts = self.sizes.copy()
        elif len(self.sizes) == 1:
            counts = np.asarray([min(int(limit), self.total)], dtype=np.int64)
        else:
            counts = proportional_counts(self.sizes, limit)
        selected = [
            self.starts[i] + np.arange(int(count), dtype=np.int64)
            for i, count in enumerate(counts)
        ]
        return selected, counts

    def checkpoint_summary(self, val_shard, selected_counts):
        fields = MANIFEST_CONTRACT_FIELDS + ("num_samples",)
        return {
            "prefixes": list(self.prefixes),
            "val_prefix": self.prefixes[val_shard],
            "shards": [
                {"prefix": prefix, "selected_samples": int(selected_counts[i]),
                 **{field: manifest[field] for field in fields}}
                for i, (prefix, manifest) in enumerate(zip(self.prefixes, self.manifests))
            ],
        }


def split_train_val(selected, val_shard, val_frac):
    """以指定 shard 產生 validation；其他 shards 全數保留在 train。"""
    multi_shard = len(selected) > 1
    if not (0.0 < val_frac < 1.0 or (multi_shard and val_frac == 1.0)):
        raise ValueError("--val-frac 必須介於 0 與 1 之間（多 shard 時可為 1.0）")
    val_rows = selected[val_shard]
    if val_frac == 1.0:
        if len(val_rows) < 1:
            raise ValueError("validation shard 至少需要 1 筆 selected rows")
        val_idx = np.random.permutation(val_rows)
        train_parts = [rows for i, rows in enumerate(selected) if i != val_shard]
        return np.concatenate(train_parts), val_idx
    if len(val_rows) < 2:
        raise ValueError("validation shard 至少需要 2 筆 selected rows，請提高 --limit")
    shuffled = np.random.permutation(val_rows)
    n_val = max(1, min(len(shuffled) - 1, int(len(shuffled) * val_frac)))
    val_idx = shuffled[:n_val]
    train_parts = [
        shuffled[n_val:] if i == val_shard else rows
        for i, rows in enumerate(selected)
    ]
    return np.concatenate(train_parts), val_idx


def streaming_label_stats(dataset, idx, in_dim, out2, chunk):
    """串流(分塊)算 Y 的 per-column mean/std + 全域 scalar std。
    避免把 (N, out2) 全載入 RAM(1M×2652×4 ≈ 10GB)。float64 累積防數值漂移。"""
    n = len(idx)
    s1 = np.zeros(out2, dtype=np.float64)
    s2 = np.zeros(out2, dtype=np.float64)
    for st in range(0, n, chunk):
        rows = np.asarray(dataset.read_rows(idx[st : st + chunk])[:, in_dim:], dtype=np.float64)
        s1 += rows.sum(axis=0)
        s2 += (rows * rows).sum(axis=0)
    mean = s1 / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    std = np.sqrt(var)
    tot_n = float(n) * out2
    tot_mean = s1.sum() / tot_n
    label_std = math.sqrt(max(s2.sum() / tot_n - tot_mean * tot_mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32), label_std


def current_data_label_stds(dataset, train_idx, val_idx, in_dim, out2, chunk):
    """Compute metric denominators from the current train/validation rows."""
    _, _, train_std = streaming_label_stats(dataset, train_idx, in_dim, out2, chunk)
    _, _, val_std = streaming_label_stats(dataset, val_idx, in_dim, out2, chunk)
    return train_std, val_std


def reachable_output_mask(x, output_dim=1326):
    """Map the two input reach halves to the two output CFV heads."""
    if x.shape[-1] < 2 * output_dim:
        raise ValueError("reachable mask requires both OOP/IP reach halves")
    return torch.cat((x[..., :output_dim] > 0, x[..., output_dim:2 * output_dim] > 0), dim=-1)


def masked_mse_sum_count(pred, target, mask):
    """Return reachable squared-error sum and active element count."""
    active = int(mask.sum().item())
    if active == 0:
        raise ValueError("reachable loss has zero active labels")
    diff = pred - target
    return (diff.masked_select(mask).square().sum(), active)


def summarize_validation_metrics(dense_se, dense_count, reachable_se, reachable_count,
                                 dense_std, reachable_std):
    """Summarize both validation populations and fail on empty denominators."""
    if dense_count <= 0:
        raise ValueError("dense validation population has zero labels")
    if reachable_count <= 0:
        raise ValueError("reachable validation population has zero active labels")
    dense_rmse = math.sqrt(dense_se / dense_count)
    reachable_rmse = math.sqrt(reachable_se / reachable_count)
    result = {
        "dense_rmse": dense_rmse,
        "dense_rel_rmse": dense_rmse / dense_std,
        "reachable_rmse": reachable_rmse,
        "reachable_rel_rmse": reachable_rmse / reachable_std,
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("validation metrics contain NaN/Inf")
    return result


def selected_metric(metrics, loss_mode):
    """Select the checkpoint metric without changing dense default behavior."""
    key = "reachable_rel_rmse" if loss_mode == "reachable" else "dense_rel_rmse"
    return metrics[key], key


def streaming_reachable_label_stats(dataset, idx, in_dim, output_dim, chunk,
                                    fallback_mean=None, fallback_std=None,
                                    return_meta=False):
    """Compute per-output stats over active reach labels only."""
    out2 = 2 * output_dim
    count = np.zeros(out2, dtype=np.int64)
    s1 = np.zeros(out2, dtype=np.float64)
    s2 = np.zeros(out2, dtype=np.float64)
    for st in range(0, len(idx), chunk):
        rows = np.asarray(dataset.read_rows(idx[st : st + chunk]))
        x = rows[:, :in_dim]
        y = np.asarray(rows[:, in_dim:], dtype=np.float64)
        active = np.concatenate((x[:, :output_dim] > 0, x[:, output_dim:2 * output_dim] > 0), axis=1)
        count += active.sum(axis=0, dtype=np.int64)
        s1 += np.where(active, y, 0.0).sum(axis=0)
        s2 += np.where(active, y * y, 0.0).sum(axis=0)
    total = int(count.sum())
    if total == 0:
        raise ValueError("reachable label population has zero active labels")
    active_cols = count > 0
    inactive_cols = ~active_cols
    if fallback_mean is None or fallback_std is None:
        if np.any(inactive_cols):
            raise ValueError("reachable label stats have zero-active output channels; fallback is required")
        mean = np.zeros(out2, dtype=np.float64)
        std = np.zeros(out2, dtype=np.float64)
        fallback_semantics = "none_all_channels_active"
    else:
        mean = np.asarray(fallback_mean, dtype=np.float64).copy()
        std = np.asarray(fallback_std, dtype=np.float64).copy()
        if mean.shape != (out2,) or std.shape != (out2,):
            raise ValueError("reachable fallback stats shape does not match output dimension")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0.0):
            raise ValueError("reachable fallback stats must be finite with positive std")
        fallback_semantics = "inactive_channels_use_fallback_stats"
    if np.any(active_cols):
        mean[active_cols] = s1[active_cols] / count[active_cols]
        active_var = np.maximum(
            s2[active_cols] / count[active_cols] - mean[active_cols] ** 2, 0.0
        )
        std[active_cols] = np.maximum(np.sqrt(active_var), 1e-8)
    # Inactive columns deliberately retain the supplied fallback mean/std.
    scalar_mean = s1.sum() / total
    scalar_std = math.sqrt(max(s2.sum() / total - scalar_mean * scalar_mean, 0.0))
    if not math.isfinite(scalar_std) or scalar_std <= 0.0:
        raise ValueError("reachable label std is non-positive")
    meta = {
        "active_label_count": total,
        "active_channel_count": int(active_cols.sum()),
        "inactive_channel_count": int(inactive_cols.sum()),
        "inactive_channel_fallback": fallback_semantics,
        "active_std_epsilon_floor": 1e-8,
        "active_std_epsilon_floor_count": int(
            np.count_nonzero(active_cols & (std <= 1e-8))
        ),
    }
    result = (mean.astype(np.float32), std.astype(np.float32), scalar_std)
    return (*result, meta) if return_meta else result


def raw_to_v_np(x: np.ndarray, y: np.ndarray, output_dim: int, spr_index: int):
    """Transform pot-normalized CFV y into scale-invariant v = y * rsum / (1 + spr)."""
    r0 = np.asarray(x[:, :output_dim], dtype=np.float64)
    r1 = np.asarray(x[:, output_dim:2 * output_dim], dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    spr = np.maximum(np.asarray(x[:, spr_index:spr_index + 1], dtype=np.float64), 0.0)
    rsum0 = r0.sum(axis=1, keepdims=True)
    rsum1 = r1.sum(axis=1, keepdims=True)
    scale = 1.0 + spr
    v0 = y64[:, :output_dim] * (rsum0 / scale)
    v1 = y64[:, output_dim:] * (rsum1 / scale)
    return np.concatenate((v0, v1), axis=1), rsum0, rsum1, spr


def raw_to_v_torch(x: torch.Tensor, y: torch.Tensor, output_dim: int, spr_index: int):
    """Torch counterpart of raw_to_v_np for GPU/CPU batch targets."""
    r0 = x[:, :output_dim]
    r1 = x[:, output_dim:2 * output_dim]
    spr = x[:, spr_index:spr_index + 1].clamp_min(0.0)
    one_plus_spr = 1.0 + spr
    inv_s0 = r0.sum(dim=-1, keepdim=True) / one_plus_spr
    inv_s1 = r1.sum(dim=-1, keepdim=True) / one_plus_spr
    return torch.cat((y[:, :output_dim] * inv_s0, y[:, output_dim:] * inv_s1), dim=-1)


def streaming_rsum_spr_stats(dataset, idx, in_dim: int, output_dim: int, chunk: int):
    """Compute scalar v-space and EV-space stats for --target-mode rsum_spr."""
    if in_dim < 2 * output_dim + 2:
        raise ValueError(
            f"rsum_spr stats require in_dim >= 2*output_dim+2 ({2 * output_dim + 2}), got {in_dim}"
        )
    out2 = 2 * output_dim
    spr_index = in_dim - 2
    dense_n = 0
    active_n = 0
    v_dense_s1 = 0.0
    v_dense_s2 = 0.0
    v_reach_s1 = 0.0
    v_reach_s2 = 0.0
    ev_reach_s1 = 0.0
    ev_reach_s2 = 0.0
    ch_count = np.zeros(out2, dtype=np.int64)

    for st in range(0, len(idx), chunk):
        rows = np.asarray(dataset.read_rows(idx[st : st + chunk]))
        x = rows[:, :in_dim]
        y = rows[:, in_dim:]
        v, _, _, spr = raw_to_v_np(x, y, output_dim, spr_index)
        active = np.concatenate(
            (x[:, :output_dim] > 0.0, x[:, output_dim:2 * output_dim] > 0.0), axis=1
        )
        dense_n += v.size
        v_dense_s1 += float(v.sum())
        v_dense_s2 += float((v * v).sum())

        ch_count += active.sum(axis=0, dtype=np.int64)
        active_blk = int(active.sum())
        if active_blk > 0:
            active_n += active_blk
            v_act = v[active]
            v_reach_s1 += float(v_act.sum())
            v_reach_s2 += float((v_act * v_act).sum())
            ev_act = (v * (1.0 + spr))[active]
            ev_reach_s1 += float(ev_act.sum())
            ev_reach_s2 += float((ev_act * ev_act).sum())

    if active_n == 0:
        raise ValueError("rsum_spr reachable label population has zero active labels")
    v_dense_mean = v_dense_s1 / dense_n
    v_dense_std = math.sqrt(max(v_dense_s2 / dense_n - v_dense_mean * v_dense_mean, 0.0))
    v_reach_mean = v_reach_s1 / active_n
    v_reach_std = math.sqrt(max(v_reach_s2 / active_n - v_reach_mean * v_reach_mean, 0.0))
    ev_reach_mean = ev_reach_s1 / active_n
    ev_reach_std = math.sqrt(max(ev_reach_s2 / active_n - ev_reach_mean * ev_reach_mean, 0.0))
    if not (math.isfinite(v_reach_std) and v_reach_std > 0.0 and math.isfinite(v_dense_std)):
        raise ValueError(f"rsum_spr label std invalid: dense={v_dense_std}, reach={v_reach_std}")

    active_cols = ch_count > 0
    mean_np = np.zeros(out2, dtype=np.float32)
    std_np = np.full(out2, max(v_reach_std, 1e-8), dtype=np.float32)
    stats = {
        "v_dense_std": v_dense_std,
        "v_reach_std": v_reach_std,
        "ev_reach_std": ev_reach_std,
        "active_label_count": active_n,
        "active_channel_count": int(active_cols.sum()),
        "inactive_channel_count": int((~active_cols).sum()),
    }
    return mean_np, std_np, stats


def raw_to_ev_np(x: np.ndarray, y: np.ndarray, output_dim: int):
    """Transform pot-normalized CFV y into reach-sum EV targets ev = y * rsum."""
    r0 = np.asarray(x[:, :output_dim], dtype=np.float64)
    r1 = np.asarray(x[:, output_dim:2 * output_dim], dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    rsum0 = r0.sum(axis=1, keepdims=True)
    rsum1 = r1.sum(axis=1, keepdims=True)
    ev0 = y64[:, :output_dim] * rsum0
    ev1 = y64[:, output_dim:] * rsum1
    return np.concatenate((ev0, ev1), axis=1), rsum0, rsum1


def raw_to_ev_torch(x: torch.Tensor, y: torch.Tensor, output_dim: int):
    """Torch counterpart of raw_to_ev_np for GPU/CPU batch targets."""
    r0 = x[:, :output_dim]
    r1 = x[:, output_dim:2 * output_dim]
    rsum0 = r0.sum(dim=-1, keepdim=True)
    rsum1 = r1.sum(dim=-1, keepdim=True)
    return torch.cat((y[:, :output_dim] * rsum0, y[:, output_dim:] * rsum1), dim=-1)


def streaming_rsum_ev_stats(dataset, idx, in_dim: int, output_dim: int, chunk: int):
    """Compute scalar EV-space and v-space stats for --target-mode rsum_ev."""
    if in_dim < 2 * output_dim + 2:
        raise ValueError(
            f"rsum_ev stats require in_dim >= 2*output_dim+2 ({2 * output_dim + 2}), got {in_dim}"
        )
    out2 = 2 * output_dim
    spr_index = in_dim - 2
    dense_n = 0
    active_n = 0
    ev_dense_s1 = 0.0
    ev_dense_s2 = 0.0
    ev_reach_s1 = 0.0
    ev_reach_s2 = 0.0
    v_reach_s1 = 0.0
    v_reach_s2 = 0.0
    ch_count = np.zeros(out2, dtype=np.int64)

    for st in range(0, len(idx), chunk):
        rows = np.asarray(dataset.read_rows(idx[st : st + chunk]))
        x = rows[:, :in_dim]
        y = rows[:, in_dim:]
        ev, _, _ = raw_to_ev_np(x, y, output_dim)
        spr = np.maximum(np.asarray(x[:, spr_index:spr_index + 1], dtype=np.float64), 0.0)
        active = np.concatenate(
            (x[:, :output_dim] > 0.0, x[:, output_dim:2 * output_dim] > 0.0), axis=1
        )
        dense_n += ev.size
        ev_dense_s1 += float(ev.sum())
        ev_dense_s2 += float((ev * ev).sum())

        ch_count += active.sum(axis=0, dtype=np.int64)
        active_blk = int(active.sum())
        if active_blk > 0:
            active_n += active_blk
            ev_act = ev[active]
            ev_reach_s1 += float(ev_act.sum())
            ev_reach_s2 += float((ev_act * ev_act).sum())
            v_act = (ev / (1.0 + spr))[active]
            v_reach_s1 += float(v_act.sum())
            v_reach_s2 += float((v_act * v_act).sum())

    if active_n == 0:
        raise ValueError("rsum_ev reachable label population has zero active labels")
    ev_dense_mean = ev_dense_s1 / dense_n
    ev_dense_std = math.sqrt(max(ev_dense_s2 / dense_n - ev_dense_mean * ev_dense_mean, 0.0))
    ev_reach_mean = ev_reach_s1 / active_n
    ev_reach_std = math.sqrt(max(ev_reach_s2 / active_n - ev_reach_mean * ev_reach_mean, 0.0))
    v_reach_mean = v_reach_s1 / active_n
    v_reach_std = math.sqrt(max(v_reach_s2 / active_n - v_reach_mean * v_reach_mean, 0.0))
    if not (math.isfinite(ev_reach_std) and ev_reach_std > 0.0 and math.isfinite(ev_dense_std)):
        raise ValueError(f"rsum_ev label std invalid: dense={ev_dense_std}, reach={ev_reach_std}")

    active_cols = ch_count > 0
    mean_np = np.zeros(out2, dtype=np.float32)
    std_np = np.full(out2, max(ev_reach_std, 1e-8), dtype=np.float32)
    stats = {
        "ev_dense_std": ev_dense_std,
        "ev_reach_std": ev_reach_std,
        "v_reach_std": v_reach_std,
        "active_label_count": active_n,
        "active_channel_count": int(active_cols.sum()),
        "inactive_channel_count": int((~active_cols).sum()),
    }
    return mean_np, std_np, stats


def build_poker_sym_tables(device: torch.device):
    """Precompute exact 24 suit permutations + 24 turn board-slot permutations for 2920-dim PBS."""
    perms = list(itertools.permutations(range(4)))
    card_gather = np.empty((24, 52), dtype=np.int64)
    combo_gather = np.empty((24, 1326), dtype=np.int64)

    pairs_lo = np.empty(1326, dtype=np.int64)
    pairs_hi = np.empty(1326, dtype=np.int64)
    idx = 0
    for c1 in range(52):
        for c2 in range(c1 + 1, 52):
            pairs_lo[idx] = c1
            pairs_hi[idx] = c2
            idx += 1

    for pi, perm in enumerate(perms):
        inv = [0] * 4
        for old_s, new_s in enumerate(perm):
            inv[new_s] = old_s
        for c_new in range(52):
            r_c, s_new = c_new // 4, c_new % 4
            card_gather[pi, c_new] = r_c * 4 + inv[s_new]
        c0 = card_gather[pi, pairs_lo]
        c1 = card_gather[pi, pairs_hi]
        a = np.minimum(c0, c1)
        b = np.maximum(c0, c1)
        combo_gather[pi] = a * (101 - a) // 2 + b - 1

    board4_perms = np.asarray(list(itertools.permutations(range(4))), dtype=np.int64)
    return {
        "card_gather": torch.as_tensor(card_gather, device=device, dtype=torch.long),
        "combo_gather": torch.as_tensor(combo_gather, device=device, dtype=torch.long),
        "board4_perms": torch.as_tensor(board4_perms, device=device, dtype=torch.long),
        "id4": torch.arange(4, device=device, dtype=torch.long),
    }


def augment_pbs_batch(xb: torch.Tensor, yb: torch.Tensor, tables: dict):
    """Apply exact per-sample suit permutation (24x) and turn board-slot permutation (24x)."""
    bs = xb.shape[0]
    dev = xb.device
    h = 1326
    perm_idx = torch.randint(0, 24, (bs,), device=dev)
    cg = tables["combo_gather"][perm_idx]
    bg = tables["card_gather"][perm_idx]

    r0 = torch.gather(xb[:, :h], 1, cg)
    r1 = torch.gather(xb[:, h : 2 * h], 1, cg)
    board = xb[:, 2 * h : 2 * h + 260].view(bs, 5, 52)
    board = torch.gather(board, 2, bg[:, None, :].expand(bs, 5, 52))

    # Street == Turn is encoded at PBS offset 2913 (2652 + 260 + 1).
    is_turn = xb[:, 2913] > 0.5
    bperm = tables["board4_perms"][torch.randint(0, 24, (bs,), device=dev)]
    slot_idx = torch.where(is_turn[:, None], bperm, tables["id4"][None, :])
    board4 = torch.gather(board[:, :4, :], 1, slot_idx[:, :, None].expand(bs, 4, 52))
    board = torch.cat((board4, board[:, 4:5, :]), dim=1).reshape(bs, 260)

    xb_aug = torch.cat((r0, r1, board, xb[:, 2 * h + 260 :]), dim=-1)
    y0 = torch.gather(yb[:, :h], 1, cg)
    y1 = torch.gather(yb[:, h : 2 * h], 1, cg)
    yb_aug = torch.cat((y0, y1), dim=-1)
    return xb_aug, yb_aug


def apply_hero_floor_aug(
    xb: torch.Tensor,
    output_dim: int,
    prob: float,
    drop_frac: float = 0.04,
    min_active: int = 16,
    eps_ratio: float = 1e-4,
):
    """Perturb <=4% of active hands per player to ddls hero-floor scale in input xb only.
    Returns (xb_pert, dropped_mask) with dropped_mask shape [B, 2 * output_dim]."""
    bs = xb.shape[0]
    dev = xb.device
    xb_pert = xb.clone()
    dropped_halves = []
    for p in range(2):
        lo = p * output_dim
        hi = lo + output_dim
        r = xb[:, lo:hi]
        active = r > 0.0
        cnt = active.sum(dim=-1, keepdim=True)
        apply_row = (torch.rand((bs, 1), device=dev) < prob) & (cnt >= min_active)
        cand = apply_row & active & (torch.rand_like(r) < drop_frac)
        too_many = cand.sum(dim=-1, keepdim=True) > (cnt * 0.15).clamp_min(1)
        cand = cand & (~too_many)
        mean_r = r.sum(dim=-1, keepdim=True) / cnt.clamp_min(1).to(r.dtype)
        eps = (eps_ratio * mean_r).clamp_min(1e-7)
        xb_pert[:, lo:hi] = torch.where(cand, eps, r)
        dropped_halves.append(cand)
    return xb_pert, torch.cat(dropped_halves, dim=-1)


# ── 模型 ────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    """Pre-LN residual block (ONNX opset 17 native)."""

    def __init__(self, width: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(width, width)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))


class CfvNet(nn.Module):
    """MLP / Pre-LN ResNet(LayerNorm + GELU)。輸出層 bake de-standardization → 直接吐 CFV 尺度。

    y_mean / y_std 為 registered buffer(從訓練集算)→ ONNX 自含,Rust 端無需再反正規化。
    訓練時用 `forward(x, raw=True)` 取標準化空間預測;推論/匯出用 `forward(x)` 取 CFV 尺度。
    """

    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int,
                 y_mean: torch.Tensor, y_std: torch.Tensor,
                 target_mode: str = "raw", zero_sum_head: bool = False,
                 arch: str = "mlp", rich_inputs: bool = False, dropout: float = 0.0,
                 input_mode: str = "basic"):
        super().__init__()
        if target_mode not in ("raw", "rsum_spr", "rsum_ev"):
            raise ValueError(f"unknown target_mode: {target_mode!r}")
        if arch not in ("mlp", "resnet"):
            raise ValueError(f"unknown arch: {arch!r}")
        if input_mode not in ("basic", "board_spr", "rich"):
            raise ValueError(f"unknown input_mode: {input_mode!r}")
        if rich_inputs:
            if input_mode == "board_spr":
                raise ValueError("cannot combine rich_inputs=True with input_mode='board_spr'")
            if input_mode == "basic":
                input_mode = "rich"
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if input_mode != "basic" and target_mode == "raw":
            raise ValueError(f"--input-mode {input_mode} requires --target-mode rsum_spr or rsum_ev")
        if zero_sum_head and target_mode not in ("rsum_spr", "rsum_ev"):
            raise ValueError("--zero-sum-head requires --target-mode rsum_spr or rsum_ev")
        if target_mode in ("rsum_spr", "rsum_ev"):
            if out_dim % 2 != 0:
                raise ValueError(f"{target_mode} requires even out_dim, got {out_dim}")
            if in_dim < out_dim + 2:
                raise ValueError(f"{target_mode} requires in_dim >= out_dim + 2, got {in_dim}")
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.output_dim = out_dim // 2
        self.spr_index = in_dim - 2
        self.target_mode = target_mode
        self.zero_sum_head = bool(zero_sum_head)
        self.arch = arch
        self.input_mode = input_mode
        self.rich_inputs = (input_mode == "rich")
        self.dropout = float(dropout)
        self.has_board_slots = (in_dim - out_dim) >= 268

        feat_dim = in_dim
        if self.input_mode == "rich":
            feat_dim += out_dim + 1 + (52 if self.has_board_slots else 0)
        elif self.input_mode == "board_spr":
            feat_dim += 1 + (52 if self.has_board_slots else 0)

        if arch == "mlp":
            layers = []
            d = feat_dim
            for _ in range(depth):
                layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU()]
                if self.dropout > 0.0:
                    layers.append(nn.Dropout(self.dropout))
                d = width
            self.backbone = nn.Sequential(*layers)
            self.head = nn.Linear(d, out_dim)
        else:
            self.in_proj = nn.Sequential(nn.Linear(feat_dim, width), nn.LayerNorm(width), nn.GELU())
            self.blocks = nn.ModuleList([ResBlock(width, self.dropout) for _ in range(depth)])
            self.final_norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, out_dim)
        # de-standardization buffers(非可訓練)
        self.register_buffer("y_mean", y_mean)
        self.register_buffer("y_std", y_std)

    def _encode(self, feat: torch.Tensor) -> torch.Tensor:
        if self.arch == "mlp":
            return self.head(self.backbone(feat))
        h = self.in_proj(feat)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.final_norm(h))

    def _build_normalized_inputs(self, x: torch.Tensor):
        h = self.output_dim
        r0 = x[:, :h]
        r1 = x[:, h : 2 * h]
        rest = x[:, 2 * h :]
        rsum0_raw = r0.sum(dim=-1, keepdim=True)
        rsum1_raw = r1.sum(dim=-1, keepdim=True)
        rsum0 = rsum0_raw.clamp_min(1e-8)
        rsum1 = rsum1_raw.clamp_min(1e-8)
        rhat0 = r0 / rsum0
        rhat1 = r1 / rsum1
        if self.input_mode == "rich":
            rmax0 = r0 / r0.amax(dim=-1, keepdim=True).clamp_min(1e-8)
            rmax1 = r1 / r1.amax(dim=-1, keepdim=True).clamp_min(1e-8)
            log_spr = torch.log1p(x[:, self.spr_index : self.spr_index + 1].clamp_min(0.0))
            parts = [rhat0, rhat1, rmax0, rmax1, log_spr]
            if self.has_board_slots:
                board_set = x[:, 2 * h : 2 * h + 260].reshape(-1, 5, 52).sum(dim=1)
                parts.append(board_set)
            parts.append(rest)
            x_norm = torch.cat(parts, dim=-1)
        elif self.input_mode == "board_spr":
            log_spr = torch.log1p(x[:, self.spr_index : self.spr_index + 1].clamp_min(0.0))
            parts = [rhat0, rhat1, log_spr]
            if self.has_board_slots:
                board_set = x[:, 2 * h : 2 * h + 260].reshape(-1, 5, 52).sum(dim=1)
                parts.append(board_set)
            parts.append(rest)
            x_norm = torch.cat(parts, dim=-1)
        else:
            x_norm = torch.cat((rhat0, rhat1, rest), dim=-1)
        return x_norm, r0, r1, rsum0_raw, rsum1_raw, rsum0, rsum1, rhat0, rhat1

    def _forward_normalized_space(self, x: torch.Tensor):
        x_norm, r0, r1, rsum0_raw, rsum1_raw, rsum0, rsum1, rhat0, rhat1 = (
            self._build_normalized_inputs(x)
        )
        z = self._encode(x_norm)
        if z.dtype != self.y_std.dtype:
            z = z.to(self.y_std.dtype)
        val = z * self.y_std + self.y_mean
        if self.zero_sum_head:
            h = self.output_dim
            val0 = val[:, :h]
            val1 = val[:, h:]
            err = 0.5 * (
                (rhat0 * val0).sum(dim=-1, keepdim=True)
                + (rhat1 * val1).sum(dim=-1, keepdim=True)
            )
            both_pos = ((rsum0_raw > 0.0) & (rsum1_raw > 0.0)).to(val.dtype)
            err = err * both_pos
            val = torch.cat((val0 - err, val1 - err), dim=-1)
        return val, z, r0, r1, rsum0_raw, rsum1_raw, rsum0, rsum1, rhat0, rhat1

    def _forward_rsum_spr_v(self, x: torch.Tensor):
        return self._forward_normalized_space(x)

    def forward(self, x, raw: bool = False):
        if self.target_mode == "raw":
            z = self._encode(x)  # 標準化空間
            if raw:
                return z
            return z * self.y_std + self.y_mean  # CFV 尺度

        val, z, r0, r1, rsum0_raw, rsum1_raw, rsum0, rsum1, _, _ = (
            self._forward_normalized_space(x)
        )
        if raw:
            return (val - self.y_mean) / self.y_std if self.zero_sum_head else z

        h = self.output_dim
        zero_s = torch.zeros_like(rsum0_raw)
        if self.target_mode == "rsum_spr":
            spr = x[:, self.spr_index : self.spr_index + 1].clamp_min(0.0)
            num = 1.0 + spr
        else:
            num = torch.ones_like(rsum0_raw)
        scale0 = torch.where(rsum0_raw > 0.0, num / rsum0, zero_s)
        scale1 = torch.where(rsum1_raw > 0.0, num / rsum1, zero_s)
        mask0 = (r0 > 0.0).to(val.dtype)
        mask1 = (r1 > 0.0).to(val.dtype)
        y0 = val[:, :h] * scale0 * mask0
        y1 = val[:, h:] * scale1 * mask1
        return torch.cat((y0, y1), dim=-1)


# ── 零和投影(可選;DeepStack §3.1.4 均勻純量版,預設不啟用)──────────────────
def load_init_checkpoint(path):
    """Load model/schema/stats only; optimizer state is intentionally ignored."""
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as e:
        raise ValueError(f"cannot load init checkpoint {path}: {e}") from e
    if not isinstance(checkpoint, dict):
        raise ValueError("init checkpoint must be a mapping")
    state = checkpoint.get("model")
    saved_args = checkpoint.get("args")
    manifest = checkpoint.get("manifest")
    if not isinstance(state, dict) or not isinstance(saved_args, dict) or not isinstance(manifest, dict):
        raise ValueError("init checkpoint requires model, args, and manifest metadata")
    architecture = checkpoint.get("effective_architecture")
    if isinstance(architecture, dict) and all(key in architecture for key in ("width", "depth")):
        architecture_source = architecture
    else:
        architecture_source = saved_args
    for key in ("width", "depth"):
        if not isinstance(architecture_source.get(key), int) or architecture_source[key] <= 0:
            raise ValueError(f"init checkpoint architecture {key} is missing or invalid")
    for key in ("input_dim", "output_dim"):
        if not isinstance(manifest.get(key), int) or manifest[key] <= 0:
            raise ValueError(f"init checkpoint manifest.{key} is missing or invalid")
    for key in ("y_mean", "y_std"):
        if key not in state or not torch.is_tensor(state[key]):
            raise ValueError(f"init checkpoint model.{key} is missing or invalid")
    if state["y_mean"].shape != state["y_std"].shape:
        raise ValueError("init checkpoint y_mean/y_std shapes differ")
    expected = 2 * manifest["output_dim"]
    if tuple(state["y_mean"].shape) != (expected,):
        raise ValueError(
            f"init checkpoint normalization shape {tuple(state['y_mean'].shape)} != ({expected},)"
        )
    if not torch.isfinite(state["y_mean"]).all() or not torch.isfinite(state["y_std"]).all():
        raise ValueError("init checkpoint normalization contains NaN/Inf")
    if bool((state["y_std"] <= 0).any()):
        raise ValueError("init checkpoint y_std must be positive")
    return checkpoint


def init_architecture(args, checkpoint):
    """Checkpoint architecture wins over CLI width/depth."""
    architecture = checkpoint.get("effective_architecture")
    if isinstance(architecture, dict) and all(key in architecture for key in ("width", "depth")):
        return int(architecture["width"]), int(architecture["depth"])
    saved_args = checkpoint["args"]
    return int(saved_args["width"]), int(saved_args["depth"])


def init_arch_variant(checkpoint):
    """Return (arch, rich_inputs, dropout) from checkpoint with backward-compatible defaults."""
    architecture = checkpoint.get("effective_architecture") or {}
    saved_args = checkpoint.get("args") or {}
    arch = architecture.get("arch", saved_args.get("arch", "mlp"))
    rich_inputs = bool(architecture.get("rich_inputs", saved_args.get("rich_inputs", False)))
    dropout = float(architecture.get("dropout", saved_args.get("dropout", 0.0)))
    return str(arch), rich_inputs, dropout


def init_input_mode(checkpoint):
    """Return input_mode ('basic', 'board_spr', or 'rich') from checkpoint."""
    architecture = checkpoint.get("effective_architecture") or {}
    saved_args = checkpoint.get("args") or {}
    _, rich_inputs, _ = init_arch_variant(checkpoint)
    raw_mode = architecture.get("input_mode", saved_args.get("input_mode"))
    if raw_mode is None:
        return "rich" if rich_inputs else "basic"
    if rich_inputs and raw_mode == "basic":
        return "rich"
    return str(raw_mode)


def init_schema_contract(checkpoint):
    """Return source contract; legacy missing fields use the known v1 schema with a warning."""
    manifest = checkpoint["manifest"]
    defaults = {
        "schema": "slab-nn-export/v1",
        "input_dim": manifest["input_dim"],
        "output_dim": manifest["output_dim"],
        "record_floats": manifest["input_dim"] + 2 * manifest["output_dim"],
        "layout": ["x", "y_oop", "y_ip"],
        "dtype": "f32",
        "byte_order": "little_endian",
        "pot_normalized": True,
        "reach": "unknown_legacy",
    }
    missing = [key for key in defaults if key not in manifest]
    if missing:
        warnings.warn(
            f"init checkpoint lacks schema fields {missing}; using known slab-nn-export/v1 defaults",
            RuntimeWarning,
        )
    return {key: manifest.get(key, value) for key, value in defaults.items()}


def validate_init_schema(checkpoint, target_manifest):
    source = init_schema_contract(checkpoint)
    fields = ("schema", "input_dim", "output_dim", "record_floats", "layout",
              "dtype", "byte_order", "pot_normalized")
    mismatches = [
        f"{field}: source={source[field]!r}, target={target_manifest[field]!r}"
        for field in fields if source[field] != target_manifest[field]
    ]
    if mismatches:
        raise ValueError("init checkpoint schema contract mismatch: " + "; ".join(mismatches))
    return {"source_reach": source["reach"], "target_reach": target_manifest["reach"]}


def load_init_model(model, checkpoint):
    try:
        model.load_state_dict(checkpoint["model"])
    except RuntimeError as e:
        raise ValueError(f"init checkpoint architecture/state mismatch: {e}") from e


def renormalize_init_model(model, old_mean, old_std, new_mean, new_std):
    """Change output normalization while preserving raw CFV forward values."""
    old_mean = torch.as_tensor(old_mean, dtype=model.head.weight.dtype, device=model.head.weight.device)
    old_std = torch.as_tensor(old_std, dtype=model.head.weight.dtype, device=model.head.weight.device)
    new_mean = torch.as_tensor(new_mean, dtype=model.head.weight.dtype, device=model.head.weight.device)
    new_std = torch.as_tensor(new_std, dtype=model.head.weight.dtype, device=model.head.weight.device)
    if not (old_mean.shape == old_std.shape == new_mean.shape == new_std.shape == model.head.bias.shape):
        raise ValueError("init normalization/head output shapes differ")
    if not all(torch.isfinite(t).all() for t in (old_mean, old_std, new_mean, new_std)):
        raise ValueError("init normalization contains NaN/Inf")
    if bool((old_std <= 0).any()) or bool((new_std <= 0).any()):
        raise ValueError("init normalization std must be positive")
    with torch.no_grad():
        scale = old_std / new_std
        model.head.weight.mul_(scale[:, None])
        model.head.bias.copy_((model.head.bias * old_std + old_mean - new_mean) / new_std)
        model.y_mean.copy_(new_mean)
        model.y_std.copy_(new_std)


def build_checkpoint_metadata(model, args, width, depth, manifest, dataset_meta,
                              best_rel, best_metrics, optimizer_steps, epoch, init_path,
                              normalization_meta):
    cli_args = vars(args).copy()
    saved_args = cli_args.copy()
    saved_args.update({"width": width, "depth": depth})
    arch = getattr(model, "arch", getattr(args, "arch", "mlp"))
    rich_inputs = bool(getattr(model, "rich_inputs", getattr(args, "rich_inputs", False)))
    input_mode = getattr(model, "input_mode", "rich" if rich_inputs else getattr(args, "input_mode", "basic"))
    dropout = float(getattr(model, "dropout", getattr(args, "dropout", 0.0)))
    eff_arch = {"width": width, "depth": depth}
    if arch != "mlp" or rich_inputs or input_mode != "basic" or dropout > 0.0:
        eff_arch.update({
            "arch": arch,
            "rich_inputs": rich_inputs,
            "input_mode": input_mode,
            "dropout": dropout,
        })
    metadata = {"model": model.state_dict(), "args": saved_args,
                "cli_args": cli_args,
                "effective_architecture": eff_arch,
                "manifest": manifest, "dataset": dataset_meta,
                "normalization": {
                    "source": normalization_meta["source"],
                    "checkpoint": os.path.abspath(init_path) if init_path else None,
                    "stats": "model.y_mean/model.y_std",
                    "target_mode": normalization_meta.get("target_mode", "raw"),
                    "zero_sum_head": bool(normalization_meta.get("zero_sum_head", False)),
                    "renormalized": normalization_meta["renormalized"],
                    "reachable_stats": normalization_meta.get("reachable_stats"),
                },
                "data_stats": dataset_meta["current_data_stats"],
                "metrics": {"best_val_rel_rmse": best_rel,
                            "best_metric": best_metrics["best_metric"],
                            "best_val_dense_rmse": best_metrics["dense_rmse"],
                            "best_val_dense_rel_rmse": best_metrics["dense_rel_rmse"],
                            "best_val_reachable_rmse": best_metrics["reachable_rmse"],
                            "best_val_reachable_rel_rmse": best_metrics["reachable_rel_rmse"],
                            "optimizer_steps": optimizer_steps, "epoch": epoch}}
    if init_path:
        metadata["init"] = {"source": os.path.abspath(init_path),
                             "optimizer_reinitialized": True, "epoch_start": 0}
    return metadata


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
    ap = argparse.ArgumentParser(description="Tier B CFVnet 訓練 + ONNX 匯出(memmap)")
    ap.add_argument("--data", required=True, nargs="+", metavar="PREFIX",
                    help="一或多個資料 prefix(讀 <prefix>.bin/.json)")
    ap.add_argument("--val-data", metavar="PREFIX",
                    help="validation 來源 prefix;多 shard 時必填且必須為 --data 之一")
    ap.add_argument("--out", default="cfvnet", help="輸出 prefix(<out>.pt / <out>.onnx)")
    ap.add_argument("--init", metavar="CHECKPOINT",
                    help="load model weights and normalization stats; reset optimizer/epoch")
    ap.add_argument("--loss-mode", choices=("dense", "reachable"), default="dense",
                    help="dense MSE (default) or MSE over positive OOP/IP reach outputs")
    ap.add_argument("--target-mode", choices=("raw", "rsum_spr", "rsum_ev"), default="raw",
                    help="raw CFV/pot target (default), rsum/(1+spr), or reach-sum EV target")
    ap.add_argument("--zero-sum-head", action="store_true",
                    help="apply exact normalized-reach zero-sum projection (requires rsum_spr or rsum_ev)")
    ap.add_argument("--arch", choices=("mlp", "resnet"), default="mlp",
                    help="backbone architecture: plain MLP (default) or Pre-LN ResNet")
    ap.add_argument("--rich-inputs", action="store_true",
                    help="append peak-normalized ranges, log1p(spr), and board card-set features")
    ap.add_argument("--input-mode", choices=("basic", "board_spr", "rich"), default="basic",
                    help="input feature variant: basic (default), board_spr (no rmax), or rich")
    ap.add_argument("--hero-floor-aug", type=float, default=0.0,
                    help="probability per training row to perturb <=4%% active hands to ddls hero-floor scale")
    ap.add_argument("--hero-floor-weight", type=float, default=4.0,
                    help="loss weight on hero-floored hands (default 4.0)")
    ap.add_argument("--hero-floor-drop-frac", type=float, default=0.04,
                    help="fraction of active hands dropped per player under hero-floor aug (<=0.15)")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="hidden-layer dropout rate in [0, 1)")
    ap.add_argument("--loss-fn", choices=("mse", "huber"), default="mse",
                    help="per-output loss: mse (default) or huber (smooth L1)")
    ap.add_argument("--huber-delta", type=float, default=1.5,
                    help="Huber delta in standardized target space")
    ap.add_argument("--augment-sym", action="store_true",
                    help="exact GPU/CPU 24x suit perm x 24x turn board-slot perm (requires 2920/1326 PBS)")
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="linear LR warmup epochs before cosine decay (or constant LR)")
    ap.add_argument("--renorm-init-current", action="store_true",
                    help="with --init, recompute output normalization from current training labels")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--cosine-lr", action="store_true",
                    help="use CosineAnnealingLR down to 1%% of initial lr")
    ap.add_argument("--grad-clip", type=float, default=0.0,
                    help=">0 applies clip_grad_norm_ before optimizer step")
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0,
                    help=">0 則限制總筆數;多 shard 依大小確定性比例分配")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stat-chunk", type=int, default=16384, help="標準化串流分塊列數")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--in-gpu", action="store_true",
                    help="整包載入資料→GPU 常駐(消 per-batch 磁碟 gather + H2D;適合 ≲12GB 資料,1M=22GB 勿用)")
    ap.add_argument("--amp", action="store_true",
                    help="bf16 autocast(MLP matmul ~1.5-2×;Ampere/Blackwell+)")
    args = ap.parse_args()

    if args.renorm_init_current and not args.init:
        ap.error("--renorm-init-current requires --init")
    if args.rich_inputs and args.input_mode == "board_spr":
        ap.error("cannot combine --rich-inputs with --input-mode board_spr")
    effective_input_mode = "rich" if args.rich_inputs else args.input_mode
    if effective_input_mode != "basic" and args.target_mode == "raw":
        ap.error(f"--input-mode {effective_input_mode} requires --target-mode rsum_spr or rsum_ev")
    if args.zero_sum_head and args.target_mode not in ("rsum_spr", "rsum_ev"):
        ap.error("--zero-sum-head requires --target-mode rsum_spr or rsum_ev")
    if args.hero_floor_aug < 0.0 or args.hero_floor_aug > 1.0:
        ap.error("--hero-floor-aug must be in [0, 1]")
    if args.hero_floor_weight < 1.0:
        ap.error("--hero-floor-weight must be >= 1.0")
    if args.hero_floor_drop_frac <= 0.0 or args.hero_floor_drop_frac > 0.15:
        ap.error("--hero-floor-drop-frac must be in (0, 0.15]")
    if args.hero_floor_aug > 0.0:
        if args.target_mode not in ("rsum_spr", "rsum_ev") or args.loss_mode != "reachable":
            ap.error("--hero-floor-aug requires --loss-mode reachable and --target-mode rsum_spr or rsum_ev")
    if args.dropout < 0.0 or args.dropout >= 1.0:
        ap.error("--dropout must be in [0, 1)")
    if args.huber_delta <= 0.0:
        ap.error("--huber-delta must be > 0")
    if args.warmup_epochs < 0:
        ap.error("--warmup-epochs must be >= 0")
    if args.weight_decay < 0.0:
        ap.error("--weight-decay must be >= 0")
    if args.grad_clip < 0.0:
        ap.error("--grad-clip must be >= 0")

    if len(args.data) > 1 and not args.val_data:
        ap.error("多 shard --data 必須指定 --val-data")
    if args.val_data and _prefix_key(args.val_data) not in {_prefix_key(p) for p in args.data}:
        ap.error("--val-data 必須同時出現在 --data")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    try:
        init_checkpoint = load_init_checkpoint(args.init) if args.init else None
    except ValueError as e:
        ap.error(str(e))
    if init_checkpoint:
        init_norm = init_checkpoint.get("normalization") or {}
        init_target_mode = init_norm.get("target_mode", "raw")
        init_zs_head = bool(init_norm.get("zero_sum_head", False))
        init_arch, init_rich, _ = init_arch_variant(init_checkpoint)
        init_in_mode = init_input_mode(init_checkpoint)
        if init_target_mode != args.target_mode:
            ap.error(
                f"init checkpoint target_mode={init_target_mode!r} != --target-mode={args.target_mode!r}"
            )
        if init_zs_head != bool(args.zero_sum_head):
            ap.error(
                f"init checkpoint zero_sum_head={init_zs_head!r} != --zero-sum-head={bool(args.zero_sum_head)!r}"
            )
        if init_arch != args.arch:
            ap.error(
                f"init checkpoint arch={init_arch!r} != --arch={args.arch!r}"
            )
        if init_in_mode != effective_input_mode:
            ap.error(
                f"init checkpoint input_mode={init_in_mode!r} != effective input_mode={effective_input_mode!r}"
            )

    try:
        dataset = ShardedMemmap(args.data)
        val_shard = dataset.shard_index(args.val_data) if args.val_data else 0
        selected, selected_counts = dataset.select_indices(args.limit)
        tr_idx, val_idx = split_train_val(selected, val_shard, args.val_frac)
    except ValueError as e:
        ap.error(str(e))

    manifest = dataset.manifests[0]
    in_dim = manifest["input_dim"]
    out2 = 2 * manifest["output_dim"]
    if args.augment_sym and (in_dim != 2920 or manifest["output_dim"] != 1326):
        ap.error(f"--augment-sym requires input_dim=2920 and output_dim=1326, got {in_dim}/{manifest['output_dim']}")
    if init_checkpoint:
        try:
            schema_meta = validate_init_schema(init_checkpoint, manifest)
        except ValueError as e:
            ap.error(str(e))
    else:
        schema_meta = {"source_reach": None, "target_reach": manifest["reach"]}
    selected_idx = np.concatenate(selected)
    n = len(selected_idx)
    print(f"資料(memmap):{n}/{dataset.total} 筆,{len(dataset.prefixes)} shards,"
          f"X={in_dim},Y={out2}(schema {manifest['schema']})")
    for i, prefix in enumerate(dataset.prefixes):
        role = "train+exact-val" if i == val_shard and args.val_data else "train"
        if len(dataset.prefixes) == 1 and not args.val_data:
            role = "random train/val"
        print(f"SHARD {i} {int(selected_counts[i])}/{int(dataset.sizes[i])} {role} {prefix}")
    print(f"SPLIT train={len(tr_idx)} val={len(val_idx)} val_prefix={dataset.prefixes[val_shard]}")
    dataset_meta = dataset.checkpoint_summary(val_shard, selected_counts)
    dataset_meta.update({"train_samples": len(tr_idx), "val_samples": len(val_idx),
                         "explicit_val_data": bool(args.val_data)})

    dev = torch.device(args.device)
    in_gpu = args.in_gpu and dev.type == "cuda"

    # 資料常駐策略:--in-gpu → 整包搬上 GPU(消 per-batch 磁碟 gather + H2D);否則 memmap 按需 gather。
    X_gpu = Y_gpu = None
    if in_gpu:
        full = dataset.read_rows(selected_idx)  # 只 materialize 明確選取的 rows
        X_gpu = torch.from_numpy(np.ascontiguousarray(full[:, :in_dim])).to(dev)
        Y_gpu = torch.from_numpy(np.ascontiguousarray(full[:, in_dim:])).to(dev)
        del full
        gb = (X_gpu.numel() + Y_gpu.numel()) * 4 / 1e9
        print(f"資料常駐 GPU:{gb:.1f} GB(X+Y);per-batch 零磁碟 I/O")

    mode_reachable = args.loss_mode == "reachable"
    mode_rsum_spr = args.target_mode == "rsum_spr"
    mode_rsum_ev = args.target_mode == "rsum_ev"
    if init_checkpoint:
        state = init_checkpoint["model"]
        init_mean = state["y_mean"].detach().float().clone()
        init_std = state["y_std"].detach().float().clone().clamp_min(1e-8)
        print(f"INIT {args.init} (model weights + normalization; optimizer/epoch reset)")
    else:
        init_mean = init_std = None

    if mode_rsum_spr:
        rsum_tr_mean_np, rsum_tr_std_np, v_tr_stats = streaming_rsum_spr_stats(
            dataset, tr_idx, in_dim, manifest["output_dim"], args.stat_chunk
        )
        _, _, v_val_stats = streaming_rsum_spr_stats(
            dataset, val_idx, in_dim, manifest["output_dim"], args.stat_chunk
        )
        current_mean_np = rsum_tr_mean_np
        current_std_np = rsum_tr_std_np
        if init_checkpoint:
            y_mean = init_mean.clone()
            y_std = init_std.clone()
        else:
            y_mean = torch.from_numpy(rsum_tr_mean_np)
            y_std = torch.from_numpy(rsum_tr_std_np)
        renorm_requested = bool(init_checkpoint and args.renorm_init_current)
        dense_train_std = v_tr_stats["v_dense_std"]
        dense_val_std = v_val_stats["v_dense_std"]
        reach_train_std = v_tr_stats["v_reach_std"]
        reach_val_std = v_val_stats["v_reach_std"]
        train_label_std = reach_train_std if mode_reachable else dense_train_std
        val_label_std = reach_val_std if mode_reachable else dense_val_std
        reach_train_meta = {
            "active_label_count": v_tr_stats["active_label_count"],
            "active_channel_count": v_tr_stats["active_channel_count"],
            "inactive_channel_count": v_tr_stats["inactive_channel_count"],
            "inactive_channel_fallback": "uniform_v_reach_std",
            "active_std_epsilon_floor": 1e-8,
            "v_reach_std": reach_train_std,
            "ev_reach_std": v_tr_stats["ev_reach_std"],
        }
        ev_tr_stats = ev_val_stats = None
        print(
            f"TARGET_MODE rsum_spr (zero_sum_head={args.zero_sum_head}) "
            f"v_reach_std train={reach_train_std:.8g} val={reach_val_std:.8g} "
            f"ev_reach_std val={v_val_stats['ev_reach_std']:.8g}"
        )
    elif mode_rsum_ev:
        rsum_tr_mean_np, rsum_tr_std_np, ev_tr_stats = streaming_rsum_ev_stats(
            dataset, tr_idx, in_dim, manifest["output_dim"], args.stat_chunk
        )
        _, _, ev_val_stats = streaming_rsum_ev_stats(
            dataset, val_idx, in_dim, manifest["output_dim"], args.stat_chunk
        )
        current_mean_np = rsum_tr_mean_np
        current_std_np = rsum_tr_std_np
        if init_checkpoint:
            y_mean = init_mean.clone()
            y_std = init_std.clone()
        else:
            y_mean = torch.from_numpy(rsum_tr_mean_np)
            y_std = torch.from_numpy(rsum_tr_std_np)
        renorm_requested = bool(init_checkpoint and args.renorm_init_current)
        dense_train_std = ev_tr_stats["ev_dense_std"]
        dense_val_std = ev_val_stats["ev_dense_std"]
        reach_train_std = ev_tr_stats["ev_reach_std"]
        reach_val_std = ev_val_stats["ev_reach_std"]
        train_label_std = reach_train_std if mode_reachable else dense_train_std
        val_label_std = reach_val_std if mode_reachable else dense_val_std
        reach_train_meta = {
            "active_label_count": ev_tr_stats["active_label_count"],
            "active_channel_count": ev_tr_stats["active_channel_count"],
            "inactive_channel_count": ev_tr_stats["inactive_channel_count"],
            "inactive_channel_fallback": "uniform_ev_reach_std",
            "active_std_epsilon_floor": 1e-8,
            "v_reach_std": ev_tr_stats["v_reach_std"],
            "ev_reach_std": reach_train_std,
        }
        v_tr_stats = v_val_stats = None
        print(
            f"TARGET_MODE rsum_ev (zero_sum_head={args.zero_sum_head}) "
            f"ev_reach_std train={reach_train_std:.8g} val={reach_val_std:.8g} "
            f"v_reach_std val={ev_val_stats['v_reach_std']:.8g}"
        )
    else:
        dense_mean_np, dense_std_np, dense_train_std = streaming_label_stats(
            dataset, tr_idx, in_dim, out2, args.stat_chunk
        )
        dense_std_np = np.maximum(dense_std_np, 1e-8)
        _, _, dense_val_std = streaming_label_stats(
            dataset, val_idx, in_dim, out2, args.stat_chunk
        )
        reach_fallback_mean = (
            init_mean.numpy() if mode_reachable and args.renorm_init_current
            else dense_mean_np
        )
        reach_fallback_std = (
            init_std.numpy() if mode_reachable and args.renorm_init_current
            else dense_std_np
        )
        reach_mean_np, reach_std_np, reach_train_std, reach_train_meta = streaming_reachable_label_stats(
            dataset, tr_idx, in_dim, manifest["output_dim"], args.stat_chunk,
            fallback_mean=reach_fallback_mean, fallback_std=reach_fallback_std,
            return_meta=True
        )
        _, _, reach_val_std = streaming_reachable_label_stats(
            dataset, val_idx, in_dim, manifest["output_dim"], args.stat_chunk,
            fallback_mean=dense_mean_np, fallback_std=dense_std_np
        )
        if init_checkpoint:
            y_mean = init_mean.clone()
            y_std = init_std.clone()
        else:
            y_mean = torch.from_numpy(reach_mean_np if mode_reachable else dense_mean_np)
            y_std = torch.from_numpy(reach_std_np if mode_reachable else dense_std_np)
        current_mean_np = reach_mean_np if mode_reachable else dense_mean_np
        current_std_np = reach_std_np if mode_reachable else dense_std_np
        renorm_requested = bool(init_checkpoint and args.renorm_init_current)
        train_label_std = reach_train_std if mode_reachable else dense_train_std
        val_label_std = reach_val_std if mode_reachable else dense_val_std
        v_tr_stats = v_val_stats = ev_tr_stats = ev_val_stats = None
        if not math.isfinite(val_label_std) or val_label_std <= 0.0:
            raise RuntimeError(f"validation label std invalid: {val_label_std}")
        print(f"LABEL_STD train={train_label_std:.8g} val_metric={val_label_std:.8g} "
              f"dense_val={dense_val_std:.8g} reachable_val={reach_val_std:.8g}")

    current_data_stats = {
        "train_label_std": train_label_std,
        "validation_label_std": val_label_std,
        "dense_train_label_std": dense_train_std,
        "dense_validation_label_std": dense_val_std,
        "reachable_train_label_std": reach_train_std,
        "reachable_validation_label_std": reach_val_std,
        "reachable_active_label_count": reach_train_meta["active_label_count"],
        "reachable_active_channel_count": reach_train_meta["active_channel_count"],
        "reachable_inactive_channel_count": reach_train_meta["inactive_channel_count"],
        "reachable_inactive_channel_fallback": reach_train_meta["inactive_channel_fallback"],
        "reachable_active_std_epsilon_floor": reach_train_meta["active_std_epsilon_floor"],
    }
    if mode_rsum_spr:
        current_data_stats.update({
            "v_train_std": v_tr_stats["v_reach_std"],
            "v_val_std": v_val_stats["v_reach_std"],
            "ev_train_std": v_tr_stats["ev_reach_std"],
            "ev_val_std": v_val_stats["ev_reach_std"],
        })
    elif mode_rsum_ev:
        current_data_stats.update({
            "v_train_std": ev_tr_stats["v_reach_std"],
            "v_val_std": ev_val_stats["v_reach_std"],
            "ev_train_std": ev_tr_stats["ev_reach_std"],
            "ev_val_std": ev_val_stats["ev_reach_std"],
        })
    dataset_meta.update({"train_label_std": train_label_std,
                         "validation_label_std": val_label_std,
                         "current_data_stats": current_data_stats,
                         "reach_semantics": schema_meta})

    width, depth = init_architecture(args, init_checkpoint) if init_checkpoint else (args.width, args.depth)
    if init_checkpoint:
        arch, rich_inputs, dropout = init_arch_variant(init_checkpoint)
        input_mode = init_input_mode(init_checkpoint)
    else:
        arch, rich_inputs, dropout = args.arch, (effective_input_mode == "rich"), float(args.dropout)
        input_mode = effective_input_mode
    if init_checkpoint and (width != args.width or depth != args.depth):
        print(f"INIT architecture wins: width={width} depth={depth} (CLI ignored)")
    model = CfvNet(
        in_dim, out2, width, depth, y_mean, y_std,
        target_mode=args.target_mode, zero_sum_head=args.zero_sum_head,
        arch=arch, rich_inputs=rich_inputs, dropout=dropout,
        input_mode=input_mode,
    ).to(dev)
    if init_checkpoint:
        load_init_model(model, init_checkpoint)
    renormalized = renorm_requested
    if renormalized:
        renormalize_init_model(model, init_mean, init_std,
                               torch.from_numpy(current_mean_np),
                               torch.from_numpy(current_std_np))
        print(f"INIT normalization renormalized from current {args.loss_mode} label population")
    normalization_meta = {
        "source": "current_data_renormalized" if renormalized
        else ("init_checkpoint" if init_checkpoint else "current_data"),
        "renormalized": renormalized,
        "target_mode": args.target_mode,
        "zero_sum_head": bool(args.zero_sum_head),
        "reachable_stats": reach_train_meta,
    }
    if args.weight_decay > 0.0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.cosine_lr or args.warmup_epochs > 0:
        warmup = min(args.warmup_epochs, max(0, args.epochs - 1))

        def _lr_lambda(ep_idx: int):
            if warmup > 0 and ep_idx < warmup:
                return float(ep_idx + 1) / float(warmup)
            if not args.cosine_lr:
                return 1.0
            denom = max(1, args.epochs - warmup)
            progress = min(1.0, max(0.0, float(ep_idx - warmup) / float(denom)))
            return 0.01 + 0.5 * (1.0 - 0.01) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    else:
        scheduler = None
    ymd, ysd = model.y_mean, model.y_std
    sym_tables = build_poker_sym_tables(dev) if args.augment_sym else None

    def read_batch(idx_arr):
        if in_gpu:
            dense_idx = np.searchsorted(selected_idx, np.asarray(idx_arr, dtype=np.int64))
            idx_t = torch.as_tensor(dense_idx, device=dev, dtype=torch.long)
            return X_gpu[idx_t], Y_gpu[idx_t]
        rows = dataset.read_rows(idx_arr)
        xb = torch.from_numpy(rows[:, :in_dim]).to(dev)
        yb = torch.from_numpy(rows[:, in_dim:]).to(dev)
        return xb, yb

    use_amp = args.amp and dev.type == "cuda"
    output_dim = manifest["output_dim"]
    best_rel = math.inf
    best_metrics = None
    optimizer_steps = 0
    val_name = "exact val" if args.val_data else "val"
    for ep in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(tr_idx)
        train_se, train_cnt = 0.0, 0
        for st in range(0, len(tr_idx), args.batch):
            xb, yb = read_batch(tr_idx[st : st + args.batch])
            if sym_tables is not None:
                xb, yb = augment_pbs_batch(xb, yb, sym_tables)
            if mode_rsum_spr:
                tb = raw_to_v_torch(xb, yb, output_dim, model.spr_index)
            elif mode_rsum_ev:
                tb = raw_to_ev_torch(xb, yb, output_dim)
            else:
                tb = yb
            tb_std = (tb - ymd) / ysd
            mask = reachable_output_mask(xb, output_dim) if mode_reachable else None
            if args.hero_floor_aug > 0.0:
                xb_in, dropped_mask = apply_hero_floor_aug(
                    xb, output_dim, args.hero_floor_aug, drop_frac=args.hero_floor_drop_frac
                )
            else:
                xb_in, dropped_mask = xb, None
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred_std = model(xb_in, raw=True)
            pred_std_f = pred_std.float()
            tb_std_f = tb_std.float()
            if args.loss_fn == "huber":
                elem_loss = 2.0 * F.huber_loss(
                    pred_std_f, tb_std_f, delta=args.huber_delta, reduction="none"
                )
            else:
                elem_loss = (pred_std_f - tb_std_f).square()
            if mode_reachable:
                active = int(mask.sum().item())
                if active == 0:
                    raise ValueError("reachable loss has zero active labels")
                if dropped_mask is not None and args.hero_floor_weight != 1.0:
                    w = torch.where(dropped_mask, float(args.hero_floor_weight), 1.0)
                    w_act = w.masked_select(mask)
                    loss = (elem_loss.masked_select(mask) * w_act).sum() / w_act.sum()
                else:
                    loss = elem_loss.masked_select(mask).mean()
            else:
                active = yb.numel()
                loss = elem_loss.mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"nonfinite training loss at epoch={ep}, step={optimizer_steps + 1}")
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            train_se += float(loss.detach()) * active
            train_cnt += active
            optimizer_steps += 1
        train_mse = train_se / train_cnt

        # val(串流;單次前傳)
        model.eval()
        dense_se, reachable_se, se_std = 0.0, 0.0, 0.0
        ev_reachable_se, v_reachable_se, zs_norm_max = 0.0, 0.0, 0.0
        dense_cnt, reachable_cnt = 0, 0
        with torch.no_grad():
            for st in range(0, len(val_idx), args.batch):
                xb, yb = read_batch(val_idx[st : st + args.batch])
                mask = reachable_output_mask(xb, output_dim)
                if mode_rsum_spr or mode_rsum_ev:
                    pred_val, _, _, _, rsum0_raw, rsum1_raw, _, _, rhat0, rhat1 = (
                        model._forward_normalized_space(xb)
                    )
                    if mode_rsum_spr:
                        true_val = raw_to_v_torch(xb, yb, output_dim, model.spr_index)
                    else:
                        true_val = raw_to_ev_torch(xb, yb, output_dim)
                    pred_val_masked = pred_val * mask.to(pred_val.dtype)
                    diff = pred_val_masked - true_val
                    dense_se += float(diff.square().sum())
                    dense_cnt += true_val.numel()
                    reachable_se += float(diff.masked_select(mask).square().sum())
                    reachable_cnt += int(mask.sum().item())
                    se_std += float(((diff / ysd) ** 2).sum())
                    spr = xb[:, model.spr_index : model.spr_index + 1].clamp_min(0.0)
                    if mode_rsum_spr:
                        ev_diff = diff * (1.0 + spr)
                        ev_reachable_se += float(ev_diff.masked_select(mask).square().sum())
                    else:
                        v_diff = diff / (1.0 + spr)
                        v_reachable_se += float(v_diff.masked_select(mask).square().sum())
                    both_pos = (rsum0_raw.squeeze(-1) > 0.0) & (rsum1_raw.squeeze(-1) > 0.0)
                    if bool(both_pos.any()):
                        zs_vec = (
                            (rhat0 * pred_val[:, :output_dim]).sum(dim=-1)
                            + (rhat1 * pred_val[:, output_dim:]).sum(dim=-1)
                        ).abs()[both_pos]
                        zs_norm_max = max(zs_norm_max, float(zs_vec.max()))
                else:
                    pred = model(xb)  # CFV 尺度
                    diff = pred - yb
                    dense_se += float(diff.square().sum())
                    dense_cnt += yb.numel()
                    reachable_se += float(diff.masked_select(mask).square().sum())
                    reachable_cnt += int(mask.sum().item())
                    se_std += float((((pred - yb) / ysd) ** 2).sum())  # = 標準化空間平方誤差
        metrics = summarize_validation_metrics(
            dense_se, dense_cnt, reachable_se, reachable_cnt, dense_val_std, reach_val_std
        )
        dense_rmse = metrics["dense_rmse"]
        dense_rel_rmse = metrics["dense_rel_rmse"]
        reachable_rmse = metrics["reachable_rmse"]
        reachable_rel_rmse = metrics["reachable_rel_rmse"]
        rel_rmse, best_metric_key = selected_metric(metrics, args.loss_mode)
        std_rmse = math.sqrt(se_std / dense_cnt)
        if not all(math.isfinite(v) for v in (
                train_mse, dense_rmse, dense_rel_rmse, reachable_rmse,
                reachable_rel_rmse, std_rmse)):
            raise RuntimeError(f"nonfinite metric at epoch={ep}")
        if mode_rsum_spr:
            ev_reachable_rmse = math.sqrt(ev_reachable_se / reachable_cnt)
            ev_reachable_rel_rmse = ev_reachable_rmse / v_val_stats["ev_reach_std"]
            metrics["ev_reachable_rmse"] = ev_reachable_rmse
            metrics["ev_reachable_rel_rmse"] = ev_reachable_rel_rmse
            metrics["zs_v_max"] = zs_norm_max
        elif mode_rsum_ev:
            v_reachable_rmse = math.sqrt(v_reachable_se / reachable_cnt)
            v_reachable_rel_rmse = v_reachable_rmse / ev_val_stats["v_reach_std"]
            metrics["ev_reachable_rmse"] = reachable_rmse
            metrics["ev_reachable_rel_rmse"] = reachable_rel_rmse
            metrics["v_reachable_rmse"] = v_reachable_rmse
            metrics["v_reachable_rel_rmse"] = v_reachable_rel_rmse
            metrics["zs_ev_max"] = zs_norm_max
        if rel_rmse < best_rel:
            best_rel = rel_rmse
            best_metrics = {
                "best_metric": best_metric_key,
                **metrics,
            }
            metadata = build_checkpoint_metadata(
                model, args, width, depth, manifest, dataset_meta, best_rel,
                best_metrics, optimizer_steps, ep, args.init if init_checkpoint else None,
                normalization_meta
            )
            torch.save(metadata, args.out + ".pt")
        if scheduler is not None:
            scheduler.step()
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            if mode_rsum_spr:
                print(
                    f"ep {ep:3d} train loss={train_mse:.6f} {val_name} "
                    f"v_reach RMSE={reachable_rmse:.5f} rel={reachable_rel_rmse:.4f} "
                    f"ev_rel={ev_reachable_rel_rmse:.4f} zs_v_max={zs_norm_max:.2e} "
                    f"best={best_rel:.4f} steps={optimizer_steps}"
                )
            elif mode_rsum_ev:
                print(
                    f"ep {ep:3d} train loss={train_mse:.6f} {val_name} "
                    f"ev_reach RMSE={reachable_rmse:.5f} rel={reachable_rel_rmse:.4f} "
                    f"v_rel={v_reachable_rel_rmse:.4f} zs_ev_max={zs_norm_max:.2e} "
                    f"best={best_rel:.4f} steps={optimizer_steps}"
                )
            else:
                print(f"ep {ep:3d} train MSE={train_mse:.6f} {val_name} "
                      f"dense RMSE={dense_rmse:.5f} rel={dense_rel_rmse:.4f} "
                      f"reachable RMSE={reachable_rmse:.5f} rel={reachable_rel_rmse:.4f} "
                      f"best={best_rel:.4f} ({'reachable' if mode_reachable else 'dense'}) "
                      f"steps={optimizer_steps}")

    if args.val_data:
        print(f"\n最佳 exact val 相對 RMSE = {best_rel:.4f}"
              f"(只由 {dataset.prefixes[val_shard]} 計算)")
    else:
        print(f"\n最佳 val 相對 RMSE = {best_rel:.4f}(裸 RMSE 僅進度信號;"
              f"go/no-go 看 Rust 端 TB-2 exploitability)")

    # 匯出與 checkpoint 同一個最佳 validation 模型，不讓最後一個 epoch 覆蓋它。
    best_checkpoint = torch.load(args.out + ".pt", map_location=dev, weights_only=True)
    model.load_state_dict(best_checkpoint["model"])

    # ── ONNX 匯出(自含 de-standardization → 輸出 CFV 尺度)──
    model.eval()
    dummy = torch.zeros(1, in_dim, device=dev)
    torch.onnx.export(
        model, dummy, args.out + ".onnx",
        input_names=["pbs"], output_names=["cfv"],
        dynamic_axes={"pbs": {0: "batch"}, "cfv": {0: "batch"}},
        opset_version=17,
    )
    # 匯出後數值 sanity check:確認 .onnx 與 PyTorch 輸出一致 → de-standardization 正確 bake、
    # 且 torch.onnx.export 追蹤的是 forward(raw=False) 路徑(避免 signature 歧義靜默匯出標準化空間模型)。
    try:
        import onnxruntime as ort_rt

        sess = ort_rt.InferenceSession(args.out + ".onnx", providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        onnx_out = sess.run(None, {in_name: dummy.detach().cpu().numpy()})[0]
        with torch.no_grad():
            torch_out = model(dummy).cpu().numpy()
        max_diff = float(np.abs(onnx_out - torch_out).max())
        print(f"ONNX vs PyTorch (zeros) max abs diff = {max_diff:.2e}(應 « 1e-3 → de-standardization 正確 bake)")
        assert max_diff < 1e-3, f"ONNX/PyTorch 輸出不符(max diff {max_diff:.2e})→ 匯出 bake 失效?"
        if (mode_rsum_spr or mode_rsum_ev) and len(val_idx) > 0:
            sample_n = min(8, len(val_idx))
            sample_x_np = np.ascontiguousarray(dataset.read_rows(val_idx[:sample_n])[:, :in_dim])
            sample_x_t = torch.from_numpy(sample_x_np).cpu()
            model_cpu = model.cpu()
            with torch.no_grad():
                torch_real = model_cpu(sample_x_t).numpy()
            onnx_real = sess.run(None, {in_name: sample_x_np})[0]
            r0_s = sample_x_np[:, :output_dim]
            r1_s = sample_x_np[:, output_dim:2 * output_dim]
            spr_s = np.maximum(sample_x_np[:, model.spr_index:model.spr_index + 1], 0.0)
            denom_s = (1.0 + spr_s) if mode_rsum_spr else 1.0
            rs0_s = r0_s.sum(axis=1, keepdims=True) / denom_s
            rs1_s = r1_s.sum(axis=1, keepdims=True) / denom_s
            val_onnx = np.concatenate((onnx_real[:, :output_dim] * rs0_s, onnx_real[:, output_dim:] * rs1_s), axis=1)
            val_torch = np.concatenate((torch_real[:, :output_dim] * rs0_s, torch_real[:, output_dim:] * rs1_s), axis=1)
            val_diff = float(np.abs(val_onnx - val_torch).max())
            y_diff = float(np.abs(onnx_real - torch_real).max())
            tag = "v_max_diff" if mode_rsum_spr else "ev_max_diff"
            print(f"ONNX vs PyTorch (real {sample_n} val rows) {tag}={val_diff:.2e} y_max_diff={y_diff:.2e}")
            assert val_diff < 1e-3, f"ONNX/PyTorch real {tag}={val_diff:.2e} >= 1e-3"
            np.testing.assert_allclose(onnx_real, torch_real, rtol=1e-3, atol=1e-3)
    except ImportError:
        print("(未裝 onnxruntime → 跳過 ONNX/PyTorch 數值對比;建議 pip install onnxruntime 以驗 bake)")
    print(f"已寫 {args.out}.pt 與 {args.out}.onnx(輸出 [batch, {out2}] = cfv_oop|cfv_ip)")
    print("Rust 端:cfv[:1326]=Y_oop、cfv[1326:]=Y_ip(均 ÷pot 尺度);study 推論用 CPU EP。")


if __name__ == "__main__":
    main()
