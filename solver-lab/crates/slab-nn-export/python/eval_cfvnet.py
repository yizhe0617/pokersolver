#!/usr/bin/env python3
"""Turn/River CFVnet ONNX 批次評測 CLI（嚴格 CPU-only、串流、fail-closed）。

讀取一或多組 `slab-nn-export/v1`（`<prefix>.bin` + `<prefix>.json`）驗證資料集，對一或多個
ONNX 模型以 `CPUExecutionProvider` 逐批串流計算整體與分桶（`SPR`、`min_nz`）指標，並可選
擇輸出 JSON 報告。
"""

import argparse
import json
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from train_cfvnet import open_memmap, read_manifest

SPR_BUCKETS = ((0.0, 1.0), (1.0, 2.5), (2.5, 5.0), (5.0, math.inf))
MIN_NZ_BUCKETS = ((1, 16), (16, 50), (50, 120), (120, math.inf))
PROVIDERS = ["CPUExecutionProvider"]


def _format_interval(lo, hi, is_int=False):
    hi_str = "inf" if math.isinf(hi) else (str(int(hi)) if is_int else f"{hi:g}")
    lo_str = str(int(lo)) if is_int else f"{lo:g}"
    return f"[{lo_str}, {hi_str})"


def parse_models(specs):
    """Parse --models entries: name=path.onnx or path.onnx (default name = file stem)."""
    seen = set()
    models = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
            name, path = name.strip(), path.strip()
        else:
            path = spec.strip()
            name = os.path.splitext(os.path.basename(path))[0]
        if not name or not path:
            raise ValueError(f"--models 項目無效: {spec!r}")
        if name in seen:
            raise ValueError(f"--models 名稱重複: {name!r}")
        if not os.path.isfile(path):
            raise ValueError(f"模型檔案不存在: {path!r}")
        seen.add(name)
        models.append((name, path))
    return models


def parse_vals(specs):
    """Parse --vals entries: name=prefix or prefix (strip trailing .bin/.json)."""
    seen = set()
    vals = []
    for spec in specs:
        if "=" in spec:
            name, prefix = spec.split("=", 1)
            name, prefix = name.strip(), prefix.strip()
        else:
            prefix = spec.strip()
            name = None
        for suffix in (".bin", ".json"):
            if prefix.lower().endswith(suffix):
                prefix = prefix[: -len(suffix)]
                break
        if name is None:
            name = os.path.basename(os.path.normpath(prefix)) if prefix else ""
        if not name or not prefix:
            raise ValueError(f"--vals 項目無效: {spec!r}")
        if name in seen:
            raise ValueError(f"--vals 名稱重複: {name!r}")
        seen.add(name)
        vals.append((name, prefix))
    return vals


def close_memmap(mm):
    """Explicitly release underlying mmap handle so Windows temp cleanup succeeds."""
    try:
        if hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()
    except Exception:
        pass


def check_onnx_dims(sess, in_dim: int, out_dim: int):
    """Validate single-input/single-output ONNX contract against dataset dimensions."""
    ins = sess.get_inputs()
    outs = sess.get_outputs()
    if len(ins) != 1 or len(outs) != 1:
        raise ValueError(f"ONNX 模型必須恰好 1 輸入 1 輸出，實得 {len(ins)}/{len(outs)}")
    expected_out = 2 * out_dim
    for kind, shape, exp_feat in (("input", ins[0].shape, in_dim), ("output", outs[0].shape, expected_out)):
        if len(shape) != 2:
            raise ValueError(f"ONNX {kind} 必須為二維 [batch, dim]，實得 {shape!r}")
        batch_dim, feat_dim = shape
        if batch_dim not in (None, "batch") and not (isinstance(batch_dim, int) and batch_dim > 0):
            if not isinstance(batch_dim, str):
                raise ValueError(f"ONNX {kind} batch 維無效: {shape!r}")
        if isinstance(feat_dim, int) and feat_dim != exp_feat:
            raise ValueError(f"ONNX {kind} 維度 {feat_dim} != 預期 {exp_feat}")
    return ins[0].name


def _empty_group_stats():
    return {
        "count": 0,
        "active_count": 0,
        "v_se": 0.0,
        "v_s1": 0.0,
        "v_s2": 0.0,
        "ev_se": 0.0,
        "ev_s1": 0.0,
        "ev_s2": 0.0,
        "y_se": 0.0,
        "y_s1": 0.0,
        "y_s2": 0.0,
    }


def _update_group(grp, mask, sel, v_t, v_p, ev_t, ev_p, y_t, y_p):
    idx = np.flatnonzero(sel)
    n = int(idx.size)
    if n == 0:
        return
    grp["count"] += n
    m = mask[idx]
    act = int(m.sum())
    grp["active_count"] += act
    if act == 0:
        return

    vt = v_t[idx][m]
    vp = v_p[idx][m]
    et = ev_t[idx][m]
    ep = ev_p[idx][m]
    yt = y_t[idx][m]
    yp = y_p[idx][m]

    dv = vp - vt
    de = ep - et
    dy = yp - yt
    grp["v_se"] += float((dv * dv).sum())
    grp["v_s1"] += float(vt.sum())
    grp["v_s2"] += float((vt * vt).sum())
    grp["ev_se"] += float((de * de).sum())
    grp["ev_s1"] += float(et.sum())
    grp["ev_s2"] += float((et * et).sum())
    grp["y_se"] += float((dy * dy).sum())
    grp["y_s1"] += float(yt.sum())
    grp["y_s2"] += float((yt * yt).sum())


def _pop_std(s1: float, s2: float, n: int):
    if n <= 0:
        return None
    mean = s1 / n
    var = max(s2 / n - mean * mean, 0.0)
    return math.sqrt(var)


def _finalize_group(grp, require_valid=False):
    n = grp["count"]
    act = grp["active_count"]
    out = {
        "count": n,
        "active_count": act,
        "v_rmse": None,
        "v_rel": None,
        "ev_rmse": None,
        "ev_rel": None,
        "raw_y_rmse": None,
        "raw_y_rel": None,
    }
    if n == 0 or act == 0:
        if require_valid:
            raise ValueError("資料集無任何 active reachable 標籤，無法計算評測指標")
        return out

    v_rmse = math.sqrt(grp["v_se"] / act)
    ev_rmse = math.sqrt(grp["ev_se"] / act)
    raw_y_rmse = math.sqrt(grp["y_se"] / act)
    v_std = _pop_std(grp["v_s1"], grp["v_s2"], act)
    ev_std = _pop_std(grp["ev_s1"], grp["ev_s2"], act)
    y_std = _pop_std(grp["y_s1"], grp["y_s2"], act)

    if require_valid and any(s is None or s <= 0.0 for s in (v_std, ev_std, y_std)):
        raise ValueError("資料集標籤標準差為 0（常數標籤），無法計算相對 RMSE")

    out["v_rmse"] = v_rmse
    out["ev_rmse"] = ev_rmse
    out["raw_y_rmse"] = raw_y_rmse
    out["v_rel"] = (v_rmse / v_std) if (v_std is not None and v_std > 0.0) else None
    out["ev_rel"] = (ev_rmse / ev_std) if (ev_std is not None and ev_std > 0.0) else None
    out["raw_y_rel"] = (raw_y_rmse / y_std) if (y_std is not None and y_std > 0.0) else None
    return out


class StreamingEvaluator:
    """Float64 streaming metric accumulator for (model, val_dataset) pairs."""

    def __init__(self, in_dim: int, out_dim: int):
        if in_dim < 2 * out_dim + 2:
            raise ValueError(f"in_dim={in_dim} 不足以切出雙方 reach 與 spr (需 >= {2 * out_dim + 2})")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.overall = _empty_group_stats()
        self.spr_groups = [_empty_group_stats() for _ in SPR_BUCKETS]
        self.nz_groups = [_empty_group_stats() for _ in MIN_NZ_BUCKETS]
        self.unreach_max = 0.0
        self.zs_chunks = []
        self.spot_ev_rmse_chunks = []

    def update(self, x: np.ndarray, y: np.ndarray, pred: np.ndarray):
        if not np.isfinite(pred).all():
            raise ValueError("ONNX 推論輸出含 NaN/Inf")
        if pred.shape != y.shape:
            raise ValueError(f"ONNX 輸出 shape {pred.shape} != 標籤 {y.shape}")

        h = self.out_dim
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        p64 = np.asarray(pred, dtype=np.float64)

        r0 = x64[:, :h]
        r1 = x64[:, h : 2 * h]
        spr_pos = np.maximum(x64[:, self.in_dim - 2 : self.in_dim - 1], 0.0)
        mask = np.concatenate((r0 > 0.0, r1 > 0.0), axis=1)
        unreach = ~mask
        if unreach.any():
            self.unreach_max = max(self.unreach_max, float(np.abs(p64[unreach]).max()))

        zs = np.abs((r0 * p64[:, :h]).sum(axis=1) + (r1 * p64[:, h:]).sum(axis=1))
        self.zs_chunks.append(zs)

        rsum0 = np.maximum(r0.sum(axis=1, keepdims=True), 1e-8)
        rsum1 = np.maximum(r1.sum(axis=1, keepdims=True), 1e-8)
        ev_t = np.concatenate((y64[:, :h] * rsum0, y64[:, h:] * rsum1), axis=1)
        ev_p = np.concatenate((p64[:, :h] * rsum0, p64[:, h:] * rsum1), axis=1)
        scale = 1.0 + spr_pos
        v_t = ev_t / scale
        v_p = ev_p / scale

        active_per_spot = mask.sum(axis=1)
        has_act = active_per_spot > 0
        if has_act.any():
            sq = ((ev_p[has_act] - ev_t[has_act]) ** 2 * mask[has_act]).sum(axis=1)
            self.spot_ev_rmse_chunks.append(np.sqrt(sq / active_per_spot[has_act]))

        all_sel = np.ones(x64.shape[0], dtype=bool)
        _update_group(self.overall, mask, all_sel, v_t, v_p, ev_t, ev_p, y64, p64)

        spr_raw = x64[:, self.in_dim - 2]
        for grp, (lo, hi) in zip(self.spr_groups, SPR_BUCKETS):
            _update_group(grp, mask, (spr_raw >= lo) & (spr_raw < hi), v_t, v_p, ev_t, ev_p, y64, p64)

        min_nz = np.minimum((r0 > 0.0).sum(axis=1), (r1 > 0.0).sum(axis=1))
        for grp, (lo, hi) in zip(self.nz_groups, MIN_NZ_BUCKETS):
            _update_group(grp, mask, (min_nz >= lo) & (min_nz < hi), v_t, v_p, ev_t, ev_p, y64, p64)

    def finalize(self):
        overall = _finalize_group(self.overall, require_valid=True)
        zs = np.concatenate(self.zs_chunks) if self.zs_chunks else np.empty(0, dtype=np.float64)
        spot_ev = (
            np.concatenate(self.spot_ev_rmse_chunks)
            if self.spot_ev_rmse_chunks
            else np.empty(0, dtype=np.float64)
        )
        overall.update({
            "unreach_max": float(self.unreach_max),
            "zs_y_max": float(zs.max()) if zs.size else 0.0,
            "zs_y_p99": float(np.percentile(zs, 99)) if zs.size else 0.0,
            "spot_ev_rmse_p50": float(np.percentile(spot_ev, 50)) if spot_ev.size else None,
            "spot_ev_rmse_p95": float(np.percentile(spot_ev, 95)) if spot_ev.size else None,
        })
        spr_rows = []
        for grp, (lo, hi) in zip(self.spr_groups, SPR_BUCKETS):
            row = _finalize_group(grp)
            row["bucket"] = _format_interval(lo, hi, is_int=False)
            spr_rows.append(row)
        nz_rows = []
        for grp, (lo, hi) in zip(self.nz_groups, MIN_NZ_BUCKETS):
            row = _finalize_group(grp)
            row["bucket"] = _format_interval(lo, hi, is_int=True)
            nz_rows.append(row)
        return overall, {"SPR": spr_rows, "min_nz": nz_rows}


def eval_pair(onnx_path: str, prefix: str, batch: int, limit: int):
    """Evaluate one ONNX model on one memmap dataset prefix using CPUExecutionProvider."""
    import onnxruntime as ort_rt

    if batch <= 0:
        raise ValueError(f"--batch 必須 > 0，實得 {batch}")
    if limit < 0:
        raise ValueError(f"--limit 不可 < 0，實得 {limit}")

    manifest = read_manifest(prefix)
    in_dim = int(manifest["input_dim"])
    out_dim = int(manifest["output_dim"])
    out2 = 2 * out_dim
    mm, n = open_memmap(prefix, manifest)
    try:
        try:
            sess = ort_rt.InferenceSession(onnx_path, providers=PROVIDERS)
        except Exception as e:
            raise ValueError(f"無法載入 ONNX 模型 {onnx_path!r}: {e}") from e
        if sess.get_providers() != PROVIDERS:
            raise ValueError(f"ONNX session 非純 CPUExecutionProvider: {sess.get_providers()}")
        in_name = check_onnx_dims(sess, in_dim, out_dim)

        count = n if limit == 0 else min(limit, n)
        ev = StreamingEvaluator(in_dim, out_dim)
        for start in range(0, count, batch):
            end = min(start + batch, count)
            rows = np.asarray(mm[start:end])
            x_f32 = np.ascontiguousarray(rows[:, :in_dim], dtype=np.float32)
            y_f32 = np.ascontiguousarray(rows[:, in_dim : in_dim + out2], dtype=np.float32)
            pred = sess.run(None, {in_name: x_f32})[0]
            ev.update(x_f32, y_f32, pred)
    finally:
        close_memmap(mm)
        del mm

    overall, buckets = ev.finalize()
    meta = {
        "prefix": os.path.abspath(prefix),
        "onnx": os.path.abspath(onnx_path),
        "input_dim": in_dim,
        "output_dim": out_dim,
        "num_samples": int(n),
        "evaluated": int(count),
        "batch": int(batch),
        "providers": list(PROVIDERS),
    }
    return overall, buckets, meta


def _fmt_float(val, fmt=".4f"):
    return "None" if val is None else format(val, fmt)


def print_dataset_table(val_name: str, val_results: list):
    print(f"================ VAL={val_name} ================")
    for model_name, overall, buckets in val_results:
        print(
            f"[{model_name}] n={overall['count']} active={overall['active_count']} | "
            f"v_rel={_fmt_float(overall['v_rel'])} ev_rel={_fmt_float(overall['ev_rel'])} "
            f"raw_y_rel={_fmt_float(overall['raw_y_rel'])} | "
            f"unreach_max={overall['unreach_max']:.2e} zs_y_max={overall['zs_y_max']:.2e} "
            f"zs_y_p99={overall['zs_y_p99']:.2e} | "
            f"spot_ev_rmse p50={_fmt_float(overall['spot_ev_rmse_p50'])} "
            f"p95={_fmt_float(overall['spot_ev_rmse_p95'])}"
        )
        for bkind in ("SPR", "min_nz"):
            for row in buckets[bkind]:
                if row["count"] == 0:
                    print(f"  {bkind:6s} {row['bucket']:12s} n=   0")
                else:
                    print(
                        f"  {bkind:6s} {row['bucket']:12s} n={row['count']:4d} "
                        f"v_rel={_fmt_float(row['v_rel'])} ev_rel={_fmt_float(row['ev_rel'])} "
                        f"raw_y_rel={_fmt_float(row['raw_y_rel'])}"
                    )


def build_parser():
    ap = argparse.ArgumentParser(description="Turn/River CFVnet ONNX CPU 批次評測工具")
    ap.add_argument("--models", required=True, nargs="+", help="name=path.onnx 或 path.onnx")
    ap.add_argument("--vals", required=True, nargs="+", help="name=prefix 或 prefix（自動忽略 .bin/.json）")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-out", default=None, help="選填：輸出完整 JSON 報告路徑")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        models = parse_models(args.models)
        vals = parse_vals(args.vals)
        if args.batch <= 0:
            raise ValueError(f"--batch 必須 > 0，實得 {args.batch}")
        if args.limit < 0:
            raise ValueError(f"--limit 不可 < 0，實得 {args.limit}")

        report = {"generated_by": "eval_cfvnet.py", "providers": list(PROVIDERS), "results": {}}
        for val_name, prefix in vals:
            val_rows = []
            val_dict = {}
            for model_name, onnx_path in models:
                overall, buckets, meta = eval_pair(onnx_path, prefix, args.batch, args.limit)
                val_rows.append((model_name, overall, buckets))
                val_dict[model_name] = {"overall": overall, "buckets": buckets, "meta": meta}
            print_dataset_table(val_name, val_rows)
            report["results"][val_name] = val_dict

        if args.json_out:
            out_dir = os.path.dirname(os.path.abspath(args.json_out))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"JSON 報告已寫出: {args.json_out}")
    except Exception as e:
        print(f"錯誤: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
