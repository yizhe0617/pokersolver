#!/usr/bin/env python3
"""eval_cfvnet.py CPU-only 批次評測與串流指標數學的獨立單元與 CLI 測試。"""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper
import torch

from eval_cfvnet import StreamingEvaluator, main as eval_main, parse_models, parse_vals
from train_cfvnet import CfvNet


def _write_dataset(root: Path, name: str, x: np.ndarray, y: np.ndarray, **manifest_overrides):
    prefix = root / name
    n, in_dim = x.shape
    out2 = y.shape[1]
    out_dim = out2 // 2
    manifest = {
        "schema": "slab-nn-export/v1",
        "input_dim": int(in_dim),
        "output_dim": int(out_dim),
        "record_floats": int(in_dim + out2),
        "num_samples": int(n),
        "dtype": "f32",
        "byte_order": "little_endian",
        "layout": ["x", "y_oop", "y_ip"],
        "pot_normalized": True,
        "reach": "unnormalized_initial_weights",
        "status": "VALID",
    }
    manifest.update(manifest_overrides)
    rows = np.ascontiguousarray(np.concatenate((x, y), axis=1), dtype="<f4")
    rows.tofile(str(prefix) + ".bin")
    with open(str(prefix) + ".json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return prefix


def _export_cfvnet_onnx(path: Path, in_dim: int, out2: int, seed: int):
    torch.manual_seed(seed)
    model = CfvNet(
        in_dim,
        out2,
        16,
        2,
        torch.zeros(out2, dtype=torch.float32),
        torch.full((out2,), 0.35, dtype=torch.float32),
        target_mode="rsum_ev",
        zero_sum_head=True,
        arch="resnet",
        rich_inputs=True,
    )
    model.eval()
    dummy = torch.zeros(1, in_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["pbs"],
        output_names=["cfv"],
        dynamic_axes={"pbs": {0: "batch"}, "cfv": {0: "batch"}},
        opset_version=17,
    )
    return model


def _export_constant_nan_onnx(path: Path, in_dim: int, out2: int):
    x_info = helper.make_tensor_value_info("pbs", TensorProto.FLOAT, [None, in_dim])
    y_info = helper.make_tensor_value_info("cfv", TensorProto.FLOAT, [None, out2])
    zero_w = helper.make_tensor(
        "zero_w", TensorProto.FLOAT, [in_dim, out2], [0.0] * (in_dim * out2)
    )
    nan_b = helper.make_tensor("nan_b", TensorProto.FLOAT, [out2], [float("nan")] * out2)
    mm = helper.make_node("MatMul", ["pbs", "zero_w"], ["mm_out"])
    add = helper.make_node("Add", ["mm_out", "nan_b"], ["cfv"])
    graph = helper.make_graph([mm, add], "nan_graph", [x_info], [y_info], initializer=[zero_w, nan_b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


class EvalCfvnetMathTest(unittest.TestCase):
    def test_streaming_matches_dense_numpy_and_buckets(self):
        rng = np.random.default_rng(123)
        n, out_dim = 5, 20
        in_dim = 2 * out_dim + 4  # 2*out_dim + meta(2) + spr + rake
        x = np.zeros((n, in_dim), dtype=np.float32)
        y = np.zeros((n, 2 * out_dim), dtype=np.float32)
        pred = np.zeros((n, 2 * out_dim), dtype=np.float32)

        sprs = [0.4, 1.5, 3.0, 7.5, 0.9]
        nz_counts = [(2, 3), (18, 20), (16, 17), (1, 1), (19, 18)]
        for i in range(n):
            k0, k1 = nz_counts[i]
            x[i, :k0] = rng.uniform(0.1, 1.0, size=k0)
            x[i, out_dim : out_dim + k1] = rng.uniform(0.1, 1.0, size=k1)
            x[i, in_dim - 2] = sprs[i]
            y[i, :k0] = rng.uniform(-0.8, 0.8, size=k0)
            y[i, out_dim : out_dim + k1] = rng.uniform(-0.8, 0.8, size=k1)
            pred[i] = y[i] + rng.normal(0.0, 0.15, size=2 * out_dim)
        # Keep unreached entries nonzero on row 0 to test unreach_max tracking.
        pred[0, 10] = -0.375
        pred[1:, :] = np.where(
            np.concatenate((x[1:, :out_dim] > 0, x[1:, out_dim : 2 * out_dim] > 0), axis=1),
            pred[1:, :],
            0.0,
        )

        ev = StreamingEvaluator(in_dim, out_dim)
        for st in range(0, n, 2):
            ev.update(x[st : st + 2], y[st : st + 2], pred[st : st + 2])
        overall, buckets = ev.finalize()

        # Dense ground truth computation
        x64 = x.astype(np.float64)
        y64 = y.astype(np.float64)
        p64 = pred.astype(np.float64)
        r0, r1 = x64[:, :out_dim], x64[:, out_dim : 2 * out_dim]
        mask = np.concatenate((r0 > 0, r1 > 0), axis=1)
        rsum0 = np.maximum(r0.sum(1, keepdims=True), 1e-8)
        rsum1 = np.maximum(r1.sum(1, keepdims=True), 1e-8)
        spr_pos = np.maximum(x64[:, in_dim - 2 : in_dim - 1], 0.0)
        ev_t = np.concatenate((y64[:, :out_dim] * rsum0, y64[:, out_dim:] * rsum1), axis=1)
        ev_p = np.concatenate((p64[:, :out_dim] * rsum0, p64[:, out_dim:] * rsum1), axis=1)
        v_t = ev_t / (1.0 + spr_pos)
        v_p = ev_p / (1.0 + spr_pos)

        v_rmse_exp = math.sqrt(((v_p - v_t)[mask] ** 2).mean())
        ev_rmse_exp = math.sqrt(((ev_p - ev_t)[mask] ** 2).mean())
        raw_rmse_exp = math.sqrt(((p64 - y64)[mask] ** 2).mean())
        self.assertAlmostEqual(overall["v_rmse"], v_rmse_exp, places=12)
        self.assertAlmostEqual(overall["v_rel"], v_rmse_exp / float(np.std(v_t[mask])), places=12)
        self.assertAlmostEqual(overall["ev_rmse"], ev_rmse_exp, places=12)
        self.assertAlmostEqual(overall["ev_rel"], ev_rmse_exp / float(np.std(ev_t[mask])), places=12)
        self.assertAlmostEqual(overall["raw_y_rmse"], raw_rmse_exp, places=12)
        self.assertAlmostEqual(overall["raw_y_rel"], raw_rmse_exp / float(np.std(y64[mask])), places=12)
        self.assertAlmostEqual(overall["unreach_max"], 0.375, places=6)

        zs = np.abs((r0 * p64[:, :out_dim]).sum(1) + (r1 * p64[:, out_dim:]).sum(1))
        self.assertAlmostEqual(overall["zs_y_max"], float(zs.max()), places=12)
        self.assertAlmostEqual(overall["zs_y_p99"], float(np.percentile(zs, 99)), places=12)

        spot_rmses = [math.sqrt(((ev_p[i] - ev_t[i])[mask[i]] ** 2).mean()) for i in range(n)]
        self.assertAlmostEqual(overall["spot_ev_rmse_p50"], float(np.percentile(spot_rmses, 50)), places=12)
        self.assertAlmostEqual(overall["spot_ev_rmse_p95"], float(np.percentile(spot_rmses, 95)), places=12)

        # Verify SPR bucket [0, 1) has spots 0 & 4, and min_nz empty buckets [50,120), [120,inf)
        self.assertEqual(buckets["SPR"][0]["count"], 2)
        self.assertEqual(buckets["min_nz"][0]["count"], 2)  # min_nz=2, min_nz=1
        self.assertEqual(buckets["min_nz"][1]["count"], 3)  # min_nz=18,16,18
        self.assertEqual(buckets["min_nz"][2]["count"], 0)
        self.assertIsNone(buckets["min_nz"][2]["ev_rel"])
        self.assertEqual(buckets["min_nz"][3]["count"], 0)

    def test_all_reachable_gives_exact_zero_unreach_max(self):
        x = np.array([[1.0, 2.0, 1.0, 1.0, 1.0, 0.0], [0.5, 0.5, 2.0, 1.0, 2.0, 0.0]], dtype=np.float32)
        y = np.array([[0.2, -0.1, 0.1, -0.3], [-0.4, 0.2, 0.05, 0.1]], dtype=np.float32)
        pred = y * 0.5
        ev = StreamingEvaluator(6, 2)
        ev.update(x, y, pred)
        overall, _ = ev.finalize()
        self.assertEqual(overall["unreach_max"], 0.0)


class EvalCfvnetCliTest(unittest.TestCase):
    def test_end_to_end_cli_multi_model_val_limit_and_json_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dim, out_dim = 8, 2
            rng = np.random.default_rng(7)
            x1 = np.array([
                [0.2, 0.0, 1.0, 2.0, 1.0, 0.0, 0.5, 0.0],
                [0.5, 0.5, 0.3, 0.7, 0.0, 1.0, 2.0, 0.0],
                [1.0, 0.2, 0.4, 0.0, 1.0, 0.0, 6.0, 0.0],
                [0.8, 0.4, 0.9, 0.1, 0.0, 1.0, 3.2, 0.0],
            ], dtype=np.float32)
            y1 = np.array([
                [0.4, 0.0, -0.04, -0.02],
                [0.1, -0.3, 0.1, 0.1],
                [-0.2, 0.5, 0.25, 0.0],
                [0.2, -0.2, -0.08, -0.08],
            ], dtype=np.float32)
            x2 = np.concatenate((x1, x1 * np.array([1.2, 0.5, 0.8, 1.1, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)), axis=0)
            y2 = np.concatenate((y1, y1 + rng.normal(0.0, 0.05, size=y1.shape).astype(np.float32)), axis=0)

            p1 = _write_dataset(root, "val_alpha", x1, y1)
            p2 = _write_dataset(root, "val_beta", x2, y2)
            m1 = root / "m_one.onnx"
            m2 = root / "m_two.onnx"
            _export_cfvnet_onnx(m1, in_dim, 2 * out_dim, seed=1)
            _export_cfvnet_onnx(m2, in_dim, 2 * out_dim, seed=2)

            json_out = root / "sub" / "report.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("eval_cfvnet.py")),
                    "--models", f"custom_m1={m1}", str(m2),
                    "--vals", f"{p1}.bin", f"beta={p2}",
                    "--batch", "2",
                    "--limit", "3",
                    "--json-out", str(json_out),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue(json_out.is_file())
            with open(json_out, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertEqual(rep["providers"], ["CPUExecutionProvider"])
            self.assertEqual(set(rep["results"].keys()), {"val_alpha", "beta"})
            self.assertEqual(set(rep["results"]["val_alpha"].keys()), {"custom_m1", "m_two"})
            self.assertEqual(rep["results"]["beta"]["custom_m1"]["meta"]["evaluated"], 3)
            self.assertEqual(rep["results"]["beta"]["custom_m1"]["overall"]["count"], 3)
            self.assertLess(rep["results"]["val_alpha"]["m_two"]["overall"]["unreach_max"], 1e-12)
            self.assertLess(rep["results"]["val_alpha"]["m_two"]["overall"]["zs_y_max"], 1e-5)

    def test_fail_closed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.ones((2, 8), dtype=np.float32)
            y = np.array([[0.1, -0.1, 0.2, -0.2], [0.3, -0.3, -0.1, 0.1]], dtype=np.float32)
            valid_p = _write_dataset(root, "valid", x, y)
            bad_status_p = _write_dataset(root, "bad_status", x, y, status="INVALID")
            m_ok = root / "ok.onnx"
            m_wrong_dim = root / "wrong_dim.onnx"
            m_nan = root / "nan.onnx"
            _export_cfvnet_onnx(m_ok, 8, 4, seed=3)
            _export_cfvnet_onnx(m_wrong_dim, 10, 4, seed=4)
            _export_constant_nan_onnx(m_nan, 8, 4)

            self.assertEqual(eval_main(["--models", str(m_ok), "--vals", str(valid_p), "--batch", "0"]), 2)
            self.assertEqual(eval_main(["--models", f"dup={m_ok}", f"dup={m_ok}", "--vals", str(valid_p)]), 2)
            self.assertEqual(eval_main(["--models", str(root / "missing.onnx"), "--vals", str(valid_p)]), 2)
            self.assertEqual(eval_main(["--models", str(m_ok), "--vals", str(bad_status_p)]), 2)
            self.assertEqual(eval_main(["--models", str(m_wrong_dim), "--vals", str(valid_p)]), 2)
            self.assertEqual(eval_main(["--models", str(m_nan), "--vals", str(valid_p)]), 2)

            with self.assertRaisesRegex(ValueError, "重複"):
                parse_models([f"a={m_ok}", f"a={m_ok}"])
            with self.assertRaisesRegex(ValueError, "重複"):
                parse_vals([str(valid_p), f"{valid_p}.bin"])


if __name__ == "__main__":
    unittest.main()
