#!/usr/bin/env python3
"""train_cfvnet.py 多 shard memmap 契約的最小可執行測試。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from train_cfvnet import (CfvNet, ShardedMemmap, current_data_label_stds,
                          build_checkpoint_metadata, init_architecture,
                          load_init_checkpoint, load_init_model, masked_mse_sum_count,
                          reachable_output_mask, renormalize_init_model,
                          streaming_reachable_label_stats, read_manifest,
                          selected_metric, split_train_val, summarize_validation_metrics,
                          validate_init_schema)


def write_shard(root, name, count, base, **overrides):
    prefix = root / name
    manifest = {
        "schema": "slab-nn-export/v1",
        "input_dim": 2,
        "output_dim": 1,
        "record_floats": 4,
        "num_samples": count,
        "dtype": "f32",
        "byte_order": "little_endian",
        "layout": ["x", "y_oop", "y_ip"],
        "pot_normalized": True,
        "reach": "unnormalized_initial_weights",
    }
    manifest.update(overrides)
    rows = np.arange(
        base, base + count * manifest["record_floats"], dtype="<f4"
    ).reshape(count, manifest["record_floats"])
    rows.tofile(str(prefix) + ".bin")
    with open(str(prefix) + ".json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return str(prefix), rows


class ShardedMemmapTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.a, self.rows_a = write_shard(root, "a", 3, 0)
        self.b, self.rows_b = write_shard(root, "b", 5, 100)

    def tearDown(self):
        self.tmp.cleanup()

    def test_global_mapping_first_boundary_last(self):
        data = ShardedMemmap([self.a, self.b])
        np.testing.assert_array_equal(data.row(0), self.rows_a[0])
        np.testing.assert_array_equal(data.row(3), self.rows_b[0])
        np.testing.assert_array_equal(data.row(7), self.rows_b[-1])
        np.testing.assert_array_equal(
            data.read_rows([7, 0, 3]),
            np.stack([self.rows_b[-1], self.rows_a[0], self.rows_b[0]]),
        )

    def test_exact_val_is_excluded_and_other_shard_is_all_train(self):
        data = ShardedMemmap([self.a, self.b])
        selected, counts = data.select_indices(4)
        np.testing.assert_array_equal(counts, [2, 2])
        np.random.seed(7)
        train, val = split_train_val(selected, val_shard=0, val_frac=0.5)
        self.assertTrue(set(val).issubset(set(selected[0])))
        self.assertTrue(set(val).isdisjoint(set(train)))
        self.assertTrue(set(selected[1]).issubset(set(train)))
        self.assertTrue(set(selected[0]) - set(val) <= set(train))

    def test_manifest_mismatch_fails_before_training(self):
        bad, _ = write_shard(
            Path(self.tmp.name), "bad", 2, 200, input_dim=3, record_floats=5
        )
        with self.assertRaisesRegex(ValueError, "input_dim"):
            ShardedMemmap([self.a, bad])

    def test_invalid_status_fails_fast(self):
        bad, _ = write_shard(Path(self.tmp.name), "invalid", 1, 300,
                             status="INVALID_DO_NOT_TRAIN")
        with self.assertRaisesRegex(ValueError, "status invalid"):
            read_manifest(bad)

    def test_valid_status_is_accepted(self):
        valid, _ = write_shard(Path(self.tmp.name), "valid", 1, 400, status="VALID")
        self.assertEqual(read_manifest(valid)["status"], "VALID")

    def test_missing_status_remains_compatible(self):
        legacy, _ = write_shard(Path(self.tmp.name), "legacy", 1, 500)
        self.assertNotIn("status", read_manifest(legacy))

    def test_single_shard_keeps_first_n_and_seeded_random_split(self):
        data = ShardedMemmap([self.a])
        selected, counts = data.select_indices(2)
        np.testing.assert_array_equal(counts, [2])
        np.testing.assert_array_equal(selected[0], [0, 1])
        np.random.seed(19)
        expected = np.random.permutation(2)
        np.random.seed(19)
        train, val = split_train_val(selected, val_shard=0, val_frac=0.5)
        np.testing.assert_array_equal(val, expected[:1])
        np.testing.assert_array_equal(train, expected[1:])


class ReachableLossTest(unittest.TestCase):
    def test_mask_mapping_and_active_denominator(self):
        x = torch.tensor([[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 4.0, 0.0]])
        mask = reachable_output_mask(x, output_dim=2)
        self.assertEqual(mask.tolist(), [[True, False, False, True], [False, True, True, False]])
        pred = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        target = torch.zeros_like(pred)
        error_sum, active = masked_mse_sum_count(pred, target, mask)
        self.assertEqual(active, 4)
        self.assertEqual(float(error_sum), 1.0 + 16.0 + 36.0 + 49.0)

    def test_zero_active_fails(self):
        mask = torch.zeros(1, 4, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "zero active labels"):
            masked_mse_sum_count(torch.ones(1, 4), torch.zeros(1, 4), mask)

    def test_default_dense_metric_and_selection_are_unchanged(self):
        metrics = summarize_validation_metrics(4.0, 4, 1.0, 1, 2.0, 1.0)
        self.assertEqual(metrics["dense_rmse"], 1.0)
        self.assertEqual(selected_metric(metrics, "dense"), (0.5, "dense_rel_rmse"))
        self.assertEqual(selected_metric(metrics, "reachable"), (1.0, "reachable_rel_rmse"))

    def test_partial_inactive_channels_use_fallback_stats(self):
        class Dataset:
            def __init__(self, rows):
                self.rows = rows

            def read_rows(self, idx):
                return self.rows[np.asarray(idx, dtype=np.int64)]

        rows = np.asarray([[1.0, 0.0, 10.0, 20.0],
                           [1.0, 0.0, 12.0, 22.0]], dtype=np.float32)
        mean, std, scalar_std, meta = streaming_reachable_label_stats(
            Dataset(rows), np.array([0, 1]), 2, 1, 2,
            fallback_mean=np.array([100.0, 200.0], dtype=np.float32),
            fallback_std=np.array([10.0, 20.0], dtype=np.float32),
            return_meta=True,
        )
        np.testing.assert_allclose(mean, [11.0, 200.0])
        np.testing.assert_allclose(std, [1.0, 20.0])
        self.assertGreater(scalar_std, 0.0)
        self.assertEqual(meta["active_label_count"], 2)
        self.assertEqual(meta["active_channel_count"], 1)
        self.assertEqual(meta["inactive_channel_count"], 1)
        self.assertEqual(meta["inactive_channel_fallback"],
                         "inactive_channels_use_fallback_stats")

    def test_all_inactive_population_fails(self):
        class Dataset:
            def read_rows(self, idx):
                return np.asarray([[0.0, 0.0, 1.0, 2.0]], dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "zero active labels"):
            streaming_reachable_label_stats(
                Dataset(), np.array([0]), 2, 1, 1,
                fallback_mean=np.array([10.0, 20.0], dtype=np.float32),
                fallback_std=np.array([1.0, 2.0], dtype=np.float32),
            )


class InitCheckpointTest(unittest.TestCase):
    def make_checkpoint(self, root):
        mean = torch.tensor([1.25, -2.5])
        std = torch.tensor([0.5, 3.0])
        model = CfvNet(2, 2, 4, 2, mean, std)
        checkpoint = {
            "model": model.state_dict(),
            "args": {"width": 99, "depth": 99},
            "effective_architecture": {"width": 4, "depth": 2},
            "manifest": {
                "schema": "slab-nn-export/v1", "input_dim": 2, "output_dim": 1,
                "record_floats": 4, "dtype": "f32", "byte_order": "little_endian",
                "layout": ["x", "y_oop", "y_ip"], "pot_normalized": True,
                "reach": "unnormalized_initial_weights",
            },
            "dataset": {"train_label_std": 2.0, "validation_label_std": 1.5},
        }
        path = Path(root) / "init.pt"
        torch.save(checkpoint, path)
        return path, checkpoint

    def test_init_loads_weights_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, checkpoint = self.make_checkpoint(tmp)
            loaded = load_init_checkpoint(path)
            self.assertTrue(torch.equal(loaded["model"]["y_mean"], checkpoint["model"]["y_mean"]))
            self.assertTrue(torch.equal(loaded["model"]["y_std"], checkpoint["model"]["y_std"]))
            model = CfvNet(2, 2, 4, 2, loaded["model"]["y_mean"], loaded["model"]["y_std"])
            model.load_state_dict(loaded["model"])
            for key, value in loaded["model"].items():
                self.assertTrue(torch.equal(model.state_dict()[key], value))

    def test_checkpoint_architecture_wins_over_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.make_checkpoint(tmp)
            loaded = load_init_checkpoint(path)
            self.assertEqual(init_architecture(type("Args", (), {"width": 99, "depth": 99})(), loaded), (4, 2))

    def test_two_generation_chain_loads_effective_architecture_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.make_checkpoint(tmp)
            first = load_init_checkpoint(path)
            first_model = CfvNet(2, 2, *init_architecture(None, first),
                                 first["model"]["y_mean"], first["model"]["y_std"])
            load_init_model(first_model, first)
            second_path = Path(tmp) / "second.pt"
            torch.save({"model": first_model.state_dict(),
                        "args": {"width": 777, "depth": 777},
                        "effective_architecture": {"width": 4, "depth": 2},
                        "manifest": first["manifest"]}, second_path)
            second = load_init_checkpoint(second_path)
            second_model = CfvNet(2, 2, *init_architecture(None, second),
                                  second["model"]["y_mean"], second["model"]["y_std"])
            load_init_model(second_model, second)
            self.assertEqual(init_architecture(None, second), (4, 2))
            for key, value in first_model.state_dict().items():
                self.assertTrue(torch.equal(second_model.state_dict()[key], value))

    def test_current_validation_denominator_is_not_init_stat(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix, _ = write_shard(Path(tmp), "stats", 3, 0)
            data = ShardedMemmap([prefix])
            train_std, val_std = current_data_label_stds(
                data, np.array([0, 1]), np.array([2]), 2, 2, 2
            )
            self.assertAlmostEqual(train_std, (4.25) ** 0.5)
            self.assertAlmostEqual(val_std, 0.5)
            del data

    def test_schema_mismatch_fails_but_reach_transition_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, checkpoint = self.make_checkpoint(tmp)
            target = dict(checkpoint["manifest"], reach="forward_sparse_fractional_v1")
            self.assertEqual(validate_init_schema(checkpoint, target)["target_reach"],
                             "forward_sparse_fractional_v1")
            bad = dict(target, record_floats=5)
            with self.assertRaisesRegex(ValueError, "record_floats"):
                validate_init_schema(checkpoint, bad)

    def test_forward_preserves_checkpoint_destandardization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.make_checkpoint(tmp)
            loaded = load_init_checkpoint(path)
            model = CfvNet(2, 2, 4, 2, loaded["model"]["y_mean"], loaded["model"]["y_std"])
            load_init_model(model, loaded)
            x = torch.zeros(1, 2)
            torch.testing.assert_close(model(x), model(x, raw=True) * model.y_std + model.y_mean)

    def test_metadata_separates_init_and_current_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, checkpoint = self.make_checkpoint(tmp)
            loaded = load_init_checkpoint(path)
            model = CfvNet(2, 2, 4, 2, loaded["model"]["y_mean"], loaded["model"]["y_std"])
            args = type("Args", (), {"width": 99, "depth": 99})()
            dataset_meta = {"current_data_stats": {
                "train_label_std": 8.0, "validation_label_std": 7.0}}
            metadata = build_checkpoint_metadata(
                model, args, 4, 2, checkpoint["manifest"], dataset_meta,
                0.12,
                {"best_metric": "dense_rel_rmse", "dense_rmse": 1.0,
                 "dense_rel_rmse": 0.12, "reachable_rmse": 2.0,
                 "reachable_rel_rmse": 0.24},
                3, 0, path,
                {"source": "current_data_renormalized", "renormalized": True}
            )
            self.assertEqual(metadata["effective_architecture"], {"width": 4, "depth": 2})
            self.assertTrue(metadata["init"]["optimizer_reinitialized"])
            self.assertEqual(metadata["init"]["epoch_start"], 0)
            self.assertEqual(metadata["data_stats"]["validation_label_std"], 7.0)
            self.assertEqual(metadata["normalization"]["source"], "current_data_renormalized")
            self.assertTrue(metadata["normalization"]["renormalized"])

    def test_init_renormalization_preserves_forward_values(self):
        old_mean = torch.tensor([1.0, -2.0])
        old_std = torch.tensor([2.0, 3.0])
        new_mean = torch.tensor([4.0, 5.0])
        new_std = torch.tensor([5.0, 7.0])
        model = CfvNet(2, 2, 4, 1, old_mean.clone(), old_std.clone())
        before = model(torch.tensor([[0.25, -0.5], [1.0, 2.0]])).detach()
        renormalize_init_model(model, old_mean, old_std, new_mean, new_std)
        after = model(torch.tensor([[0.25, -0.5], [1.0, 2.0]])).detach()
        torch.testing.assert_close(after, before, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(model.y_mean, new_mean)
        torch.testing.assert_close(model.y_std, new_std)

    def test_init_renormalization_preserves_forward_values_with_inactive_channel(self):
        old_mean = torch.tensor([1.0, -2.0])
        old_std = torch.tensor([2.0, 3.0])
        # Channel 1 is inactive in the current population and keeps these fallback stats.
        new_mean = torch.tensor([4.0, -2.0])
        new_std = torch.tensor([5.0, 3.0])
        model = CfvNet(2, 2, 4, 1, old_mean.clone(), old_std.clone())
        x = torch.tensor([[0.25, -0.5], [1.0, 2.0]])
        before = model(x).detach()
        renormalize_init_model(model, old_mean, old_std, new_mean, new_std)
        torch.testing.assert_close(model(x), before, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(model.y_mean, new_mean)
        torch.testing.assert_close(model.y_std, new_std)

    def test_tiny_main_reachable_renorm_records_fallback_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "tiny"
            manifest = {
                "schema": "slab-nn-export/v1", "input_dim": 2, "output_dim": 1,
                "record_floats": 4, "num_samples": 4, "dtype": "f32",
                "byte_order": "little_endian", "layout": ["x", "y_oop", "y_ip"],
                "pot_normalized": True, "reach": "unnormalized_initial_weights",
            }
            rows = np.asarray([[1.0, 0.0, 10.0, 20.0],
                               [1.0, 0.0, 11.0, 21.0],
                               [1.0, 0.0, 12.0, 22.0],
                               [1.0, 0.0, 13.0, 23.0]], dtype="<f4")
            rows.tofile(str(prefix) + ".bin")
            with open(str(prefix) + ".json", "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            init_mean = torch.tensor([100.0, 200.0])
            init_std = torch.tensor([10.0, 20.0])
            init_model = CfvNet(2, 2, 4, 1, init_mean, init_std)
            init_path = root / "init.pt"
            torch.save({
                "model": init_model.state_dict(),
                "args": {"width": 4, "depth": 1},
                "effective_architecture": {"width": 4, "depth": 1},
                "manifest": manifest,
            }, init_path)
            out = root / "tiny_out"
            result = subprocess.run([
                sys.executable, str(Path(__file__).with_name("train_cfvnet.py")),
                "--data", str(prefix), "--init", str(init_path), "--out", str(out),
                "--epochs", "1", "--batch", "2", "--lr", "1e-4",
                "--val-frac", "0.5", "--seed", "0", "--device", "cpu",
                "--loss-mode", "reachable", "--renorm-init-current",
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metadata = torch.load(str(out) + ".pt", map_location="cpu", weights_only=True)
            stats = metadata["normalization"]["reachable_stats"]
            self.assertEqual(stats["active_channel_count"], 1)
            self.assertEqual(stats["inactive_channel_count"], 1)
            self.assertEqual(stats["inactive_channel_fallback"],
                             "inactive_channels_use_fallback_stats")

    def test_malformed_checkpoint_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            torch.save({"model": {}}, path)
            with self.assertRaisesRegex(ValueError, "requires model, args, and manifest"):
                load_init_checkpoint(path)

    def test_model_state_architecture_mismatch_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, checkpoint = self.make_checkpoint(tmp)
            loaded = load_init_checkpoint(path)
            model = CfvNet(2, 2, 8, 2, loaded["model"]["y_mean"], loaded["model"]["y_std"])
            with self.assertRaisesRegex(ValueError, "architecture/state mismatch"):
                load_init_model(model, loaded)


class RsumSprTargetModeTest(unittest.TestCase):
    def _sample_inputs(self):
        # in_dim=8 (h0[2] + h1[2] + board/meta[2] + spr + rake), out_dim=4 (output_dim=2)
        return torch.tensor(
            [
                [0.2, 0.0, 4.0, 12.0, 1.0, 0.0, 2.5, 0.0],
                [0.01, 0.02, 0.0, 0.05, 0.0, 1.0, 9.0, 0.0],
                [50.0, 25.0, 0.5, 0.25, 0.3, 0.7, 0.2, 0.0],
            ],
            dtype=torch.float32,
        )

    def test_rsum_spr_scale_invariance_zero_sum_and_empty_input(self):
        torch.manual_seed(42)
        model = CfvNet(
            8, 4, 16, 2,
            torch.zeros(4, dtype=torch.float32),
            torch.full((4,), 0.25, dtype=torch.float32),
            target_mode="rsum_spr",
            zero_sum_head=True,
        )
        model.eval()
        x = self._sample_inputs()
        with torch.no_grad():
            y = model(x)
            x_scaled = x.clone()
            x_scaled[:, :2] *= 0.01
            x_scaled[:, 2:4] *= 100.0
            y_scaled = model(x_scaled)

        # Scaling r0 -> c0*r0 and r1 -> c1*r1 must yield y0 / c0 and y1 / c1.
        torch.testing.assert_close(y_scaled[:, :2], y[:, :2] * 100.0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y_scaled[:, 2:4], y[:, 2:4] * 0.01, rtol=1e-5, atol=1e-5)

        # Unreachable outputs (r == 0) must be exact 0.0.
        self.assertEqual(float(y[0, 1]), 0.0)
        self.assertEqual(float(y[1, 2]), 0.0)

        # Exact zero-sum across weighted outputs: sum(r0*y0) + sum(r1*y1) == 0.
        zs = ((x[:, :2] * y[:, :2]).sum(dim=-1) + (x[:, 2:4] * y[:, 2:4]).sum(dim=-1)).abs()
        self.assertLess(float(zs.max()), 1e-5)

        # All-zero input must produce exact finite 0.0.
        with torch.no_grad():
            y_zero = model(torch.zeros(2, 8, dtype=torch.float32))
        self.assertTrue(torch.isfinite(y_zero).all())
        torch.testing.assert_close(y_zero, torch.zeros_like(y_zero))

    def test_rsum_spr_onnx_export_parity_and_scale_invariance(self):
        import onnxruntime as ort_rt

        torch.manual_seed(7)
        model = CfvNet(
            8, 4, 16, 2,
            torch.zeros(4, dtype=torch.float32),
            torch.full((4,), 0.3, dtype=torch.float32),
            target_mode="rsum_spr",
            zero_sum_head=True,
        )
        model.eval()
        x = self._sample_inputs()
        x_scaled = x.clone()
        x_scaled[:, :2] *= 0.005
        x_scaled[:, 2:4] *= 40.0
        zeros = torch.zeros(1, 8, dtype=torch.float32)

        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "rsum_spr.onnx"
            torch.onnx.export(
                model, zeros, str(onnx_path),
                input_names=["pbs"], output_names=["cfv"],
                dynamic_axes={"pbs": {0: "batch"}, "cfv": {0: "batch"}},
                opset_version=17,
            )
            sess = ort_rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            onnx_zeros = sess.run(None, {in_name: zeros.numpy()})[0]
            onnx_x = sess.run(None, {in_name: x.numpy()})[0]
            onnx_scaled = sess.run(None, {in_name: x_scaled.numpy()})[0]

        np.testing.assert_allclose(onnx_zeros, np.zeros((1, 4), dtype=np.float32), atol=1e-6)
        with torch.no_grad():
            torch_x = model(x).numpy()
        np.testing.assert_allclose(onnx_x, torch_x, rtol=1e-4, atol=1e-4)

        # v-space parity check
        x_np = x.numpy()
        spr = np.maximum(x_np[:, 6:7], 0.0)
        s0 = x_np[:, :2].sum(axis=1, keepdims=True) / (1.0 + spr)
        s1 = x_np[:, 2:4].sum(axis=1, keepdims=True) / (1.0 + spr)
        v_onnx = np.concatenate((onnx_x[:, :2] * s0, onnx_x[:, 2:4] * s1), axis=1)
        v_torch = np.concatenate((torch_x[:, :2] * s0, torch_x[:, 2:4] * s1), axis=1)
        self.assertLess(float(np.abs(v_onnx - v_torch).max()), 1e-5)

        # ONNX scale invariance & zero-sum
        np.testing.assert_allclose(onnx_scaled[:, :2], onnx_x[:, :2] * 200.0, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(onnx_scaled[:, 2:4], onnx_x[:, 2:4] * 0.025, rtol=1e-4, atol=1e-4)
        zs = np.abs((x_np[:, :2] * onnx_x[:, :2]).sum(axis=1) + (x_np[:, 2:4] * onnx_x[:, 2:4]).sum(axis=1))
        self.assertLess(float(zs.max()), 1e-5)

    def test_rsum_spr_cli_end_to_end_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "rsum_smoke"
            manifest = {
                "schema": "slab-nn-export/v1", "input_dim": 8, "output_dim": 2,
                "record_floats": 12, "num_samples": 4, "dtype": "f32",
                "byte_order": "little_endian", "layout": ["x", "y_oop", "y_ip"],
                "pot_normalized": True, "reach": "unnormalized_initial_weights",
            }
            # Rows constructed so sum(r0*y0) + sum(r1*y1) == 0.
            rows = np.asarray([
                [0.1, 0.2, 0.3, 0.4, 1.0, 0.0, 1.0, 0.0, 0.6, -0.3, 0.2, -0.15],
                [2.0, 0.0, 0.5, 0.5, 0.0, 1.0, 3.0, 0.0, 0.1, 0.0, -0.2, -0.2],
                [0.05, 0.1, 1.0, 2.0, 0.5, 0.5, 5.0, 0.0, -1.0, 0.5, 0.1, -0.05],
                [1.0, 1.0, 0.2, 0.8, 0.2, 0.8, 0.5, 0.0, 0.2, -0.2, 0.5, -0.125],
            ], dtype="<f4")
            rows.tofile(str(prefix) + ".bin")
            with open(str(prefix) + ".json", "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            out = root / "out_rsum"
            result = subprocess.run([
                sys.executable, str(Path(__file__).with_name("train_cfvnet.py")),
                "--data", str(prefix), "--out", str(out),
                "--target-mode", "rsum_spr", "--zero-sum-head", "--loss-mode", "reachable",
                "--weight-decay", "1e-4", "--cosine-lr", "--grad-clip", "1.0",
                "--epochs", "2", "--batch", "2", "--lr", "1e-3",
                "--width", "8", "--depth", "1", "--val-frac", "0.5", "--seed", "0", "--device", "cpu",
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            meta = torch.load(str(out) + ".pt", map_location="cpu", weights_only=True)
            self.assertEqual(meta["normalization"]["target_mode"], "rsum_spr")
            self.assertTrue(meta["normalization"]["zero_sum_head"])
            self.assertTrue((Path(str(out) + ".onnx")).exists())

    def test_init_target_mode_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prefix = root / "tiny"
            manifest = {
                "schema": "slab-nn-export/v1", "input_dim": 8, "output_dim": 2,
                "record_floats": 12, "num_samples": 4, "dtype": "f32",
                "byte_order": "little_endian", "layout": ["x", "y_oop", "y_ip"],
                "pot_normalized": True, "reach": "unnormalized_initial_weights",
            }
            rows = np.ones((4, 12), dtype="<f4")
            rows.tofile(str(prefix) + ".bin")
            with open(str(prefix) + ".json", "w", encoding="utf-8") as f:
                json.dump(manifest, f)

            init_model = CfvNet(8, 4, 8, 1, torch.zeros(4), torch.ones(4), target_mode="raw")
            init_path = root / "init_raw.pt"
            torch.save({
                "model": init_model.state_dict(),
                "args": {"width": 8, "depth": 1},
                "effective_architecture": {"width": 8, "depth": 1},
                "manifest": manifest,
                "normalization": {"target_mode": "raw", "zero_sum_head": False},
            }, init_path)

            out = root / "bad_out"
            result = subprocess.run([
                sys.executable, str(Path(__file__).with_name("train_cfvnet.py")),
                "--data", str(prefix), "--init", str(init_path), "--out", str(out),
                "--target-mode", "rsum_spr", "--epochs", "1", "--batch", "2",
                "--width", "8", "--depth", "1", "--val-frac", "0.5", "--device", "cpu",
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("target_mode", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
