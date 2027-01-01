"""Archive fidelity and exact-comparison failure contracts; no training or mock results."""

from pathlib import Path
import json, struct, tempfile, unittest
import numpy as np
import gradient_replay154 as G


class RecoveryContract(unittest.TestCase):
    def test_named_float32_tensor_roundtrip_keeps_steps_shapes_and_signed_zero(self):
        values = np.array([0.0, -0.0, 1.25, -2.5, 3.0, 4.0], dtype="<f4").reshape(2, 3)
        arrays = {
            "hidden.weight": values.copy(),
            "value.bias": np.array([[0.125], [-0.25]], dtype="<f4"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gradients.npz"
            result = G.write_archive(
                path,
                arrays,
                {
                    "captured_steps": 2,
                    "steps": [1, 2],
                    "parameter_order": list(arrays),
                    "inputs": {"test": "synthetic array fixture; no NN result"},
                },
            )
            metadata = G.validate_archive(path, result["metadata"])
            self.assertEqual(metadata["parameters"][0]["parameter_shape"], [3])
            self.assertEqual(metadata["parameters"][0]["array_shape"], [2, 3])
            with np.load(path, allow_pickle=False) as file:
                self.assertEqual(file["hidden.weight"].tobytes(), values.tobytes())
                self.assertTrue(np.signbit(file["hidden.weight"][0, 1]))
            # Byte corruption is detected by ZIP/array digest validation, not ignored.
            raw = bytearray(path.read_bytes())
            raw[len(raw) // 2] ^= 1
            path.write_bytes(raw)
            with self.assertRaises(Exception):
                G.validate_archive(path, result["metadata"])

    def test_one_ulp_scalar_disagreement_is_not_tolerance_matched(self):
        G.exact_scalar(1.0, 1.0, "exact")
        with self.assertRaises(G.ReplayMismatch):
            G.exact_scalar(float(np.nextafter(1.0, 2.0)), 1.0, "one_ulp")
        with self.assertRaises(G.ReplayMismatch):
            G.exact_scalar(float("nan"), 0.0, "nonfinite")

    def test_failed_prefix_archive_does_not_invent_uncomputed_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = G.write_archive(
                Path(tmp) / "failed.npz",
                {"hidden.bias": np.ones((3, 2), dtype="<f4")},
                {
                    "status": "failed",
                    "captured_steps": 3,
                    "steps": [1, 2, 3],
                    "updates_completed": 2,
                },
            )
            meta = G.validate_archive(result["path"], result["metadata"])
            self.assertEqual(meta["captured_steps"], 3)
            self.assertEqual(meta["parameters"][0]["array_shape"], [3, 2])


if __name__ == "__main__":
    unittest.main()
