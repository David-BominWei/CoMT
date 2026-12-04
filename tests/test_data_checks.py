"""CPU-only regression checks: python -m unittest discover -s tests -p test_data_checks.py."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cache_check", ROOT / "scripts/check_sft_caches.py")
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)
# Test the standalone verifier without requiring datasets or downloading training data.
tree = ast.parse((ROOT / "scripts/prepare_data.py").read_text())
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_v2_ids")
namespace = {"json": json}
exec(compile(ast.Module(body=[node], type_ignores=[]), "verify_v2_ids", "exec"), namespace)
verify = namespace["verify_v2_ids"]


class DataChecks(unittest.TestCase):
    def test_valid_and_missing_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "cache.npz")
            np.savez(p, field=np.zeros((2, 2)), grid=np.array([2, 2]))
            self.assertIsNone(cache.problem(p, ("field", "grid")))
            self.assertEqual(cache.problem(p, ("levels",)), "no levels")

    def test_invalid_array_inside_valid_zip(self):
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "cache.npz")
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("field.npy", b"not a numpy array")
            self.assertIsNotNone(cache.problem(p, ("field",)))

    def test_truncated_archive(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.npz"
            np.savez(p, field=np.zeros(4))
            p.write_bytes(p.read_bytes()[:-30])
            self.assertIsNotNone(cache.problem(str(p), ("field",)))

    def test_depth_required_only_for_depth_traces(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            image = "chart.png"
            (p / image).write_bytes(b"image fixture")
            key = hashlib.md5(image.encode()).hexdigest()[:16]
            for directory in ("v80_dino_field", "v95_global_gist"):
                (p / directory).mkdir()
            np.savez(p / "v80_dino_field" / (key + ".npz"), field=np.zeros(1), grid=np.ones(2))
            np.savez(p / "v95_global_gist" / (key + ".npz"), gdino=np.zeros(1), gdepth_map=np.zeros(1))
            row = {"image": [image], "conversations": [{"value": "<|gdino_start|> chart"}]}
            data = p / "comt_v95_depthall.json"
            data.write_text(json.dumps([row]))
            command = [sys.executable, str(ROOT / "scripts/check_sft_caches.py"), td]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            row["conversations"][0]["value"] += "<|gdepth_start|>"
            data.write_text(json.dumps([row]))
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("v95_depth_field", result.stdout)

    def test_v2_membership_and_duplicate_counts(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "original.jsonl"
            p.write_text('\n'.join(json.dumps({"id": i}) for i in ["a", "a", "b"]))
            verify([{"id": i} for i in ["b", "a", "a"]], p)
            with self.assertRaisesRegex(ValueError, "1 missing"):
                verify([{"id": "a"}, {"id": "b"}], p)
            with self.assertRaisesRegex(ValueError, "extra"):
                verify([{"id": i} for i in ["a", "a", "c"]], p)


if __name__ == "__main__":
    unittest.main()
