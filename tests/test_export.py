"""CPU checks of comt_rl.export_checkpoint: python -m unittest discover -s tests -p test_export.py (needs torch).

Exporting an SFT checkpoint twice leaves the source byte-identical and never ships anchor_supervisor.* tensors, also when
the source index was rewritten earlier; RL checkpoints saved as an index plus shards are accepted.
"""
import hashlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/train/rl"))
sys.path.insert(0, str(ROOT / "src"))
if "comt_model" not in sys.modules:   # the package is src/model, installed as comt_model
    try:
        importlib.import_module("comt_model.heads.heads_dir")
    except ImportError:
        sys.modules["comt_model"] = importlib.import_module("model")
        sys.modules["comt_model.heads"] = importlib.import_module("model.heads")
        sys.modules["comt_model.heads.heads_dir"] = importlib.import_module("model.heads.heads_dir")
from comt_rl import export_checkpoint as ec  # noqa: E402

SHARD1, SHARD2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"


def make_checkpoint(root, sharded):
    os.makedirs(root)
    t = lambda: torch.zeros(2)
    if sharded:
        save_file({"model.a": t(), "anchor_supervisor.x": t()}, f"{root}/{SHARD1}")
        save_file({"model.b": t()}, f"{root}/{SHARD2}")
        wm = {"model.a": SHARD1, "anchor_supervisor.x": SHARD1, "model.b": SHARD2}
        with open(f"{root}/model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)
    else:
        save_file({"model.a": t(), "anchor_supervisor.x": t()}, f"{root}/model.safetensors")
    with open(f"{root}/config.json", "w") as f:
        json.dump({"hidden_size": 2}, f)


def tensor_names(d):
    out = set()
    for f in os.listdir(d):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), "pt") as g:
                out |= set(g.keys())
    return out


def digests(d):
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest() for f in os.listdir(d)}


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_sft_export_twice(self):
        for sharded in (True, False):
            src, out = f"{self.tmp}/src{int(sharded)}", f"{self.tmp}/out{int(sharded)}"
            make_checkpoint(src, sharded)
            before = digests(src)
            for _ in range(2):
                ec.strip_anchor_tensors(src, out)
                self.assertFalse([k for k in tensor_names(out) if k.startswith("anchor_supervisor.")])
                if sharded:
                    with open(f"{out}/model.safetensors.index.json") as f:
                        self.assertEqual(set(json.load(f)["weight_map"]), {"model.a", "model.b"})
            self.assertEqual(before, digests(src))

    def test_rewritten_source_index(self):
        src = f"{self.tmp}/src"
        make_checkpoint(src, True)
        with open(f"{src}/model.safetensors.index.json") as f:
            idx = json.load(f)
        idx["weight_map"].pop("anchor_supervisor.x")
        with open(f"{src}/model.safetensors.index.json", "w") as f:
            json.dump(idx, f)
        ec.strip_anchor_tensors(src, f"{self.tmp}/out")
        self.assertFalse([k for k in tensor_names(f"{self.tmp}/out") if k.startswith("anchor_supervisor.")])

    def test_sharded_rl_weights(self):
        hf = f"{self.tmp}/hf"
        make_checkpoint(hf, True)
        self.assertEqual(ec.weight_shards(hf), [SHARD1, SHARD2])
        os.remove(f"{hf}/{SHARD2}")
        with self.assertRaises(FileNotFoundError):
            ec.weight_shards(hf)


if __name__ == "__main__":
    unittest.main()
