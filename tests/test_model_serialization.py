import tempfile
import unittest
import sys
from pathlib import Path

import safetensors.torch
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.serialization import SafeStateDictMixin, make_state_dict_contiguous


class ToyModel(SafeStateDictMixin, nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4).t())


class ModelSerializationTest(unittest.TestCase):
    def test_makes_non_contiguous_state_dict_tensors_safetensors_compatible(self):
        state = {"weight": torch.arange(12, dtype=torch.float32).reshape(3, 4).t()}
        self.assertFalse(state["weight"].is_contiguous())

        fixed = make_state_dict_contiguous(state)

        self.assertTrue(fixed["weight"].is_contiguous())
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
            safetensors.torch.save_file(fixed, f.name)

    def test_mixin_returns_contiguous_state_dict(self):
        state = ToyModel().state_dict()

        self.assertTrue(state["weight"].is_contiguous())


if __name__ == "__main__":
    unittest.main()
