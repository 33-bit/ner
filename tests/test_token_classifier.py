import importlib
import sys
import unittest
from unittest.mock import patch

import torch


class TokenClassifierBackboneTest(unittest.TestCase):
    def test_load_backbone_requests_float32_weights(self):
        if not hasattr(sys.modules.get("transformers"), "AutoModel"):
            sys.modules.pop("transformers", None)
        sys.modules.pop("models.token_classifier", None)
        token_classifier = importlib.import_module("models.token_classifier")
        dtype_arg = "dtype" if int(token_classifier.transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
        encoder = object()

        with patch("models.token_classifier.AutoModel.from_pretrained", return_value=encoder) as from_pretrained:
            loaded = token_classifier._load_backbone("microsoft/deberta-v3-base")

        self.assertIs(loaded, encoder)
        self.assertEqual(from_pretrained.call_args.kwargs.get(dtype_arg), torch.float32)


if __name__ == "__main__":
    unittest.main()
