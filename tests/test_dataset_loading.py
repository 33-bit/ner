import unittest
import sys
import types
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")
    datasets_stub.load_dataset = lambda *args, **kwargs: None
    datasets_stub.DatasetDict = dict
    sys.modules["datasets"] = datasets_stub

if "transformers" not in sys.modules:
    transformers_stub = types.ModuleType("transformers")
    transformers_stub.AutoTokenizer = object
    sys.modules["transformers"] = transformers_stub

from data import dataset


class ConllDatasetLoadingTest(unittest.TestCase):
    def test_loads_parquet_conll_without_remote_code(self):
        sentinel = object()

        with patch.object(dataset, "load_dataset", return_value=sentinel) as load_dataset:
            raw = dataset.load_conll_raw()

        self.assertIs(raw, sentinel)
        load_dataset.assert_called_once_with("BramVanroy/conll2003")


if __name__ == "__main__":
    unittest.main()
