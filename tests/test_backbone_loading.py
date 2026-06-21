import sys
import tempfile
import unittest
from pathlib import Path

from transformers import BertConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.token_classifier import TokenClassifier


class BackboneLoadingTest(unittest.TestCase):
    def test_token_classifier_round_trips_from_local_config_directory(self):
        with tempfile.TemporaryDirectory() as backbone_dir, tempfile.TemporaryDirectory() as save_dir:
            BertConfig(
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                vocab_size=100,
            ).save_pretrained(backbone_dir)

            model = TokenClassifier(backbone=backbone_dir, num_labels=3)
            model.save_pretrained(save_dir)

            loaded = TokenClassifier.from_pretrained(save_dir)

            self.assertEqual(loaded.num_labels, 3)
            self.assertEqual(loaded.backbone_name, backbone_dir)
            self.assertEqual(loaded.encoder.config.hidden_size, 16)


if __name__ == "__main__":
    unittest.main()
