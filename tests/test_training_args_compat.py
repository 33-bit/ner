import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.training_args_compat import (
    build_trainer,
    build_training_arguments,
    normalize_trainer_kwargs,
    normalize_training_arguments,
)


class CurrentTrainingArguments:
    def __init__(self, output_dir, eval_strategy="no", save_strategy="steps"):
        self.output_dir = output_dir
        self.eval_strategy = eval_strategy
        self.save_strategy = save_strategy


class LegacyTrainingArguments:
    def __init__(
        self,
        output_dir,
        evaluation_strategy="no",
        save_strategy="steps",
        save_safetensors=True,
    ):
        self.output_dir = output_dir
        self.evaluation_strategy = evaluation_strategy
        self.save_strategy = save_strategy
        self.save_safetensors = save_safetensors


class CurrentTrainer:
    def __init__(self, model, args, processing_class=None, compute_metrics=None):
        self.model = model
        self.args = args
        self.processing_class = processing_class
        self.compute_metrics = compute_metrics


class LegacyTrainer:
    def __init__(self, model, args, tokenizer=None, compute_metrics=None):
        self.model = model
        self.args = args
        self.tokenizer = tokenizer
        self.compute_metrics = compute_metrics


class TrainingArgumentsCompatTest(unittest.TestCase):
    def test_drops_removed_save_safetensors_when_signature_does_not_accept_it(self):
        kwargs = normalize_training_arguments(
            CurrentTrainingArguments,
            {
                "output_dir": "out",
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
                "save_safetensors": False,
            },
        )

        self.assertEqual(
            kwargs,
            {
                "output_dir": "out",
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
            },
        )

    def test_keeps_save_safetensors_when_signature_accepts_it(self):
        args = build_training_arguments(
            LegacyTrainingArguments,
            output_dir="out",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_safetensors=False,
        )

        self.assertEqual(args.evaluation_strategy, "epoch")
        self.assertFalse(args.save_safetensors)

    def test_rejects_unrecognized_training_argument(self):
        with self.assertRaisesRegex(TypeError, "Unsupported TrainingArguments"):
            normalize_training_arguments(
                CurrentTrainingArguments,
                {"output_dir": "out", "typo_strategy": "epoch"},
            )

    def test_maps_tokenizer_to_processing_class_when_trainer_requires_it(self):
        kwargs = normalize_trainer_kwargs(
            CurrentTrainer,
            {
                "model": "model",
                "args": "args",
                "tokenizer": "tokenizer",
                "compute_metrics": "metrics",
            },
        )

        self.assertEqual(
            kwargs,
            {
                "model": "model",
                "args": "args",
                "processing_class": "tokenizer",
                "compute_metrics": "metrics",
            },
        )

    def test_keeps_tokenizer_when_trainer_accepts_it(self):
        trainer = build_trainer(
            LegacyTrainer,
            model="model",
            args="args",
            tokenizer="tokenizer",
            compute_metrics="metrics",
        )

        self.assertEqual(trainer.tokenizer, "tokenizer")
        self.assertEqual(trainer.compute_metrics, "metrics")


if __name__ == "__main__":
    unittest.main()
