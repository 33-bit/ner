import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.llm_ner_inference import (
    NerExample,
    bio_to_entities,
    build_messages,
    entities_to_bio,
    load_env,
    load_ontonotes_examples,
    load_wnut_examples,
    predict_labels,
    run_inference,
)


class FakeCompletions:
    def __init__(self, fail_after=None):
        self.last_kwargs = None
        self.call_count = 0
        self.fail_after = fail_after

    def create(self, **kwargs):
        if self.fail_after is not None and self.call_count >= self.fail_after:
            raise RuntimeError("simulated API failure")
        self.call_count += 1
        self.last_kwargs = kwargs
        message = SimpleNamespace(content=json.dumps({
            "entities": [{"start": 0, "end": 1, "type": "ORG"}],
        }))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, fail_after=None):
        self.completions = FakeCompletions(fail_after=fail_after)
        self.chat = SimpleNamespace(completions=self.completions)


class LlmNerInferenceTest(unittest.TestCase):
    def test_prompt_explains_labels_without_dataset_specific_information(self):
        example = NerExample(0, ["iPhone"], ["B-MISC"])

        messages = build_messages(example, [])
        prompt = messages[1]["content"]

        self.assertIn("PER:", prompt)
        self.assertIn("LOC:", prompt)
        self.assertIn("ORG:", prompt)
        self.assertIn("MISC:", prompt)
        self.assertIn("product, creative work", prompt)
        self.assertIn("smallest complete span", prompt)
        self.assertNotIn("CoNLL", prompt)
        self.assertNotIn("WNUT", prompt)
        self.assertNotIn("OntoNotes", prompt)

    def test_accepts_top_level_entity_array_from_llm(self):
        client = FakeClient()
        client.completions.create = lambda **kwargs: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps([
                {"start": 0, "end": 1, "type": "ORG"},
            ])))],
        )

        labels = predict_labels(
            client,
            "gpt-test",
            0.0,
            NerExample(0, ["OpenAI", "research"], ["B-ORG", "O"]),
            [],
        )

        self.assertEqual(labels, ["B-ORG", "O"])

    def test_accepts_compact_entity_arrays(self):
        self.assertEqual(
            entities_to_bio(
                [[0, 1, "ORG"], {"start": 1, "end": 2, "type": "LOC"}],
                2,
            ),
            ["B-ORG", "B-LOC"],
        )

    def test_loads_ontonotes_from_official_parquet_conversion(self):
        dataset = [{
            "tokens": ["Dow", "Jones", "reported"],
            "tags": [11, 12, 0],
        }]
        dataset = type("FakeDataset", (list,), {})(dataset)
        dataset.features = {"tags": SimpleNamespace()}

        with patch(
            "scripts.llm_ner_inference.load_dataset",
            return_value=dataset,
        ) as load_dataset:
            examples = list(load_ontonotes_examples("test"))

        args, kwargs = load_dataset.call_args
        self.assertEqual(args, ("parquet",))
        self.assertEqual(kwargs["split"], "test")
        self.assertIn("tner/ontonotes5@refs%2Fconvert%2Fparquet", kwargs["data_files"]["test"])
        self.assertEqual(
            examples,
            [NerExample(0, ["Dow", "Jones", "reported"], ["B-ORG", "I-ORG", "O"])],
        )

    def test_loads_wnut_from_parquet_mirror(self):
        feature = SimpleNamespace(feature=SimpleNamespace(names=[
            "O",
            "B-corporation",
            "I-corporation",
        ]))
        dataset = [{
            "tokens": ["OpenAI", "research"],
            "ner_tags": [1, 0],
        }]
        dataset = type("FakeDataset", (list,), {})(
            dataset
        )
        dataset.features = {"ner_tags": feature}

        with patch(
            "scripts.llm_ner_inference.load_dataset",
            return_value=dataset,
        ) as load_dataset:
            examples = list(load_wnut_examples("test"))

        load_dataset.assert_called_once_with("manu/wnut_17", split="test")
        self.assertEqual(
            examples,
            [NerExample(0, ["OpenAI", "research"], ["B-ORG", "O"])],
        )

    def test_converts_bio_labels_to_entity_spans(self):
        labels = ["B-ORG", "I-ORG", "O", "B-LOC", "O"]

        self.assertEqual(
            bio_to_entities(labels),
            [
                {"start": 0, "end": 2, "type": "ORG"},
                {"start": 3, "end": 4, "type": "LOC"},
            ],
        )

    def test_converts_valid_non_overlapping_entities_to_bio(self):
        entities = [
            {"start": 0, "end": 2, "type": "ORG"},
            {"start": 1, "end": 3, "type": "PER"},
            {"start": 3, "end": 4, "type": "LOC"},
            {"start": -1, "end": 1, "type": "MISC"},
        ]

        self.assertEqual(
            entities_to_bio(entities, 4),
            ["B-ORG", "I-ORG", "O", "B-LOC"],
        )

    def test_loads_env_without_overriding_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "API_KEY=from_file\n"
                "MODEL='gpt-test'\n"
                "BASE_URL=\"https://example.test/v1\"\n"
            )

            old_values = {key: os.environ.get(key) for key in ["API_KEY", "MODEL", "BASE_URL"]}
            try:
                os.environ["API_KEY"] = "from_shell"
                os.environ.pop("MODEL", None)
                os.environ.pop("BASE_URL", None)

                load_env(env_path)

                self.assertEqual(os.environ["API_KEY"], "from_shell")
                self.assertEqual(os.environ["MODEL"], "gpt-test")
                self.assertEqual(os.environ["BASE_URL"], "https://example.test/v1")
            finally:
                for key, value in old_values.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def test_runs_inference_with_fake_openai_client(self):
        client = FakeClient()
        examples = [NerExample(0, ["EU", "rejects"], ["B-ORG", "O"])]

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(llm_model="gpt-test", temperature=0.0, output_dir=tmp, start_id=0)
            prediction_path = run_inference(
                client=client,
                args=args,
                dataset_name="conll2003",
                method="zero_shot",
                examples=examples,
                few_shot_examples=[],
            )

            with prediction_path.open() as f:
                payload = json.load(f)

        self.assertAlmostEqual(payload["metrics"]["f1"], 1.0)
        self.assertEqual(payload["prompt_version"], "universal_v1")
        self.assertEqual(payload["predictions"][0]["pred_labels"], ["B-ORG", "O"])
        self.assertEqual(client.completions.last_kwargs["response_format"]["type"], "json_schema")

    def test_writes_each_prediction_before_next_api_call(self):
        client = FakeClient(fail_after=1)
        examples = [
            NerExample(0, ["EU"], ["B-ORG"]),
            NerExample(1, ["London"], ["B-LOC"]),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(llm_model="gpt-test", temperature=0.0, output_dir=tmp, start_id=0)
            with self.assertRaisesRegex(RuntimeError, "simulated API failure"):
                run_inference(client, args, "conll2003", "zero_shot", examples, [])

            jsonl_path = Path(tmp) / "predictions_conll2003_zero_shot_gpt_test_universal_v1.jsonl"
            saved = [json.loads(line) for line in jsonl_path.read_text().splitlines()]

        self.assertEqual([entry["sentence_id"] for entry in saved], [0])

    def test_resumes_from_start_id_without_repeating_saved_predictions(self):
        client = FakeClient()
        examples = [
            NerExample(0, ["EU"], ["B-ORG"]),
            NerExample(1, ["London"], ["B-LOC"]),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "predictions_conll2003_zero_shot_gpt_test_universal_v1.jsonl"
            jsonl_path.write_text(json.dumps({
                "sentence_id": 0,
                "tokens": ["EU"],
                "gold_labels": ["B-ORG"],
                "pred_labels": ["B-ORG"],
            }) + "\n")
            args = SimpleNamespace(llm_model="gpt-test", temperature=0.0, output_dir=tmp, start_id=1)

            prediction_path = run_inference(
                client, args, "conll2003", "zero_shot", examples, [],
            )

            with prediction_path.open() as f:
                payload = json.load(f)

        self.assertEqual(client.completions.call_count, 1)
        self.assertEqual(
            [entry["sentence_id"] for entry in payload["predictions"]],
            [0, 1],
        )


if __name__ == "__main__":
    unittest.main()
