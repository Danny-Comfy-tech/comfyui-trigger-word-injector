import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


def load_nodes_module():
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_filename_list = lambda _kind: ["characters/test.safetensors"]
    folder_paths.get_full_path_or_raise = (
        lambda _kind, name: str(Path(tempfile.gettempdir()) / Path(name).name)
    )

    comfy = types.ModuleType("comfy")
    comfy_sd = types.ModuleType("comfy.sd")
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_sd.load_lora_for_models = (
        lambda model, clip, _lora, _strength_model, _strength_clip, **_kwargs:
        (f"{model}+lora", f"{clip}+lora")
    )
    comfy_utils.load_torch_file = lambda *_args, **_kwargs: ({}, {})
    comfy.sd = comfy_sd
    comfy.utils = comfy_utils

    sys.modules["folder_paths"] = folder_paths
    sys.modules["comfy"] = comfy
    sys.modules["comfy.sd"] = comfy_sd
    sys.modules["comfy.utils"] = comfy_utils

    module_path = Path(__file__).resolve().parents[1] / "nodes.py"
    spec = importlib.util.spec_from_file_location("trigger_word_nodes", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TriggerWordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = load_nodes_module()

    def test_replaces_all_exact_markers(self):
        output, count = self.nodes._replace_placeholder(
            "(Trigger word), portrait of (Trigger word)",
            "ohwxPerson",
            "(Trigger word)",
            "exact",
            "error",
        )
        self.assertEqual(output, "ohwxPerson, portrait of ohwxPerson")
        self.assertEqual(count, 2)

    def test_case_insensitive_mode(self):
        output, count = self.nodes._replace_placeholder(
            "portrait of (TRIGGER WORD)",
            "ohwxPerson",
            "(Trigger word)",
            "case-insensitive",
            "error",
        )
        self.assertEqual(output, "portrait of ohwxPerson")
        self.assertEqual(count, 1)

    def test_missing_marker_can_append(self):
        output, count = self.nodes._replace_placeholder(
            "portrait",
            "ohwxPerson",
            "(Trigger word)",
            "exact",
            "append trigger words",
        )
        self.assertEqual(output, "portrait, ohwxPerson")
        self.assertEqual(count, 0)

    def test_nested_civitai_trained_words(self):
        data = {"civitai": {"trainedWords": ["alpha", "beta phrase"]}}
        value = self.nodes._find_trigger_value(data)
        self.assertEqual(self.nodes._as_trigger_text(value), "alpha, beta phrase")

    def test_guesses_most_frequent_training_tag(self):
        metadata = {
            "ss_tag_frequency": json.dumps(
                {"dataset": {"rareToken": 40, "1girl": 20}}
            )
        }
        words, source = self.nodes._guess_training_tags(metadata, 1)
        self.assertEqual(words, "rareToken")
        self.assertIn("ss_tag_frequency", source)

    def test_disabled_loader_is_a_passthrough(self):
        loader = self.nodes.LoRATriggerWordLoader()
        result = loader.load_and_inject(
            model="model",
            clip="clip",
            lora_name="test.safetensors",
            enabled=False,
            strength_model=1.0,
            strength_clip=1.0,
            prompt="(Trigger word), portrait",
            placeholder="(Trigger word)",
            trigger_words_override="",
            match_mode="exact",
            missing_placeholder="error",
            missing_trigger_words="error",
            guess_from_training_tags=False,
            max_guessed_tags=1,
        )
        self.assertEqual(
            result,
            ("model", "clip", "(Trigger word), portrait", "", "disabled"),
        )

    def test_injection_can_be_disabled_without_disabling_lora(self):
        loader = self.nodes.LoRATriggerWordLoader()
        result = loader.load_and_inject(
            model="model",
            clip="clip",
            lora_name="test.safetensors",
            enabled=True,
            strength_model=1.0,
            strength_clip=1.0,
            prompt="(Trigger word), portrait",
            placeholder="(Trigger word)",
            trigger_words_override="manualPerson",
            match_mode="exact",
            missing_placeholder="error",
            missing_trigger_words="error",
            guess_from_training_tags=False,
            max_guessed_tags=1,
            inject_trigger_words=False,
            use_manual_trigger_words=True,
        )
        self.assertEqual(
            result,
            (
                "model+lora",
                "clip+lora",
                "(Trigger word), portrait",
                "",
                "injection disabled",
            ),
        )

    def test_manual_trigger_can_replace_custom_phrase(self):
        loader = self.nodes.LoRATriggerWordLoader()
        result = loader.load_and_inject(
            model="model",
            clip="clip",
            lora_name="test.safetensors",
            enabled=True,
            strength_model=1.0,
            strength_clip=1.0,
            prompt="portrait of SUBJECT wearing a red coat",
            placeholder="(Trigger word)",
            trigger_words_override="ohwxPerson",
            match_mode="exact",
            missing_placeholder="error",
            missing_trigger_words="error",
            guess_from_training_tags=False,
            max_guessed_tags=1,
            inject_trigger_words=True,
            use_manual_trigger_words=True,
            use_custom_placeholder=True,
            custom_placeholder="SUBJECT",
        )
        self.assertEqual(
            result[2],
            "portrait of ohwxPerson wearing a red coat",
        )
        self.assertEqual(result[3], "ohwxPerson")
        self.assertEqual(result[4], "manual trigger words")


if __name__ == "__main__":
    unittest.main()
