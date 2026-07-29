from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import comfy.sd
import comfy.utils
import folder_paths


PACKAGE_DIR = Path(__file__).resolve().parent
MAPPING_PATH = PACKAGE_DIR / "trigger_words.json"

TRIGGER_KEYS = (
    "triggerwords",
    "triggerword",
    "trainedwords",
    "trainedword",
    "activationtext",
    "activationtag",
    "triggerphrase",
)


def _normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _normalized_lora_name(value: str) -> str:
    return value.replace("\\", "/").strip().lower()


def _without_extension(value: str) -> str:
    normalized = _normalized_lora_name(value)
    return normalized.rsplit(".", 1)[0] if "." in normalized else normalized


def _as_trigger_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("[", "{"):
            try:
                return _as_trigger_text(json.loads(text))
            except (json.JSONDecodeError, TypeError):
                pass
        return text
    if isinstance(value, (list, tuple, set)):
        words = [_as_trigger_text(item) for item in value]
        return ", ".join(word for word in words if word)
    if isinstance(value, dict):
        found = _find_trigger_value(value)
        return _as_trigger_text(found) if found is not None else ""
    return str(value).strip()


def _find_trigger_value(data: Any) -> Any:
    if not isinstance(data, dict):
        return None

    normalized_items = [(_normalized_key(str(key)), value) for key, value in data.items()]
    for wanted in TRIGGER_KEYS:
        for key, value in normalized_items:
            if key == wanted and _as_trigger_text(value):
                return value

    for value in data.values():
        if isinstance(value, dict):
            found = _find_trigger_value(value)
            if found is not None:
                return found
        elif isinstance(value, list):
            for item in value:
                found = _find_trigger_value(item)
                if found is not None:
                    return found
    return None


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _mapping_trigger(lora_name: str) -> str:
    data = _read_json(MAPPING_PATH)
    if not isinstance(data, dict):
        return ""
    if isinstance(data.get("loras"), dict):
        data = data["loras"]

    selected = _normalized_lora_name(lora_name)
    basename = selected.rsplit("/", 1)[-1]
    candidates = (
        selected,
        basename,
        _without_extension(selected),
        _without_extension(basename),
    )

    normalized_mapping = {
        _normalized_lora_name(str(key)): value
        for key, value in data.items()
        if not str(key).startswith("_")
    }
    for candidate in candidates:
        if candidate in normalized_mapping:
            return _as_trigger_text(normalized_mapping[candidate])
    return ""


def _sidecar_paths(lora_path: Path) -> tuple[Path, ...]:
    base = lora_path.with_suffix("")
    return (
        base.with_suffix(".metadata.json"),
        Path(f"{lora_path}.metadata.json"),
        base.with_suffix(".civitai.info"),
        base.with_suffix(".json"),
        base.with_suffix(".info"),
        base.with_suffix(".trigger.txt"),
        base.with_suffix(".txt"),
    )


def _sidecar_trigger(lora_path: Path) -> tuple[str, str]:
    for path in _sidecar_paths(lora_path):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".txt":
            try:
                text = path.read_text(encoding="utf-8-sig").strip()
            except (OSError, UnicodeDecodeError):
                continue
            if text:
                return text, f"sidecar: {path.name}"
            continue

        data = _read_json(path)
        trigger = _as_trigger_text(_find_trigger_value(data))
        if trigger:
            return trigger, f"sidecar: {path.name}"
    return "", ""


def _metadata_trigger(metadata: Any) -> tuple[str, str]:
    if not isinstance(metadata, dict):
        return "", ""
    value = _find_trigger_value(metadata)
    trigger = _as_trigger_text(value)
    if trigger:
        return trigger, "embedded LoRA metadata"
    return "", ""


def _guess_training_tags(metadata: Any, count: int) -> tuple[str, str]:
    if not isinstance(metadata, dict) or count <= 0:
        return "", ""

    raw = metadata.get("ss_tag_frequency")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return "", ""

    totals: Counter[str] = Counter()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, (int, float)):
                    tag = str(key).strip()
                    if tag:
                        totals[tag] += item
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(raw)
    if not totals:
        return "", ""
    words = [word for word, _frequency in totals.most_common(count)]
    return ", ".join(words), "guessed from ss_tag_frequency"


def _replace_placeholder(
    prompt: str,
    trigger_words: str,
    placeholder: str,
    match_mode: str,
    missing_placeholder: str,
) -> tuple[str, int]:
    if not placeholder:
        raise ValueError("placeholder cannot be empty")

    if match_mode == "case-insensitive":
        output, replacements = re.subn(
            re.escape(placeholder),
            lambda _match: trigger_words,
            prompt,
            flags=re.IGNORECASE,
        )
    else:
        replacements = prompt.count(placeholder)
        output = prompt.replace(placeholder, trigger_words)

    if replacements:
        return output, replacements
    if missing_placeholder == "error":
        raise ValueError(f'Placeholder "{placeholder}" was not found in the prompt.')
    if missing_placeholder == "prepend trigger words":
        separator = ", " if prompt.strip() else ""
        return f"{trigger_words}{separator}{prompt}", 0
    if missing_placeholder == "append trigger words":
        separator = ", " if prompt.strip() else ""
        return f"{prompt}{separator}{trigger_words}", 0
    return prompt, 0


class TriggerWordReplacer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": 'Reusable prompt containing "(Trigger word)".',
                    },
                ),
                "trigger_words": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "One trigger phrase or a comma-separated list.",
                    },
                ),
                "placeholder": (
                    "STRING",
                    {
                        "default": "(Trigger word)",
                        "tooltip": "Every occurrence of this text is replaced.",
                    },
                ),
                "match_mode": (["exact", "case-insensitive"],),
                "missing_placeholder": (
                    [
                        "error",
                        "leave prompt unchanged",
                        "prepend trigger words",
                        "append trigger words",
                    ],
                ),
            }
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("prompt", "replacement_count")
    OUTPUT_TOOLTIPS = (
        "Prompt after trigger-word replacement. Connect this to CLIP Text Encode.",
        "Number of placeholders replaced.",
    )
    FUNCTION = "replace"
    CATEGORY = "text/trigger words"
    DESCRIPTION = (
        'Replaces a reusable marker such as "(Trigger word)" with the supplied '
        "LoRA trigger phrase."
    )
    SEARCH_ALIASES = ["trigger word", "prompt replace", "lora trigger"]

    def replace(
        self,
        prompt: str,
        trigger_words: str,
        placeholder: str,
        match_mode: str,
        missing_placeholder: str,
    ):
        output, replacements = _replace_placeholder(
            prompt,
            trigger_words.strip(),
            placeholder,
            match_mode,
            missing_placeholder,
        )
        return output, replacements


class LoRATriggerWordLoader:
    def __init__(self):
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {"tooltip": "Base diffusion model to which the LoRA is applied."},
                ),
                "clip": (
                    "CLIP",
                    {"tooltip": "Base text encoder to which the LoRA is applied."},
                ),
                "lora_name": (
                    folder_paths.get_filename_list("loras"),
                    {"tooltip": "Choose the LoRA once for loading and trigger lookup."},
                ),
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "enabled",
                        "label_off": "disabled",
                        "tooltip": (
                            "When disabled, the model, CLIP, and prompt pass through "
                            "unchanged."
                        ),
                    },
                ),
                "strength_model": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                    },
                ),
                "strength_clip": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": 'Reusable prompt containing "(Trigger word)".',
                    },
                ),
                "placeholder": (
                    "STRING",
                    {"default": "(Trigger word)"},
                ),
                "trigger_words_override": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional. Takes priority over mapping and metadata.",
                    },
                ),
                "match_mode": (["exact", "case-insensitive"],),
                "missing_placeholder": (
                    [
                        "error",
                        "leave prompt unchanged",
                        "prepend trigger words",
                        "append trigger words",
                    ],
                ),
                "missing_trigger_words": (
                    ["error", "leave placeholder", "remove placeholder"],
                ),
                "guess_from_training_tags": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Last-resort guess from training tag frequency. Leave off "
                            "unless the LoRA has no explicit trigger metadata."
                        ),
                    },
                ),
                "max_guessed_tags": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 20,
                        "step": 1,
                    },
                ),
                "inject_trigger_words": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "inject trigger",
                        "label_off": "do not inject",
                        "tooltip": (
                            "Controls prompt injection independently. The LoRA "
                            "remains loaded when this is off."
                        ),
                    },
                ),
                "use_manual_trigger_words": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "use manual trigger",
                        "label_off": "use automatic trigger",
                        "tooltip": (
                            "When on, trigger_words_override is used instead of "
                            "trigger_words.json or metadata."
                        ),
                    },
                ),
                "use_custom_placeholder": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "use custom phrase",
                        "label_off": "use default placeholder",
                        "tooltip": (
                            "When on, custom_placeholder is replaced instead of "
                            'the default "(Trigger word)" marker.'
                        ),
                    },
                ),
                "custom_placeholder": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "A word or phrase in the prompt to replace when "
                            "use_custom_placeholder is on."
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "model",
        "clip",
        "prompt",
        "trigger_words",
        "trigger_source",
    )
    OUTPUT_TOOLTIPS = (
        "Model with the selected LoRA applied.",
        "Text encoder with the selected LoRA applied.",
        "Prompt after trigger replacement. Connect to CLIP Text Encode.",
        "Resolved trigger words.",
        "Where the trigger words came from.",
    )
    FUNCTION = "load_and_inject"
    CATEGORY = "loaders/trigger words"
    DESCRIPTION = (
        "Loads a LoRA and replaces a prompt placeholder with trigger words from "
        "an override, trigger_words.json, a sidecar file, or embedded metadata."
    )
    SEARCH_ALIASES = [
        "lora trigger",
        "load lora with trigger",
        "inject trigger words",
    ]

    def _load_lora_file(self, lora_path: str):
        if self.loaded_lora is not None and self.loaded_lora[0] == lora_path:
            return self.loaded_lora[1], self.loaded_lora[2]
        lora, metadata = comfy.utils.load_torch_file(
            lora_path,
            safe_load=True,
            return_metadata=True,
        )
        self.loaded_lora = (lora_path, lora, metadata)
        return lora, metadata

    def load_and_inject(
        self,
        model,
        clip,
        lora_name: str,
        enabled: bool,
        strength_model: float,
        strength_clip: float,
        prompt: str,
        placeholder: str,
        trigger_words_override: str,
        match_mode: str,
        missing_placeholder: str,
        missing_trigger_words: str,
        guess_from_training_tags: bool,
        max_guessed_tags: int,
        inject_trigger_words: bool = True,
        use_manual_trigger_words: bool = False,
        use_custom_placeholder: bool = False,
        custom_placeholder: str = "",
    ):
        if not enabled:
            return model, clip, prompt, "", "disabled"

        lora_path_string = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_path = Path(lora_path_string)
        lora, metadata = self._load_lora_file(lora_path_string)

        if strength_model == 0 and strength_clip == 0:
            model_lora, clip_lora = model, clip
        else:
            model_lora, clip_lora = comfy.sd.load_lora_for_models(
                model,
                clip,
                lora,
                strength_model,
                strength_clip,
                lora_metadata=metadata,
            )

        if not inject_trigger_words:
            return model_lora, clip_lora, prompt, "", "injection disabled"

        active_placeholder = (
            custom_placeholder if use_custom_placeholder else placeholder
        )
        if not active_placeholder:
            placeholder_name = (
                "custom_placeholder"
                if use_custom_placeholder
                else "placeholder"
            )
            raise ValueError(f"{placeholder_name} cannot be empty")

        trigger_words = ""
        source = ""
        if use_manual_trigger_words:
            trigger_words = trigger_words_override.strip()
            source = "manual trigger words" if trigger_words else ""
        else:
            trigger_words = _mapping_trigger(lora_name)
            source = "trigger_words.json" if trigger_words else ""
            if not trigger_words:
                trigger_words, source = _sidecar_trigger(lora_path)
            if not trigger_words:
                trigger_words, source = _metadata_trigger(metadata)
            if not trigger_words and guess_from_training_tags:
                trigger_words, source = _guess_training_tags(
                    metadata,
                    max_guessed_tags,
                )

        if not trigger_words:
            if missing_trigger_words == "error":
                if use_manual_trigger_words:
                    raise ValueError(
                        "Use manual trigger words is on, but "
                        "trigger_words_override is empty."
                    )
                else:
                    raise ValueError(
                        f'No trigger words were found for "{lora_name}". Add them '
                        "to trigger_words.json or turn on use_manual_trigger_words."
                    )
            if missing_trigger_words == "remove placeholder":
                output = prompt.replace(active_placeholder, "")
            else:
                output = prompt
            return model_lora, clip_lora, output, "", "not found"

        output, _replacements = _replace_placeholder(
            prompt,
            trigger_words,
            active_placeholder,
            match_mode,
            missing_placeholder,
        )
        return model_lora, clip_lora, output, trigger_words, source

    @classmethod
    def IS_CHANGED(cls, lora_name: str, **_kwargs):
        try:
            lora_path = Path(
                folder_paths.get_full_path_or_raise("loras", lora_name)
            )
        except Exception:
            return float("NaN")

        paths = (MAPPING_PATH, lora_path, *_sidecar_paths(lora_path))
        fingerprints = []
        for path in paths:
            try:
                stat = path.stat()
                fingerprints.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                fingerprints.append((str(path), None, None))
        return repr(fingerprints)
