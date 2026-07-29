# ComfyUI Trigger Word Injector

A dependency-free ComfyUI custom-node pack for reusable prompt placeholders
and LoRA trigger words.

It provides two nodes:

- **Trigger Word Replacer** replaces a marker such as `(Trigger word)` with
  text supplied to the node.
- **Load LoRA + Inject Trigger Words** loads a LoRA, resolves its trigger
  phrase, and injects that phrase into a reusable prompt.

The extension runs locally. It does not send model names, prompts, metadata, or
other information over the network.

## Installation

### Download

1. Download the repository ZIP from GitHub.
2. Extract the repository folder into `ComfyUI/custom_nodes/`.
3. Restart ComfyUI.

### Git

From the `ComfyUI/custom_nodes` directory:

```text
git clone https://github.com/Danny-Comfy-tech/comfyui-trigger-word-injector.git
```

No package-installation step is required.

## Basic usage

Add **Load LoRA + Inject Trigger Words** from
`loaders > trigger words`.

Connect it as follows:

```text
Checkpoint MODEL -> Load LoRA + Inject Trigger Words -> sampler path
Checkpoint CLIP  -> Load LoRA + Inject Trigger Words -> CLIP Text Encode
Reusable prompt -> Load LoRA + Inject Trigger Words -> CLIP Text Encode text
```

Example reusable prompt:

```text
portrait of (Trigger word) standing in a rainy neon street
```

The populated prompt is what reaches **CLIP Text Encode**.

## Multiple LoRAs

Multiple combined loaders can be chained. Connect `MODEL`, `CLIP`, and
`prompt` from one loader to the next.

For the second and later loaders, set `missing_placeholder` to
**append trigger words** if you want additional triggers appended after the
first loader replaces the marker.

## Independent controls

Each combined loader includes:

- `enabled`: Loads or bypasses the LoRA.
- `inject_trigger_words`: Controls prompt injection without unloading the
  LoRA.
- `use_manual_trigger_words`: Uses `trigger_words_override` instead of
  automatic trigger lookup.
- `use_custom_placeholder`: Replaces `custom_placeholder` instead of the
  default marker.

Example:

```text
prompt: portrait of SUBJECT wearing a red coat
trigger_words_override: examplePerson
use_manual_trigger_words: on
use_custom_placeholder: on
custom_placeholder: SUBJECT
```

Result:

```text
portrait of examplePerson wearing a red coat
```

## Automatic trigger lookup

When manual trigger mode is off, the combined loader checks:

1. `trigger_words.json`
2. A matching metadata sidecar beside the LoRA
3. Explicit trigger fields in embedded SafeTensors metadata
4. `ss_tag_frequency`, only when `guess_from_training_tags` is enabled

Supported sidecars include:

- `Example.metadata.json`
- `Example.safetensors.metadata.json`
- `Example.civitai.info`
- `Example.json`
- `Example.info`
- `Example.trigger.txt`
- `Example.txt`

Common nested fields such as `trainedWords`, `trigger_words`, and
`activation text` are recognized.

## Trigger mapping

Edit `trigger_words.json`:

```json
{
  "character.safetensors": "examplePerson",
  "styles/example.safetensors": [
    "exampleStyle",
    "high contrast"
  ]
}
```

Mapping keys can be:

- A full path relative to the ComfyUI LoRA directory
- A filename
- A filename without its extension, when the stem is unique

The mapping is read again when the workflow is queued. A ComfyUI restart is
not required after editing it.

## Optional mapping tools

The `tools` directory contains standalone Node.js utilities:

- `build_trigger_map.js` creates a blank mapping from a text file containing
  model filenames.
- `scan_lora_triggers.js` scans SafeTensors headers and matching sidecars,
  producing an auto-filled mapping and a source report.

The scanner reads metadata headers rather than loading model tensors.

## License

MIT
