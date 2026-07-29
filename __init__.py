from .nodes import LoRATriggerWordLoader, TriggerWordReplacer


NODE_CLASS_MAPPINGS = {
    "TriggerWordReplacer": TriggerWordReplacer,
    "LoRATriggerWordLoader": LoRATriggerWordLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TriggerWordReplacer": "Trigger Word Replacer",
    "LoRATriggerWordLoader": "Load LoRA + Inject Trigger Words",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
