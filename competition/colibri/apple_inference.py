"""Score Qwen choice markers with native BF16 text weights on Apple silicon."""
import json
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm.models.qwen3_5 import Model, ModelArgs
from mlx_lm.tuner.lora import LoRALinear
from transformers import AutoTokenizer

from checkpoint_receipt import checkpoint_receipt
from model import BASE, REVISION


class AppleScorer:
    def __init__(self, checkpoint, seed):
        mx.set_cache_limit(64 * 1024**2)
        mx.set_wired_limit(1024**3)
        mx.random.seed(seed)
        folder = Path(snapshot_download(BASE, revision=REVISION, allow_patterns=["*.safetensors", "*.json"]))
        cfg = json.loads((folder / "config.json").read_bytes())
        self.net = Model(ModelArgs.from_dict(cfg))
        shards = sorted(folder.glob("*.safetensors"))
        arrays = {k: v for shard in shards for k, v in mx.load(str(shard)).items()}
        self.net.load_weights(list(self.net.sanitize(arrays).items()), strict=True)
        del arrays
        if checkpoint:
            if checkpoint_receipt(checkpoint)[1] == "residual":
                raise ValueError("The historical residual head requires the CUDA evaluator")
            self.attach_lora(checkpoint)
        if not self.net.language_model.args.tie_word_embeddings:
            raise ValueError("Expected the tied Qwen output projection")
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.net.eval()
        mx.eval(self.net.parameters())

    def attach_lora(self, folder):
        cfg = json.loads((folder / "adapter_config.json").read_bytes())
        if cfg["peft_type"] != "LORA" or any(cfg.get(k) for k in ("rank_pattern", "alpha_pattern", "use_dora", "use_rslora", "modules_to_save")):
            raise ValueError("Unsupported Apple adapter configuration")
        weights = mx.load(str(folder / "adapter_model.safetensors"))
        loaded = set()
        for key, a in weights.items():
            if not key.endswith(".lora_A.weight"):
                continue
            layers, index, group, target = key.removeprefix("base_model.model.model.").removesuffix(".lora_A.weight").split(".")
            if layers != "layers" or target not in cfg["target_modules"]:
                raise ValueError(f"Unexpected LoRA target {key}")
            parent = getattr(self.net.model.layers[int(index)], group)
            bkey = key.replace(".lora_A.weight", ".lora_B.weight")
            b = weights[bkey]
            layer = LoRALinear.from_base(getattr(parent, target), r=cfg["r"], scale=cfg["lora_alpha"]/cfg["r"], dropout=0.0)
            if a.T.shape != layer.lora_a.shape or b.T.shape != layer.lora_b.shape:
                raise ValueError(f"LoRA dimensions differ for {key}")
            layer.lora_a, layer.lora_b = a.T, b.T
            setattr(parent, target, layer)
            loaded.update((key, bkey))
        if not loaded or loaded != set(weights):
            raise ValueError("Incomplete LoRA load")

    def score(self, sequences, codes):
        import numpy as np
        lengths = [len(sequence) for sequence in sequences]
        width = max(lengths)
        tokens = mx.array([s + [self.tokenizer.pad_token_id] * (width - len(s)) for s in sequences])
        hidden = self.net.model(tokens)
        last = hidden[mx.arange(len(lengths)), mx.array(lengths) - 1]
        rows = self.net.model.embed_tokens.weight[mx.array(codes)]
        logits = (last @ rows.T).astype(mx.float32)
        return np.asarray(logits)
