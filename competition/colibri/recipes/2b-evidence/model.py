"""Decision adapters for the frozen text backbone, including the option-marker residual."""
import string

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class ChoiceResidual(torch.nn.Linear):
    def forward(self, hidden):
        return super().forward(hidden.to(dtype=self.weight.dtype))


def load_decider(residual=False, adapter=None):
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    )
    base.config.use_cache = False
    codes = [tok.encode(" " + letter, add_special_tokens=False) for letter in string.ascii_uppercase]
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 26:
        raise ValueError("The frozen choice tokens differ")
    ids = torch.tensor([c[0] for c in codes], device=base.device)
    if residual:
        native = base.get_output_embeddings()
        # Preserve the random stream for identical LoRA initialization in both arms.
        with torch.random.fork_rng(devices=[base.device]):
            head = ChoiceResidual(native.weight.shape[1], len(ids), bias=False, device=base.device, dtype=torch.float32)
        torch.nn.init.zeros_(head.weight)
        base.add_module("colibri_head", head)

        def add_residual(module, args, output):
            delta = base.colibri_head(args[0])
            return output.index_add(-1, ids, delta.to(output.dtype))

        with torch.no_grad():
            hidden = torch.ones((1, 1, native.weight.shape[1]), device=base.device, dtype=native.weight.dtype)
            prior = native(hidden)
            native.register_forward_hook(add_residual)
            if not torch.equal(native(hidden), prior):
                raise ValueError("Zero residual must reproduce all native logits exactly")
    if adapter is not None:
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    else:
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0, bias="none", target_modules=TARGETS,
                            modules_to_save=["colibri_head"] if residual else None)
        model = get_peft_model(base, config)
    return tok, model
