"""Answer a typed decision request with the frozen Colibri inference protocol."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from eval_prompt import canonical_question, decision, markers, state_prefix


def decide_request(request, codes, score, model_name):
    """Score only offered alternatives. Return the Decision Index choice/noul schema."""
    questions = request["questions"]
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Supply at least one named question")
    prefix = state_prefix(request["state"])
    state_id = sha256(prefix.encode()).hexdigest()
    answers = {}
    for name, item in questions.items():
        question = canonical_question(item)
        kind = question["type"]
        if kind not in {"choice", "noul"}:
            raise ValueError(f"Unsupported field type {kind!r}")
        tail, keys = decision(state_id, question, codes)
        logits = np.asarray(score(prefix + tail, len(keys)), dtype=np.float64)
        if logits.shape != (len(keys),) or not np.isfinite(logits).all():
            raise ValueError("Invalid choice logits")
        weights = np.exp(logits - logits.max())
        probabilities = dict(zip(keys, (weights / weights.sum()).tolist(), strict=True))
        if kind == "noul":
            answers[name] = {"type": kind, "noul": probabilities["true"]}
        else:
            best = keys[int(np.argmax(logits))]
            answers[name] = {"type": kind, "choice": best, "confidence": probabilities[best],
                             "probabilities": probabilities}
    return {"model": model_name, "answers": answers}


def decide_loaded(request, tokenizer, model, model_name):
    import torch

    codes = markers(lambda s: tokenizer.encode(s, add_special_tokens=False))
    token_ids = torch.tensor([token for _, token in codes], device=model.device)

    @torch.inference_mode()
    def score(prompt, width):
        batch = tokenizer(prompt, return_tensors="pt").to(model.device)
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
        return logits.index_select(0, token_ids[:width]).float().cpu().numpy()

    return decide_request(request, codes, score, model_name)


def main():
    import torch
    from evaluate import get_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("request", nargs="?", type=Path, help="JSON file; defaults to standard input")
    args = parser.parse_args()
    request = json.loads(args.request.read_text() if args.request else sys.stdin.read())
    torch.backends.cuda.enable_cudnn_sdp(False)
    tokenizer, model = get_model(args.adapter)
    result = decide_loaded(request, tokenizer, model, "Colibri-2B")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
