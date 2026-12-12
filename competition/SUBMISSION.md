# Colibri decision models

Team lead: @betitanx · Public branch: `codex/colibri-release` · Track: `ft-hf` · Partner: `modal`

Artinos post-trained Qwen3.5 with Halo to select a named option from a state and instructions. **Colibri-2B** is the primary entry. It scores vocabulary markers and learned an evidence penalty followed by two supervised continuations. **Colibri-4B** is the companion. It scores alternatives with a trained Clef head and adapter. Its last update used 3,072 counterbalanced English and Brazilian Portuguese decisions. The selected lineages processed 268,803,035 and 514,173,719 native input tokens, respectively. [Writeup](https://huggingface.co/spaces/betitanx/colibri-decision-models) · [Training data and source licenses](https://huggingface.co/datasets/betitanx/colibri-decision-training)

## Results

| Evaluation | Original Qwen | Colibri |
|---|---:|---:|
| 2B · six-task reserve, 1,184 requests | 65.77% | 74.77% |
| 4B · six-task development, 707 requests on Apple M4 | 79.61% | 80.29% |
| 4B · 15 historical benchmarks, 1,237 fields | 60.09% | 75.22% |
| 4B · 14 benchmarks with valid outputs from both systems | 64.38% | 74.12% |

On the 707 development requests, the paired difference was +0.68 points (95% bootstrap interval −2.29 to +3.72). [Task counts](colibri/artifacts/4b-base-development-apple.json). Three 2B inference replays on Apple M4 produced the same macro accuracy. The 4B baseline interface returned zero valid decisions on BANKING77. Across the remaining tasks the paired gain was 9.74 points (95% bootstrap interval 5.27–13.88). These 15 benchmarks were used in development. On the separate bilingual transfer set, Colibri-4B solved both variants of 140/192 pairs versus 30/192 for Nadia-1.5 Large. The complete Decision Index Public Text 0.3 scores are **29.49** and **43.40** for Colibri-2B and Colibri-4B. [Results and predictions](https://huggingface.co/datasets/artinos/colibri-decision-index-results) · [Per-task baseline comparison](colibri/artifacts/4b-base-comparison.json)

## Reproduce

Run the same `finetune.eval_command` in the [manifest](submission.yaml) from the checkout root for each model below with `SEED=3408`, `3409` and `3410`. Set the environment variables before running the command. It rebuilds the inputs and checks their frozen digest. Use a fresh work directory for independent repeats.

| MODEL | REVISION |
|---|---|
| `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| `betitanx/Colibri-2B` | `0470cd970d873e9f7c15cfb54f89f52d246fd97f` |

The [primary training entry point](colibri/train_release.py) verifies the public parent adapter and exact ordered inputs before training. Add `--prepare-only` to validate these on CPU. The [4B recipe](colibri/recipes/4b-evidence-transfer/sky.yaml) uses the dataset’s `transfer/4b/parent/` and `transfer/recipe-inputs/` on a writable mount. Mount the frozen Qwen3.5-4B base at the path in the recipe. The public [2B](https://huggingface.co/betitanx/Colibri-2B) and [4B](https://huggingface.co/betitanx/Colibri-4B) releases include inference code, weights and licenses. SkyPilot ran the initial five single-GPU Halo runs on Modal. Hugging Face Jobs ran the initial 4B training on one and two RTX PRO 6000 GPUs.

Rules read and accepted by @betitanx, 2026-12-04.
