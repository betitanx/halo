# Colibri decision models

Team lead: @betitanx

Competition branch: `codex/colibri-release`

Track: Hugging Face post-training (`ft-hf`). Partner track: Modal.

Colibri ranks the named options in a request using the supplied state and instructions. The primary entry is **Colibri-2B R03-C2**, a Halo continuation of Qwen3.5-2B. **Colibri-4B R07-C5 B** is its companion, with a trained Clef decision head. The selected lineages processed 268,803,035 and 514,173,719 native input tokens, respectively. [Release identities and measurement receipts](colibri/artifacts/selected-checkpoints.json)

## Released checkpoints

[Colibri-2B R03-C2](https://huggingface.co/betitanx/Colibri-2B) and [Colibri-4B R07-C5 B](https://huggingface.co/betitanx/Colibri-4B) include weights, inference code, an example request and licenses. The 4B release requires both its adapter and Clef head. The [final 4B training recipe](colibri/recipes/r07-c5-b/sky.yaml) records both candidate runs. Training recipes expect the original input and parent-checkpoint layout on the mounted volume. The evaluation command fetches its public inputs independently.

## Primary comparison

The original Qwen3.5-2B scored **65.77%** and the released R03-C2 scored **74.77%** (+8.99 percentage points). This is the mean of 3 measured inference pairs on the Apple M4. The reserve contains 1,184 requests across abstention, Belebele, MQuAKE, QASC, S1Arena and SQuAD 2.0. Each task has the same weight. A disjoint 477-request split is used to fit a temperature for probability diagnostics. Each model receives the same options, ordering and inputs. Raw argmax determines accuracy. The previously reported 75.28% on RTX belongs to the earlier R03 checkpoint. In a separate 15-slice RTX evaluation, R03-C2 averaged 67.56% and Nadia 1.5 Small averaged 53.26%. These panels have different task compositions. [RTX results](colibri/artifacts/final-continuations-rtx.json)

## Companion model

B trained for 48 additional updates on 3,072 English and Brazilian Portuguese evidence decisions from the corrected pool. On 192 development pairs, B answered both variants correctly 134 times, A did so 120 times and their parent R07-C5 did so 42 times. We selected B before scoring transfer. Across 48 held-out scenarios in two languages, B scored **140/192 pairs** and Nadia 1.5 Large scored **30/192**. B scored 68/96 in English and 72/96 in Brazilian Portuguese. The paired difference was +57.29 percentage points (95% interval +44.27 to +69.79).

On the 15 historical benchmarks, the equal-benchmark mean was **75.22% for B and 73.94% for Nadia**. The paired 95% interval for the difference was −1.82 to +4.29 percentage points. The models split the benchmarks 7 wins each and one tie. They answered 986 and 993 of the 1,237 decisions correctly, respectively. These M4 measurements compare two adapted models. The complete standalone Decision Index Public 0.3 score is unverified for both released checkpoints. [Per-benchmark counts](colibri/artifacts/r07-c5-b-retention.csv)

## Reproduction

From the checkout root, run the `finetune.eval_command` in the [manifest](submission.yaml). Set `MODEL` to `Qwen/Qwen3.5-2B` and `REVISION` to `15852e8c16360a2fea060d615a32b45270f8a8fc` for the baseline. For Colibri, set `MODEL` to the extracted `Colibri-2B` directory and `REVISION` to adapter SHA-256 `0b845bc56549fbeaf32725d8d29fe208a0d4fb6463cbebae964591598411382d`. A published adapter can also be specified by Hub ID and exact 40-character commit. Run each with `SEED` 3408, 3409 and 3410. Each model/seed writes its score to a separate directory. Use a fresh work directory for independent reruns of the same seed. CUDA is the Halo runtime. Apple silicon additionally uses MLX 0.32.5 and mlx-lm 0.32.2. All source data are rebuilt and checked against a frozen SHA-256 before inference.

The primary lineage used [R03](colibri/recipes/r03/sky.yaml), [C1](colibri/recipes/r03-c1/sky.yaml) and [C2](colibri/recipes/r03-c2/sky.yaml) in sequence. The continuation expects its parent adapter plus the ordered native data and digest receipt. The B transfer test includes repeated presentations of a scenario. Its uncertainty interval resamples scenarios. The 15 historical benchmarks measure retention after repeated development use.

For the published primary checkpoint, use `MODEL=betitanx/Colibri-2B` and `REVISION=1df73572bc325edf2d50c604f0e575ba05d39d55`. The companion revision is `cc4985f882ea1e9617206a2ee6c877aea857405c`. The archived first-stage R03 launcher used the overrides in [the launch receipt](colibri/artifacts/r03-training-recipe.json), including `ARM=evidence` and `RUN_ID=r03-final`. Run it with the archived recipe directory as its workdir.

## Platforms used

SkyPilot managed the five initial 2B Halo runs on Modal (US$170.51 in training and US$12.16 for their official benchmarks). Hugging Face Jobs ran the original 4B runs on one and two RTX PRO 6000 GPUs. Later continuations also used Halo. Final local verification used an Apple M4 with 16 GB of unified memory. The manifest credits the Qwen backbones, the Clef reader, Nadia-1.5 and the data sources.

Rules read and accepted by @betitanx, 2026-12-04.
