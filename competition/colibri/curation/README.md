# Training corpus preparation

The epoch contains 888,200 decisions with 222,225,241 reference tokens, including one supervised marker per decision. The frozen corpus is the training input. Its source and per-example identifiers, author-provided revisions and licenses, prompts, marker-token candidates, labels, and order are retained in the Parquet. To verify a release independently, run the following from the repository root with the Qwen tokenizer at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`.

```sh
python competition/colibri/verify_epoch.py --pool pool.parquet --tokenizer tokenizer.json --out verified.json
```

The private development run retokenized every prompt and verified the supervised choice list and ordered IDs. The complete epoch and a SHA-256 for each source copy used during processing are documented in [the epoch manifest](frozen-epoch.json) and [input digests](input-digests.json).

## Generation history

The programs in `work/` are the original transformations used in the experiment. Their relative directory layout preserves the historical working paths for raw snapshots, candidate files, audit results and the sibling `outputs/` directory. The numbered corpus names inside these programs identify earlier candidate pools.

1. Source adapters in `colibri_pool250_build.py`, `colibri_pool250_pile.py`, `colibri_pool250_typed.py` and `colibri_pool250_taskmaster.py` convert source records into states, choice catalogs and labeled decisions. Selection rules cover evidence availability, source groups, unambiguous labels and option validity. Each adapter records count and exclusion statistics.
2. `colibri_pool250_audit.py` applies the initial duplicate and held-out filters. `colibri_pool250_report.py` summarizes per-source yields. `package_colibri_epoch.py` assigns stable identifiers and encodes the masked, single-token choice target. `materialize_colibri_222m.py` removes the excluded GraphSyn source and fixes example order inside local length windows.
3. `colibri_sata_documents.py` and `colibri_tool_quarantine.py` trace legal documents across languages and API identities across catalogs. The visible-field and semantic screening programs cover the training text and evidence visible to the decision. The replacement and repair programs substitute screened decisions while preserving the final token total. Replaying the full independent contamination audit requires authorized access to the upstream gated evaluation inputs and the recorded earlier split fixtures.
4. The final file is the only training input passed to Halo. The released epoch can be replayed without an evaluation-suite login. The 2B evidence penalty additionally needs the source-checked mask produced by `build_evidence_mask.py`.

Data licenses remain attached to their respective sources and adaptations. The repository carries preparation code and manifests. Original dataset text, benchmark labels, access credentials and model weights are outside Git.

## Source credits for the frozen dataset

The article credits can be reconstructed from the training pool, its frozen raw input files, and the original DROP distribution. The script joins on the native row identifiers, checks the raw snapshots and emits article-level credits for DROP, VitaminC and MultiEURLEX. The accompanying summary distinguishes the authors of items, programmatic answers and upstream verifiers in the selected Eikos and SN92 subsets.

```sh
python competition/colibri/curation/source_credits.py \
  --pool /path/to/pool.parquet --raw /path/to/frozen-inputs \
  --drop-archive /path/to/drop_dataset.zip --out /tmp/colibri-credits
```

The full training package has one Hugging Face split and passes the folder containing `pool.parquet`, `manifest.json` and `evidence.npy` directly to the Halo recipe. Its dataset card, source notices and provenance tables travel with those files. [Original DROP distribution](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip)

The auxiliary `clef/train.parquet` contains the 4B representation of the same decisions. Join on `id` to recover each source record and its credits. The reference and native inputs have 222,225,241 and 364,567,278 tokens respectively. To check each row, including its option IDs and target, use `python competition/colibri/verify_clef_inputs.py /path/to/dataset` from the checkout root. The dataset includes the same verifier and the recipe used by both HF jobs.

## Context-free controls on training data

Run `python competition/colibri/curation/audit_shortcuts.py pool.parquet /tmp/shortcut-audit.json` to reproduce the [source-level measurements](shortcut-audit.json). This diagnostic fits answer-position and unordered option-set priors on one group-hash partition and evaluates their accuracy on the other two. Related source groups remain together. The reported split sizes reflect group sizes in this corpus. The rule sees the source identity and the offered alternatives. It has no access to the state or question. Ties receive fractional credit. The positional rule covers every diagnostic row. The text-based rules exclude 94 ambiguous renderings. The file also records the source mix in each chronological third consumed by Halo. The held-out research benchmarks use a separate corpus.

## Continuations used in the release

The [published training inputs](https://huggingface.co/datasets/betitanx/colibri-decision-training/tree/8f5f5aa7be113c512b0f44d18c1a9c6133811eb7) include ordered native files, per-stage receipts, source credits and the exact parents of the final 2B and 4B steps. The 2B release ends after intent and inference. The 4B continues with rules, mixed tasks, grounding and an evidence-transfer prefix. Read each stage’s encoded file checksum before use. The [training artifact](../artifacts/training-release.json) lists the files and actual row counts.

The archived transformation code under `work/` covers the bilingual intent/reading mix (`colibri-continuacao-03`), native inference conversion (`colibri-c2-pool`), procedural variants (`colibri-c3-regras`), the final selected mixed pool (`colibri-c4-fechamento`), the grounding curriculum (`colibri-r07-c5`) and counterbalanced evidence generation (`colibri-r07-ab-evidencia`). These research scripts refer to the original local layout and may need intermediate caches, eligibility lists or source snapshots. The published native inputs and the primary training entry point support a clean replay of the final stage without those research caches.
