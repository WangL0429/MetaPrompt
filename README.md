# MetaPrompt

MetaPrompt trains one checkpoint per classification task for paired, image-only and text-only inputs across different missing rates. This repository includes the seed-0 pure-state update used for MMIMDb, UPMC Food-101 and Hateful Memes.

## Method

1. A Beta(3, 2) missing-rate curriculum progresses through low, medium and high missingness during the first 80% of training steps. The remaining steps mix rates.
2. Shared prompts receive three support updates, computed from complete, image-only and text-only views of the same support examples. A separate scoring batch measures how each normalized update changes the loss under text-missing, image-missing and mixed conditions at the current rate. Convex weights combine the directions for a virtual update. The outer loss differentiates through that update.
3. With the backbone fixed, a shared generator learns from the two single-modality support views. It generates one 512-dimensional candidate from the observed global and local features. The existing classifier weights for the missing side map the candidate to a score correction. A learned gate mixes the observed-only and candidate predictions in probability space.

At inference, the sample's visible modalities determine the prediction path. MMIMDb and Food-101 use a fitted pre-projection visual readout for image-only inputs. Hateful Memes uses the shared candidate in both single-modality states and folds a validation-selected text-side adjustment into the classifier.

## Seed-0 test results

Each entry is the mean across nine conditions (50%, 70% and 90% missing text, image or a mixture of the two directions), each evaluated with three fixed test masks. Both columns use the same test masks and task-specific checkpoint-selection rules. Scores are on a 0–100 scale.

| Dataset and metric | Earlier support sampling | Pure-state support | Change in points |
| --- | ---: | ---: | ---: |
| MMIMDb Macro-F1 | 56.595 | 56.477 | −0.118 |
| Food-101 top-1 accuracy | 85.484 | 85.482 | −0.002 |
| Hateful Memes AUROC | 67.532 | 67.263 | −0.269 |
| Hateful Memes accuracy | 60.633 | 58.300 | −2.333 |

Per-condition comparisons are available for [MMIMDb](experiments/pure_state/benchmarks/mmimdb.csv), [Food-101](experiments/pure_state/benchmarks/food101.csv) and [Hateful Memes](experiments/pure_state/benchmarks/hatememes.csv).

## Run the pure-state method

Use the [pure-state runner](experiments/pure_state/run.py) from the repository root. The experiments used Python 3.10, PyTorch 2.2.2, torchvision 0.17.2 and CUDA. The two-column package list in `requirements.txt` records the environment versions. Install the appropriate CUDA-enabled PyTorch build for your system. Prepare the [Arrow datasets](DATA.md) and the CLIP ViT-B/16 weights used by the backbone.

The runner starts at the input checkpoint of the second-order stage. Supply the seed-0 curriculum checkpoint for Food-101 or Hateful Memes. MMIMDb uses the seed-0 checkpoint with the selected shared classification head and the initialized dynamic prompts (the historical `mmimdb_visual_prompt_NOSgpO/initial.ckpt`). Exact-score reproduction requires the matching starting weights, data splits and fixed mask manifests. These inputs are external to this source release.

`--data` points to the Arrow directory for one dataset. For Hateful Memes it also contains `data.jsonl`, the split CSVs (`train.csv`, `valid.csv`, `test.csv`) and `image/` to verify the IDs against the Arrow rows. Under `--masks`, provide one JSONL per condition and mask seed, e.g. `text_90/seed_42.jsonl`. Directory prefixes are `text`, `image` and `both`. Seeds are 42, 2026 and 3407. Each row has the sample ID and the Boolean fields `text_missing` and `image_missing`.

```sh
CUDA_VISIBLE_DEVICES=0,1 python experiments/pure_state/run.py mmimdb \
  --data /data/mmimdb --masks /masks/mmimdb --initial /weights/mmimdb-initial.ckpt --output runs

CUDA_VISIBLE_DEVICES=0 python experiments/pure_state/run.py food101 \
  --data /data/food101 --masks /masks/food101 --initial /weights/food101-curriculum.ckpt --output runs

CUDA_VISIBLE_DEVICES=0 python experiments/pure_state/run.py hatememes \
  --data /data/hatememes --masks /masks/hatememes --initial /weights/hatememes-curriculum.ckpt --output runs
```

Each invocation prints a fresh run directory and executes the 20-epoch prompt and 20-epoch generator stages, validation-based selection and nine-condition test. MMIMDb first rebuilds the poster and teacher-feature caches, and uses two GPUs for prompt training.

| Dataset | Deployment checkpoint within the run | Per-condition test scores |
| --- | --- | --- |
| MMIMDb | `selected.ckpt` | `test_grid.csv` |
| Food-101 | `food101_selected.ckpt` | `test_grid.csv` |
| Hateful Memes | `rank/selected.ckpt` | `rank/test_grid.csv` (ranked column) |

The original prompting backbone builds on [Deep Correlated Prompting](https://arxiv.org/abs/2410.06558), [CLIP](https://github.com/openai/CLIP), [ViLT](https://github.com/dandelin/ViLT) and [MMP](https://github.com/yilunlee/missing_aware_prompts).
