# MetaPrompt

MetaPrompt trains one model per task for complete, image-only and text-only inputs at different missing rates. This source release implements the pure-state update for MMIMDb, UPMC Food-101 and Hateful Memes. It contains no MetaPrompt checkpoints.

## Method

The Beta(3,2) curriculum orders low, medium and high missing rates before a mixed-rate phase. The second-order prompt update uses complete, image-only and text-only support batches and chooses a combined update on independent query samples. The candidate generator uses the two single-modality support states and learns a feature correction from the available input. The test command uses one checkpoint across all nine test conditions.

## Setup

Use Python 3.10 and a CUDA-capable PyTorch environment. Install the required packages and prepare the dataset in [Arrow format](DATA.md).

```sh
python -m pip install -r requirements.txt
```

Use `mmimdb`, `food101` or `hatememes` as the task name in these commands. The data conversion command writes the sample IDs used for test masks. For Hateful Memes, use the labeled `train`, `dev` and `test` JSONL files or the labeled `dev_seen` and `test_seen` variants. Pass either the directory containing those manifests and `img/` or its parent when it is named `data/`.

```sh
python make_arrow.py --dataset food101 --root /path/to/raw --target /path/to/arrow
```

## Train

```sh
CUDA_VISIBLE_DEVICES=0 python experiments/pure_state/run.py train food101 \
  --data /path/to/arrow --output runs
```

Training starts with the public OpenAI CLIP ViT-B/16 initialization, downloaded to `~/.cache/clip` on first use. It runs curriculum training, pure-state prompt training and candidate fitting, with checkpoint selection on validation data. The final deployment path is printed after training. MMIMDb also supports `--gpus 2` for the second-order prompt stage when two CUDA devices are visible. MMIMDb training caches intermediate features and posters in the run directory.

## Test

Use the deployment checkpoint printed by the training command.

```sh
CUDA_VISIBLE_DEVICES=0 python experiments/pure_state/run.py test food101 \
  --data /path/to/arrow --checkpoint /path/to/food101_selected.ckpt --output runs
```

The test command writes `test_grid.csv` and `per_mask.csv`. It evaluates text missing, image missing and mixed missingness at rates of 50%, 70% and 90%. It generates deterministic masks by sample ID with seeds 42, 2026 and 3407. Pass `--masks` to supply an existing mask directory such as `text_90/seed_42.jsonl`, with one JSON object per sample and the `id`, `text_missing` and `image_missing` fields. The `both` prefix denotes mixed missingness, where each selected sample has exactly one missing modality.

The prompting backbone builds on Deep Correlated Prompting, CLIP, ViLT and MMP.
