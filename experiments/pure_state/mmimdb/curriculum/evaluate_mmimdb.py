"""Load the MMIMDb test masks by movie ID."""
import json
import os
from pathlib import Path

import torch

DATA = Path(os.environ["METAPROMPT_DATA"])
SEEDS = (42, 2026, 3407)
RATES = (50, 70, 90)
MODES = ("both", "image", "text")


def load_test_masks(ids, modes, rates):
    unique_ids = set(ids)
    masks = {}
    for mode in modes:
        for rate in rates:
            for seed in SEEDS:
                path = Path(os.environ["METAPROMPT_MASKS"]) / f"{mode}_{rate}" / f"seed_{seed}.jsonl"
                by_id = {}
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    sample_id = row["id"]
                    text_missing = row["text_missing"]
                    image_missing = row["image_missing"]
                    if sample_id in by_id or text_missing and image_missing:
                        raise ValueError(f"Invalid mask entry for {sample_id} in {path}")
                    by_id[sample_id] = int(text_missing) + 2 * int(image_missing)
                if by_id.keys() != unique_ids:
                    raise ValueError(f"Test IDs do not match {path}")
                masks[mode, rate, seed] = torch.tensor([by_id[item_id] for item_id in ids])
    return masks
