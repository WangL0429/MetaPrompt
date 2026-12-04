"""Evaluate a single saved deployment checkpoint under nine missingness conditions."""
import argparse
from pathlib import Path

import torch

from evaluate import infer, load_model
from food_io import CASES, JOB, SEEDS, SingleLabelDataset, condition_masks, csv_out, grid, loader, setup
from single_label import BINARY, decision


@torch.inference_mode()
def main(checkpoint):
    setup()
    model = load_model(checkpoint)
    dataset = SingleLabelDataset('test')
    masks = condition_masks(dataset.ids, 'test')
    batches = []
    for images, tokens, _, _ in loader(dataset):
        images, tokens = images.cuda(), tokens.cuda()
        views = []
        for state in range(3):
            states = torch.full((len(images),), state, device='cuda', dtype=torch.long)
            views.append(decision(infer(model, images, tokens, states)))
        batches.append(torch.stack(views, 1).cpu())
    predictions = torch.cat(batches)
    metrics = ('auroc', 'acc') if BINARY else ('acc',)
    rows, per_mask = [], []
    for metric in metrics:
        means, scores = grid(predictions, dataset.labels, masks, metric)
        for mode, rate in CASES:
            rows.append(dict(metric=metric, mode=mode, rate=rate, score=means[f'{mode}_{rate}']))
            for seed in SEEDS:
                per_mask.append(dict(metric=metric, mode=mode, rate=rate, mask_seed=seed,
                                     score=scores[mode, rate, seed]))
    csv_out(JOB / 'test_grid.csv', rows)
    csv_out(JOB / 'per_mask.csv', per_mask)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    main(parser.parse_args().checkpoint)
