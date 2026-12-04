"""Fit the MMIMDb image-only readout and evaluate the deployment checkpoint."""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

JOB = Path(__file__).resolve().parent
EXP = JOB / "pipeline/experiments"
SEM = EXP / "mmimdb_pair_ablation_dZfki9"
DIAG = EXP / "mmimdb_projection_diagnosis_Vnn3On"
MATCH = EXP / "mmimdb_matched_probe_obZdDo"
sys.path[:0] = [str(SEM), str(MATCH), str(DIAG)]
from semantic_io import load, plots, setup, csv_out, store, load_test_masks
from compare import ap, logits, thresholds
from probe_fit import fit
from replay_readout import forward, load_readout, score_counts

SOURCE = SEM / "k1/text90.ckpt"
DEPLOY = JOB / "selected.ckpt"
MASK_SEEDS = (42, 2026, 3407)


def metadata():
    with (MATCH / "metadata.pkl").open("rb") as f:
        return pickle.load(f)


def verify_data(ds, info):
    rows = np.fromiter((ds.index_mapper[i][0] for i in range(len(ds))), dtype=np.int64)
    assert [str(x).zfill(7) for x in ds.table["image_id"].to_pylist()] == info["ids"]
    np.testing.assert_array_equal(rows, info["rows"])
    np.testing.assert_array_equal(ds.table["label"].to_pylist(), info["labels"])


@torch.inference_mode()
def raw_posters(net, split, info):
    ds = plots(net.hparams.config, split)
    verify_data(ds, info)
    first = np.unique(info["rows"], return_index=True)[1]
    ds = Subset(ds, first.tolist())
    features = []
    encoder = net.model.image_encoder
    captured = []
    hook = encoder.ln_post.register_forward_hook(lambda mod, args, out: captured.append(out))
    try:
        for image, _ in DataLoader(ds, batch_size=64, num_workers=5, pin_memory=True):
            n = len(image)
            with torch.autocast("cuda", dtype=torch.float16):
                z = net.infer(dict(image=[image.cuda()], text=([""] * n,), missing_type=[1] * n))["cls_feats"]
                assert len(captured) == 1
                raw = captured.pop()
                assert raw.shape == (n, 768)
                torch.testing.assert_close(raw @ encoder.proj, z[:, :512], rtol=0, atol=0)
            features.append(raw.half().cpu())
    finally:
        hook.remove()
    return torch.cat(features)


def train():
    setup()
    meta = metadata()
    net, checkpoint = load(SOURCE)
    assert checkpoint["hyper_parameters"]["config"]["seed"] == 0
    assert checkpoint["semantic_predictor"]["semantic_weight"] == 0
    net.cuda().eval().requires_grad_(False)
    tr, dev = meta["train"], meta["dev"]
    assert set(tr["ids"]).isdisjoint(dev["ids"])
    x = raw_posters(net, "train", tr)
    xv = raw_posters(net, "dev", dev).numpy()
    del net
    cal = dev["cal"]
    assert len(x) == 15552 and cal.sum() == 1444
    data = dict(x=x, labels=torch.from_numpy(tr["labels"]), weight=torch.from_numpy(np.bincount(tr["rows"])))
    weights, labels = np.bincount(dev["rows"])[cal], dev["labels"][cal]
    trials, log = [], []
    for ridge in (.0003, .003, .03, .3, 3., 30., 300.):
        w, b, grad = fit(data, torch.zeros(23, 768), torch.zeros(23), ridge)
        z = logits(xv[cal], w, b)
        score = ap(labels, z, weights)
        trials.append((score, ridge, w, b, z))
        log.append(dict(ridge=ridge, cal_macro_AP=score, max_gradient=grad))
    _, ridge, w, b, z = max(trials, key=lambda t: (t[0], t[1]))
    checkpoint["poster_readout"] = dict(weight=w, bias=b, thresholds=torch.as_tensor(thresholds(labels, z, weights)),
                                         ridge=ridge, input="image_encoder.ln_post")
    csv_out(JOB / "readout_calibration.csv", log)
    store(DEPLOY, checkpoint)
    print("Locked", SOURCE.resolve(), ridge, len(x), int(cal.sum()), flush=True)


@torch.inference_mode()
def test():
    setup()
    net, gen, head = load_readout(DEPLOY)
    info = metadata()["test"]
    ds = plots(net.hparams.config, "test")
    verify_data(ds, info)
    rows = info["rows"]
    y = info["labels"][rows]
    masks = load_test_masks(info["ids"], ("text", "image", "both"), (50, 70, 90))
    predictions = []
    for image, texts in DataLoader(ds, batch_size=64, num_workers=5, pin_memory=True):
        image = image.cuda()
        views = []
        for state in (0, 1, 2):
            batch = dict(image=[torch.zeros_like(image) if state == 2 else image],
                         text=([""] * len(image) if state == 1 else texts,),
                         missing_type=[state] * len(image))
            views.append(forward(net, gen, head, batch).cpu().numpy() > 0)
        predictions.append(np.stack(views, axis=1))
    deployed = np.concatenate(predictions)
    index = np.arange(len(rows))
    per_mask, grid = [], []
    for (mode, rate, seed), mask in masks.items():
        pred = deployed[index, mask.numpy()[rows]]
        per_mask.append(dict(mode=mode, rate=rate, mask_seed=seed, macro_f1=float(score_counts(y, pred))))
    for mode in ("text", "image", "both"):
        for rate in (50, 70, 90):
            scores = [r["macro_f1"] for r in per_mask if (r["mode"], r["rate"]) == (mode, rate)]
            assert len(scores) == len(MASK_SEEDS)
            grid.append(dict(mode=mode, rate=rate, macro_f1=float(np.mean(scores))))
    csv_out(JOB / "per_mask.csv", per_mask)
    csv_out(JOB / "test_grid.csv", grid)


if __name__ == "__main__":
    {"fit": train, "test": test}[sys.argv[1]]()
