"""Parameter views and movie-disjoint prompt validation."""
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mmimdb_visual_prompt_NOSgpO"))
from common import split_movies, val_grid


def views(vector, parameters):
    return [v.view_as(p) for v,p in zip(vector.split([p.numel() for p in parameters]),parameters)]


def validation_data(ds):
    ids = [str(ds.table["image_id"][ds.index_mapper[i][0]].as_py()).zfill(7) for i in range(len(ds))]
    indices = (~split_movies(ids)).nonzero().flatten().tolist()
    labels = torch.tensor([ds.table["label"][ds.index_mapper[i][0]].as_py() for i in indices])
    return DataLoader(Subset(ds,indices),batch_size=64,num_workers=4,pin_memory=True),labels


@torch.inference_mode()
def validate(model, loader, labels):
    pieces = [[],[],[]]
    with torch.autocast("cuda",dtype=torch.float16):
        for images,texts in loader:
            images = images.cuda(non_blocking=True)
            for mt,chunks in enumerate(pieces):
                batch = dict(image=[torch.zeros_like(images) if mt==2 else images],
                             text=([""]*len(texts) if mt==1 else texts,),missing_type=[mt]*len(texts))
                chunks.append(model.mmimdb_classifier(model.infer(batch)["cls_feats"]).float().cpu())
    return val_grid(torch.stack([torch.cat(part) for part in pieces]),labels)
