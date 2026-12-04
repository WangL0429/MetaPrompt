"""Apply the image-only readout inside the deployment model."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mmimdb_pair_ablation_dZfki9"))
from predictor import load_predictor_checkpoint, infer


def load_readout(path):
    model,gen=load_predictor_checkpoint(path)
    head=torch.load(path,map_location="cpu")["poster_readout"]
    return model,gen,{k:head[k].cuda() for k in ("weight","bias","thresholds")}


@torch.inference_mode()
def forward(net,gen,head,batch):
    modes=torch.as_tensor(batch["missing_type"],device="cuda")
    active=modes==1
    if not active.any():
        return infer(net,gen,batch)
    raw=[]
    def capture(module,inputs,output):
        if output.ndim==2:
            raw.append(output)
    hook=net.model.image_encoder.ln_post.register_forward_hook(capture)
    try:
        z=infer(net,gen,batch)
    finally:
        hook.remove()
    assert len(raw)==1 and len(raw[0])==len(modes)
    logits=F.linear(raw[0][active].half().float(),head["weight"],head["bias"])
    z[active]=(logits.double()-head["thresholds"]).float()
    return z


def score_counts(y,p):
    tp=np.logical_and(y,p).sum(0)
    return 200*(tp/np.maximum(y.sum(0)+p.sum(0),1)).mean()
