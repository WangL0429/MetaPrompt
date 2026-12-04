"""Load the shared single-label deployment model and route by visible modality."""
import torch
import torch.nn.functional as F

from single_label import N_CLASSES, TAG, head
from food_io import load_native, state_features
from candidate import candidate_scores
from predictor import SemanticPredictor


def load_model(path):
    net=load_native(path)
    ck=torch.load(path,map_location="cpu")
    spec=ck[f"{TAG}_candidate"]
    gen=SemanticPredictor(spec["k"],categorical=spec["categorical"]).cuda().eval().requires_grad_(False)
    gen.load_state_dict(spec["weights"])
    raw=ck.get(f"{TAG}_image_readout")
    return net,gen,((raw["weight"].cuda(),raw["bias"].cuda()) if raw is not None else None)


@torch.inference_mode()
def infer(model,images,tokens,states,*,compare=False):
    net,gen,raw=model
    n=len(images)
    out=torch.empty(n,N_CLASSES,device=images.device)
    without=torch.empty_like(out) if compare else None
    w={1:head(net).weight[:,512:],2:head(net).weight[:,:512]}
    for state in range(3):
        rows=torch.where(states==state)[0]
        if not len(rows):
            continue
        use_raw = state==1 and raw is not None
        d=state_features(net,images[rows],tokens[rows],state,raw_only=(use_raw and not compare))
        if use_raw:
            out[rows]=F.linear(d["raw"].float(),*raw)
        if use_raw and not compare:
            continue
        if state:
            z=candidate_scores(gen,None,d,torch.arange(len(rows),device=rows.device),state,w)
        else:
            z=d["base0"]
        if not use_raw:
            out[rows]=z
        if compare:
            without[rows]=z
    return (out,without) if compare else out
