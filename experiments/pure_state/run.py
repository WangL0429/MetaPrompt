"""Seed-zero prompt training, single-candidate fitting and nine-condition evaluation."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

SOURCES = Path(__file__).resolve().parents[1]
SINGLE = {"food101": "food101_single_candidate_t7UwPp", "hatememes": "hatememes_single_candidate_K7tOoa"}
BASE = "mmimdb_joint_full_9aNxqw"
VIS = "mmimdb_visual_prompt_NOSgpO"
MATCH = "mmimdb_matched_probe_obZdDo"
POSTER = "mmimdb_poster_probe_S5KTyc"
JOINT = "mmimdb_joint_head_UR2YBk"
SEM = "mmimdb_pair_ablation_dZfki9"


def single_label(task, job, checkpoint):
    source = SOURCES / SINGLE[task]
    for script in source.glob("*.py"):
        shutil.copyfile(script, job / script.name)
    warm = job / "checkpoints" / f"{task}_curriculum_seed0/version_0/checkpoints"
    warm.mkdir(parents=True)
    (warm / "epoch=initial.ckpt").symlink_to(checkpoint)
    stages = [["prompt_meta.py"], ["candidate.py"]]
    if task == "food101":
        return stages + [["evaluate.py"]]
    rank = job / "rank"
    rank.mkdir()
    for script in (SOURCES / "hatememes_rank_text_uLdKlk").glob("*.py"):
        shutil.copyfile(script, rank / script.name)
    return [["verify_ids.py"], *stages, ["rank/rank_head.py", "--block", "text"],
            ["rank/rank_test.py", "--replication"]]


def mmimdb(job, checkpoint):
    exp = job / "pipeline/experiments"
    exp.mkdir(parents=True)
    modules = {
        "mmimdb_curriculum_20261119": "evaluate_mmimdb",
        "mmimdb_head_QeuxLr": "features fit",
        VIS: "common",
        "mmimdb_cross_meta_k9dMAw": "train_meta meta_weights",
        BASE: "train cache model_io rule",
        POSTER: "extract fit_probe",
        JOINT: "extract_complete train_head",
        SEM: "fit_semantics semantic_io predictor",
        MATCH: "compare probe_fit prepare",
        "mmimdb_local_pool_Gu55Zp": "pool",
        "mmimdb_projection_diagnosis_Vnn3On": "diagnose replay_readout",
    }
    for folder, names in modules.items():
        (exp / folder).mkdir()
        for name in names.split():
            shutil.copyfile(SOURCES / folder / (name + ".py"), exp / folder / (name + ".py"))
    shutil.copyfile(SOURCES / "mmimdb_semantics_X7IWAN/encode.py", exp / SEM / "encode.py")
    shutil.copyfile(SOURCES / "mmimdb_readout_seed1_xb4afK/readout.py", job / "readout.py")
    (exp / VIS / "initial.ckpt").symlink_to(checkpoint)
    return [
        [exp / BASE / "cache.py"], [exp / MATCH / "prepare.py", exp / MATCH],
        ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", exp / BASE / "train.py"],
        [exp / POSTER / "extract.py"], [exp / JOINT / "extract_complete.py"], [exp / JOINT / "train_head.py"],
        [exp / SEM / "encode.py", "train", "dev"], [exp / SEM / "fit_semantics.py", "1", "--no-paired-supervision"],
        ["readout.py", "fit"], ["readout.py", "test"],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["mmimdb", *SINGLE])
    parser.add_argument("--data", type=Path, required=True, help="Dataset-specific Arrow directory")
    parser.add_argument("--masks", type=Path, required=True, help="Dataset-specific fixed-mask directory")
    parser.add_argument("--initial", type=Path, required=True, help="Seed-zero starting checkpoint for this task")
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for independent runs")
    args = parser.parse_args()
    data, masks, initial = [p.resolve(strict=True) for p in (args.data, args.masks, args.initial)]
    for kind in ("text", "image", "both"):
        for rate in (50, 70, 90):
            for seed in (42, 2026, 3407):
                (masks / f"{kind}_{rate}/seed_{seed}.jsonl").resolve(strict=True)
    args.output.mkdir(exist_ok=True, parents=True)
    job = Path(tempfile.mkdtemp(prefix=args.task + "-", dir=args.output.resolve()))
    stages = mmimdb(job, initial) if args.task == "mmimdb" else single_label(args.task, job, initial)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(job), str(SOURCES.parent))),
               FOOD_JOB=str(job), METAPROMPT_DATA=str(data), METAPROMPT_MASKS=str(masks),
               METAPROMPT_INITIAL=str(initial), METAPROMPT_SINGLE_LABEL_TASK=args.task,
               METAPROMPT_SUPPORT="pure", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    print("Run directory", job, flush=True)
    for stage in stages:
        print("Running", *stage, flush=True)
        subprocess.run([sys.executable, "-u", *stage], env=env, cwd=job, check=True)


if __name__ == "__main__":
    main()
