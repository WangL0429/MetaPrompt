"""Train and test the pure-state MetaPrompt model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile

SOURCES = Path(__file__).resolve().parent
REPO = SOURCES.parents[1]
TASKS = ('mmimdb', 'food101', 'hatememes')
MMIMDB_LAYOUT = {
    'curriculum': 'mmimdb_curriculum_20261119',
    'initial_head': 'mmimdb_head_QeuxLr',
    'initial_prompt': 'mmimdb_visual_prompt_NOSgpO',
    'meta': 'mmimdb_cross_meta_k9dMAw',
    'prompt': 'mmimdb_joint_full_9aNxqw',
    'poster_features': 'mmimdb_poster_probe_S5KTyc',
    'joint_head': 'mmimdb_joint_head_UR2YBk',
    'candidate': 'mmimdb_pair_ablation_dZfki9',
    'readout_fit': 'mmimdb_matched_probe_obZdDo',
    'local_tokens': 'mmimdb_local_pool_Gu55Zp',
    'inference': 'mmimdb_projection_diagnosis_Vnn3On',
}
DEPLOYMENT = {'mmimdb': 'selected.ckpt', 'food101': 'food101_selected.ckpt',
              'hatememes': 'rank/selected.ckpt'}


def stage_mmimdb(job):
    paths = {}
    for name, directory in MMIMDB_LAYOUT.items():
        path = job / 'pipeline/experiments' / directory
        shutil.copytree(SOURCES / 'mmimdb' / name, path, ignore=shutil.ignore_patterns('__pycache__'))
        paths[name] = path
    shutil.copyfile(SOURCES / 'mmimdb/readout.py', job / 'readout.py')
    return paths


def stage_single_label(job):
    shutil.copytree(SOURCES / 'single_label', job, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))


def execute(job, args, *command):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(job), str(REPO))),
               FOOD_JOB=str(job), METAPROMPT_DATA=str(args.data),
               METAPROMPT_MASKS=str(args.masks if args.masks else job / 'masks'),
               METAPROMPT_SINGLE_LABEL_TASK=args.task, METAPROMPT_SUPPORT='pure',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    checkpoint = getattr(args, 'checkpoint', None) or getattr(args, 'initial', None)
    if checkpoint is not None:
        env['METAPROMPT_INITIAL'] = str(checkpoint)
    else:
        env.pop('METAPROMPT_INITIAL', None)
    print('Running', *command, flush=True)
    subprocess.run([sys.executable, '-u', *command], cwd=job, env=env, check=True)


def write_masks(root, ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Expected unique, nonempty test IDs')
    for seed in (42, 2026, 3407):
        order = sorted(ids, key=lambda i: hashlib.sha256(f'{seed}/{i}'.encode()).digest())
        for rate in (50, 70, 90):
            selected = order[:round(len(ids) * rate / 100)]
            for mode in ('text', 'image', 'both'):
                n_text = {'text': len(selected), 'image': 0, 'both': (len(selected) + seed % 2) // 2}[mode]
                text, image = set(selected[:n_text]), set(selected[n_text:])
                path = root / f'{mode}_{rate}' / f'seed_{seed}.jsonl'
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('w') as out:
                    for key in sorted(ids):
                        out.write(json.dumps(dict(id=key, text_missing=key in text,
                                                  image_missing=key in image)) + '\n')


def prepare_data(job, args, splits, paths=None):
    import numpy as np
    import pyarrow as pa

    info = {}
    for split in splits:
        part = 'val' if args.task == 'food101' and split == 'dev' else split
        with pa.memory_map(str(args.data / f'{args.task}_{part}.arrow'), 'r') as source:
            table = pa.ipc.open_file(source).read_all()
            if args.task == 'hatememes' and 'image_id' not in table.column_names:
                execute(job, args, 'verify_ids.py')
                info = json.loads((job / 'verified_ids.json').read_text())
                break
            ids = [str(i) for i in table['image_id'].to_pylist()]
            if len(ids) != len(set(ids)):
                raise ValueError(f'Duplicate IDs in {split} split')
            if args.task == 'mmimdb':
                ids = [i.zfill(7) for i in ids]
                counts = [len(plots) for plots in table['plots'].to_pylist()]
                info[split] = dict(ids=ids, rows=np.repeat(np.arange(len(ids)), counts),
                                   labels=np.array(table['label'].to_pylist(), dtype=np.uint8))
                if split == 'dev':
                    info[split]['cal'] = np.array([hashlib.sha256(i.encode()).digest()[0] < 144 for i in ids])
            else:
                info['val' if split == 'dev' else split] = ids
    if args.task == 'mmimdb':
        with (paths['readout_fit'] / 'metadata.pkl').open('wb') as out:
            pickle.dump(info, out)
    if args.task == 'hatememes':
        (job / 'verified_ids.json').write_text(json.dumps(info))
    if 'test' in splits and args.masks is None:
        write_masks(job / 'masks', info['test']['ids'] if args.task == 'mmimdb' else info['test'])


def curriculum(job, args):
    (job / 'clip').symlink_to(REPO / 'clip', target_is_directory=True)
    execute(job, args, REPO / 'run.py', 'with', f'task_finetune_{args.task}',
            f'data_root={args.data}', f'{args.task}_meta=False', 'train_missing_schedule=curriculum',
            'seed=0', 'max_epoch=20', 'per_gpu_batchsize=32', 'num_gpus=1', 'val_check_interval=1.0',
            'log_dir=curriculum', 'missing_table_root=missing_tables', 'exp_name=curriculum')
    folder = job / 'curriculum/curriculum_seed0/version_0/checkpoints'
    best, = folder.glob('epoch=*.ckpt')
    return best, folder / 'last.ckpt'


def train_mmimdb(job, args, best, last):
    paths = stage_mmimdb(job)
    prepare_data(job, args, ('train', 'dev'), paths)
    if last is not None:
        folder = paths['curriculum'] / 'checkpoints/curriculum_seed0/version_0/checkpoints'
        folder.mkdir(parents=True)
        (folder / best.name).symlink_to(best)
        (folder / 'last.ckpt').symlink_to(last)
        for source, split in (('best', 'train'), ('best', 'dev'), ('last', 'dev')):
            execute(job, args, paths['initial_head'] / 'features.py', source, split)
        execute(job, args, paths['initial_head'] / 'fit.py')
        execute(job, args, paths['initial_prompt'] / 'common.py', 'init')
    else:
        (paths['initial_prompt'] / 'initial.ckpt').symlink_to(best)
    execute(job, args, paths['prompt'] / 'cache.py')
    execute(job, args, '-m', 'torch.distributed.run', '--standalone',
            f'--nproc_per_node={args.gpus}', paths['prompt'] / 'train.py')
    execute(job, args, paths['poster_features'] / 'extract.py')
    execute(job, args, paths['joint_head'] / 'extract_complete.py')
    execute(job, args, paths['joint_head'] / 'train_head.py')
    execute(job, args, paths['candidate'] / 'encode.py', 'train', 'dev')
    execute(job, args, paths['candidate'] / 'fit_semantics.py', '1', '--no-paired-supervision')
    execute(job, args, 'readout.py', 'fit')


def train_single_label(job, args, best):
    stage_single_label(job)
    prepare_data(job, args, ('train', 'dev'))
    folder = job / f'checkpoints/{args.task}_curriculum_seed0/version_0/checkpoints'
    folder.mkdir(parents=True)
    (folder / 'epoch=initial.ckpt').symlink_to(best)
    execute(job, args, 'prompt_meta.py')
    execute(job, args, 'candidate.py')
    if args.task == 'hatememes':
        execute(job, args, 'rank/rank_head.py', '--block', 'text')


def train(args):
    job = new_job(args)
    best, last = curriculum(job, args) if args.initial is None else (args.initial, None)
    if args.task == 'mmimdb':
        train_mmimdb(job, args, best, last)
    else:
        train_single_label(job, args, best)
    print('Deployment checkpoint', job / DEPLOYMENT[args.task], flush=True)


def test(args):
    job = new_job(args)
    if args.task == 'mmimdb':
        paths = stage_mmimdb(job)
        prepare_data(job, args, ('test',), paths)
        (job / DEPLOYMENT[args.task]).symlink_to(args.checkpoint)
        execute(job, args, 'readout.py', 'test')
    else:
        stage_single_label(job)
        prepare_data(job, args, ('test',))
        execute(job, args, 'test_model.py', args.checkpoint)
    print('Test results', job / 'test_grid.csv', flush=True)


def new_job(args):
    args.output.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix=f'{args.task}-{args.command}-', dir=args.output))
    print('Run directory', job, flush=True)
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    evaluation = commands.add_parser('test')
    for sub in (training, evaluation):
        sub.add_argument('task', choices=TASKS)
        sub.add_argument('--data', type=Path, required=True, help='Dataset Arrow directory')
        sub.add_argument('--output', type=Path, default=Path('runs'))
    training.add_argument('--initial', type=Path, help='Optional locally trained initialized checkpoint')
    training.add_argument('--gpus', type=int, choices=(1, 2), default=1, help='GPUs for the MMIMDb prompt stage')
    evaluation.add_argument('--checkpoint', type=Path, required=True, help='Locally trained deployment checkpoint')
    evaluation.add_argument('--masks', type=Path, help='Optional fixed test-mask directory')
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    for name in ('data', 'initial', 'checkpoint', 'masks'):
        path = getattr(args, name, None)
        setattr(args, name, path.resolve(strict=True) if path is not None else None)
    (train if args.command == 'train' else test)(args)


if __name__ == '__main__':
    main()
