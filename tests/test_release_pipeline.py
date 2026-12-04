"""Exercise the public CLI and staging without requiring CUDA or training weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.pure_state import run


class ReleasePipelineTest(unittest.TestCase):
    def test_train_defaults_to_public_clip_initialization(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(run, 'train') as train:
                run.main(['train', 'food101', '--data', tmp, '--output', str(root / 'runs')])
            args = train.call_args.args[0]
            self.assertEqual(args.task, 'food101')
            self.assertIsNone(args.initial)
            self.assertIsNone(args.masks)

    def test_test_uses_only_deployment_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / 'selected.ckpt'
            checkpoint.touch()
            with patch.object(run, 'test') as test:
                run.main(['test', 'mmimdb', '--data', tmp, '--checkpoint', str(checkpoint),
                          '--output', str(root / 'eval')])
            self.assertEqual(test.call_args.args[0].checkpoint, checkpoint.resolve())

    def test_only_pure_state_sources_are_staged(self):
        self.assertEqual({p.name for p in run.SOURCES.parent.iterdir() if p.is_dir()},
                         {'pure_state'})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.stage_mmimdb(root)
            self.assertEqual(len(list(root.rglob('*.sh'))), 0)
            self.assertEqual(len(list(root.rglob('*.ckpt'))), 0)
            for task in ('food101', 'hatememes'):
                task_dir = root / task
                task_dir.mkdir()
                run.stage_single_label(task_dir)
                for name in ('prompt_meta.py', 'candidate.py', 'evaluate.py', 'test_model.py'):
                    self.assertTrue((task_dir / name).is_file(), name)

    def test_missing_masks_are_id_stable_disjoint_and_exact(self):
        import json

        ids = [f'item-{i}' for i in range(10)]
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            run.write_masks(a, ids)
            run.write_masks(b, ids[::-1])
            for mode in ('text', 'image', 'both'):
                for rate in (50, 70, 90):
                    for seed in (42, 2026, 3407):
                        file = Path(f'{mode}_{rate}/seed_{seed}.jsonl')
                        self.assertEqual((a / file).read_bytes(), (b / file).read_bytes())
                        rows = [json.loads(line) for line in (a / file).read_text().splitlines()]
                        self.assertEqual(sum(r['text_missing'] or r['image_missing'] for r in rows), rate // 10)
                        self.assertFalse(any(r['text_missing'] and r['image_missing'] for r in rows))
                        if mode != 'both':
                            absent = 'image' if mode == 'text' else 'text'
                            self.assertFalse(any(r[f'{absent}_missing'] for r in rows))
