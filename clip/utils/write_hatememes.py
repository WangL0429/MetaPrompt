"""Convert the labeled Hateful Memes splits to Arrow, retaining sample IDs."""
import json
from pathlib import Path

import pyarrow as pa
from tqdm import tqdm


def make_arrow(root, dataset_root, single_plot=False):
    root = Path(root)
    if (root / 'data' / 'train.jsonl').is_file():
        root /= 'data'
    target = Path(dataset_root)
    target.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'dev', 'test'):
        manifest = root / f'{split}.jsonl'
        if split != 'train' and not manifest.is_file():
            manifest = root / f'{split}_seen.jsonl'
        rows = []
        with manifest.open(encoding='utf-8') as stream:
            for line in tqdm(stream, desc=split):
                item = json.loads(line)
                rows.append(dict(image=(root / item['img']).read_bytes(), text=[item['text']],
                                 label=int(item['label']), image_id=str(item['id']), split=split))
        table = pa.Table.from_pylist(rows)
        with pa.OSFile(str(target / f'hatememes_{split}.arrow'), 'wb') as sink:
            with pa.ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table)
