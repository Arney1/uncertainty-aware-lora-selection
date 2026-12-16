#!/usr/bin/env python3
"""Assemble the v3 notebook from authoritative cell sources in /tmp/opencode/nb_cells_v3.

Usage:
    python scripts/build_v3_notebook.py \
        --cells /tmp/opencode/nb_cells_v3 \
        --out notebooks/colab_experiment_v3.ipynb
"""
import argparse
import json
from pathlib import Path


def build(cells_dir: Path, out_path: Path) -> None:
    cell_files = sorted(cells_dir.glob('*.md')) + sorted(cells_dir.glob('*.py'))
    # Keep numeric order across both extensions.
    cell_files = sorted(cell_files, key=lambda p: int(p.stem))
    cells = []
    for path in cell_files:
        source = path.read_text(encoding='utf-8')
        lines = source.splitlines(keepends=True)
        if lines and not lines[-1].endswith('\n'):
            lines[-1] = lines[-1] + '\n'
        cell_type = 'markdown' if path.suffix == '.md' else 'code'
        cell = {
            'cell_type': cell_type,
            'metadata': {},
            'source': lines,
        }
        if cell_type == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
        cells.append(cell)

    notebook = {
        'cells': cells,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {'name': 'python', 'version': '3.11'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'Wrote {len(cells)} cells to {out_path}')


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', default=str(repo_root / 'notebooks' / 'v3_cells'))
    parser.add_argument('--out', default=str(repo_root / 'notebooks' / 'colab_experiment_v3.ipynb'))
    args = parser.parse_args()
    build(Path(args.cells), Path(args.out))


if __name__ == '__main__':
    main()
