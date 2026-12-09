"""Shared paths and command-line options."""
import argparse
import os
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent


def settings(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', type=Path, default=Path(os.environ.get('CONFIG', HERE.parent / 'config/variations/BlockingLWA_daily_AS_1980_2025.yaml')))
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    base = args.config.resolve().parent
    dataset = yaml.safe_load((base / cfg['dataset_config']).read_text())
    start = args.start or cfg['time']['start']
    end = args.end or cfg['time']['end']
    workers = args.workers or cfg['processing']['workers']
    output = args.output or Path(cfg['processing']['output_root'])
    return cfg, dataset, start, end, workers, output


def data_directory_name(hemisphere, start='*', end='*', frequency='daily'):
    """Current workflow: native JRA3Q 1.25-degree grid, all seasons (AS)."""
    return f'JRA3Q_{hemisphere}_{start.replace("-", "")}_{end.replace("-", "")}_{frequency}_1p25deg_AS'


def event_file(output, event, field, hemisphere, start, end):
    """Metadata belong to the directory; filenames identify the original result objects."""
    directory = data_directory_name(hemisphere, start, end)
    return output / directory / f'{event}_{field}.pkl'
