"""Repository locations shared by all scripts (inputs under data/, outputs under runs/, runs_api/ and results/)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'               # generated episode sets, Oxford-IIIT Pet selection, built Psych-101 episodes
RUNS_DIR = ROOT / 'runs'               # open-model outputs: runs/<model>/<job>
RUNS_API_DIR = ROOT / 'runs_api'       # proprietary-model outputs
RESULTS_DIR = ROOT / 'results'         # analysis outputs
FIGURES_DIR = ROOT / 'paper' / 'figures'


def module_env():
    """Environment for `python -m vtrust...` subprocesses started from any working directory."""
    import os
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    return env
