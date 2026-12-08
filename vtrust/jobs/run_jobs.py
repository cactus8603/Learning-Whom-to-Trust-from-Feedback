"""Greedy multi-GPU job launcher for jobs.jsonl (CUDA; ROCm builds of PyTorch also work).

python -m vtrust.jobs.run_jobs --gpus 0 1 2 3 [--models qwen3vl32b ...] [--only dev_ ho_] [--tier 1 2]
- jobs.jsonl lists every open-model run used in the paper, once; outputs go to runs/<model>/<job>.
  Each job's script is run as a module (`python -m vtrust.runners.run_volatile ...`) from the repository root.
  Tiers: 1 core held-out, robustness and control runs; 2 Summary variants and window selection, image/chart reports,
  Psych-101 and masking; 3 oracle/truncated variants, compact-prompt development runs of the larger models and the
  reasoning model; 4 development-set wording and masking runs (8B models); 5 post-review runs (8B models).
- Each job gets `gpus` devices (field of the job, 1 by default: one GPU that holds the model's bf16 weights, see
  `gb` in models.json; --gpus-per-job overrides it). Every job runs with --sharded, so the weights are placed over
  the devices it is given; the scoring path (bf16 weights, fp32 output head, candidate logits) is the same on any GPU.
- A job is skipped if its runner wrote <output>/_COMPLETE* (written only after the runner verified the
  expected row count). Runners are resumable, so a crash or partial run is simply rerun.
- <output>/_LOCK holds the pid of a live runner; such jobs are skipped (prevents two writers).
- Logs: <output>/launcher.log
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=Path, default=HERE / 'jobs.jsonl')
    ap.add_argument('--gpus', nargs='+', required=True)
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--only', nargs='+', help='substring filters on job id')
    ap.add_argument('--tier', type=int, nargs='+', help='run only these tiers (1 = core evidence chain first)')
    ap.add_argument('--gpus-per-job', type=int, help="override the jobs' gpus field (e.g. 2 for a 32B model on 48GB cards)")
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--model-root', type=Path, default=ROOT / '.cache/models')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    reg = json.loads((HERE / 'models.json').read_text())
    jobs = [json.loads(l) for l in open(a.jobs)]
    if a.models:
        jobs = [j for j in jobs if j['model'] in a.models]
    if a.only:
        jobs = [j for j in jobs if any(s in j['id'] for s in a.only)]
    if a.tier:
        jobs = [j for j in jobs if j.get('tier', 2) in a.tier]
    if a.gpus_per_job:
        jobs = [dict(j, gpus=a.gpus_per_job) for j in jobs]
    def complete(j):
        return any((ROOT / j['output']).glob('_COMPLETE*'))

    def locked(j):
        lock = ROOT / j['output'] / '_LOCK'
        if not lock.exists():
            return False
        try:
            os.kill(int(lock.read_text().strip()), 0)
            return True
        except (ValueError, ProcessLookupError, PermissionError):
            return False
    jobs = [j for j in jobs if not complete(j) and not locked(j)]
    failed = [j['id'] for j in jobs if not 1 <= j['gpus'] <= len(a.gpus)]   # could never be scheduled
    for jid in failed:
        print(f'SKIPPED {jid}: needs more GPUs than given ({len(a.gpus)})', flush=True)
    jobs = [j for j in jobs if j['id'] not in failed]
    print(f'{len(jobs)} pending jobs on GPUs {a.gpus}', flush=True)
    free, running = list(a.gpus), []
    while jobs or running:
        for p, j, g in list(running):
            if p.poll() is not None:
                running.remove((p, j, g))
                free += g
                ok = p.returncode == 0 and complete(j)
                (ROOT / j['output'] / '_LOCK').unlink(missing_ok=True)
                print(f'{time.strftime("%T")} {"done" if ok else "FAILED rc=" + str(p.returncode)} {j["id"]}', flush=True)
                if not ok:
                    failed.append(j['id'])
        for j in list(jobs):
            if j['gpus'] <= len(free):
                g, free = free[:j['gpus']], free[j['gpus']:]
                m = reg[j['model']]
                mdir = a.model_root / m['id'].split('/')[1] / m['revision']
                module = j['script'].removesuffix('.py').replace('/', '.')
                cmd = [a.python, '-m', module, '--model-dir', str(mdir), '--model-id', m['id'],
                       '--sharded', '--output', str(ROOT / j['output']), *j['args']]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(g), HIP_VISIBLE_DEVICES=','.join(g))
                env.pop('ROCR_VISIBLE_DEVICES', None)   # a preset ROCR mask would remap the indices
                print(f'{time.strftime("%T")} start {j["id"]} on {g}', flush=True)
                if a.dry_run:
                    print('  ', ' '.join(cmd))
                    free += g
                    jobs.remove(j)
                    continue
                (ROOT / j['output']).mkdir(parents=True, exist_ok=True)
                log = open(ROOT / j['output'] / 'launcher.log', 'a')
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                (ROOT / j['output'] / '_LOCK').write_text(str(proc.pid))
                running.append((proc, j, g))
                jobs.remove(j)
        if jobs or running:
            time.sleep(5)
    if failed:
        print(f'{len(failed)} job(s) failed or were skipped: {" ".join(failed)}', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
