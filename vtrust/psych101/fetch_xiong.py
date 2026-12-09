"""Download the xiong2023 changing-bandit inputs at pinned revisions (no code from the data is executed).
  * Psych-101 prompts_training.jsonl (859 MB) is streamed; only the lines of xiong2023neural/exp1.csv are kept.
  * marcelbinz/xiong2023neural exp1 parquet (raw per-trial values; no declared license: analysis only, not
    redistributed).
Usage: python -I vtrust/psych101/fetch_xiong.py
"""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / '.cache/datasets/psych101_xiong2023/raw'
PSY = ('https://huggingface.co/datasets/marcelbinz/Psych-101/resolve/'
       '611565c66395e2787cd7e3305149bb75dc138024/prompts_training.jsonl')
PARQ = ('https://huggingface.co/datasets/marcelbinz/xiong2023neural/resolve/'
        '565dd050f4f146324c458ab7da664c2cf25e2310/exp1/train-00000-of-00001.parquet')
KEY = b'xiong2023neural/exp1.csv'


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    slice_path = RAW / 'psych101_xiong2023neural_exp1.jsonl'
    if not slice_path.exists():
        buf, kept = b'', []
        with urllib.request.urlopen(PSY, timeout=600) as r:
            while chunk := r.read(1 << 22):
                buf += chunk
                *lines, buf = buf.split(b'\n')
                kept += [l + b'\n' for l in lines if KEY in l]
        if buf and KEY in buf:
            kept.append(buf if buf.endswith(b'\n') else buf + b'\n')
        slice_path.write_bytes(b''.join(kept))
    parq = RAW / 'xiong2023neural_exp1_train.parquet'
    if not parq.exists():
        urllib.request.urlretrieve(PARQ, parq)
    print(f'xiong2023 inputs in {RAW}')


if __name__ == '__main__':
    main()
