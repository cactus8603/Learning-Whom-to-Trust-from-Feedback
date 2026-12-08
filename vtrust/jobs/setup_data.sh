#!/bin/bash
# Regenerate the pet images, the main, pilot and robustness episodes and the Psych-101 episodes deterministically on a
# fresh clone and verify sha256 against vtrust/jobs/checksums.json. The two post-review episode sets
# (data/episodes_balanced_v1, data/episodes_online_v1) are committed and not regenerated or checked here; their
# generators are vtrust.episodes.generate_balanced and vtrust.episodes.generate_online (each protocol.json
# records its seed and sha256).
# Usage (from anywhere): bash vtrust/jobs/setup_data.sh   [PY=/path/to/python]
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
echo "[1/6] Oxford-IIIT Pet: official download (MD5-checked), seeded selection, letterbox 224/448"
$PY -m vtrust.episodes.prepare_pet_data --cache .cache/datasets/oxford-iiit-pet --output data/natural_images_v1 > /dev/null
echo "[2/6] Main-task episodes v3 (canonical: dev 16 + held-out 48, with twins, scenarios)"
$PY -m vtrust.episodes.generate_episodes --out data/episodes_v3
echo "[3/6] Pilot episodes v1 (pilot data; not used by the paper analyses)"
$PY -m vtrust.episodes.generate_episodes --legacy-v1 --out data/episodes_v1
echo "[4/6] Robustness episodes v3 (IID correctness, irregular dwells drawn from 6-16)"
$PY -m vtrust.episodes.generate_robust data/episodes_robust_v3
echo "[5/6] Psych-101 xiong2023: pinned download (sha256-checked) + build"
$PY -I vtrust/psych101/fetch_xiong.py
$PY -I vtrust/psych101/build_xiong.py > /dev/null
echo "[6/6] Verify checksums"
$PY - <<'EOF'
import hashlib, json, sys
ref = json.load(open('vtrust/jobs/checksums.json'))
bad = 0
for path, want in ref.items():
    got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    bad += got != want
    print(('OK   ' if got == want else 'FAIL ') + path)
miss = 0
for d in ("episodes_v1", "episodes_v3"):
    idx = json.load(open(f'data/{d}/image_index.json'))
    for r in idx.values():
        for k in ('224', '448'):
            if hashlib.sha256(open(r['path' + k], 'rb').read()).hexdigest() != r['sha' + k]:
                miss += 1
print(f'pet image hash mismatches: {miss}')
sys.exit(1 if bad or miss else 0)
EOF
echo "Data ready and identical to the reference machine."
