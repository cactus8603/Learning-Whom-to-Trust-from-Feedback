#!/usr/bin/env python3
"""Download Oxford-IIIT Pet, draw the seeded breed-balanced image selection and letterbox it to 224 and 448 px.

Outputs: data/natural_images_v1/{dev128,heldout256}.jsonl (64 + 64 images from trainval, 128 + 128 from test) and the
letterboxed PNGs under the cache directory. Decode failures and exact or pixel duplicates are skipped.
Usage: python -m vtrust.episodes.prepare_pet_data [--cache DIR] [--output DIR]
"""
import argparse
import collections
import hashlib
import json
import random
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

SEED = 20261111
BASE = 'https://www.robots.ox.ac.uk/~vgg/data/pets/data/'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default='.cache/datasets/oxford-iiit-pet')
    p.add_argument('--output', default='data/natural_images_v1')
    a = p.parse_args()
    cache, out = Path(a.cache), Path(a.output)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, folder in (('images.tar.gz', 'images'), ('annotations.tar.gz', 'annotations')):
        archive = cache / name
        if not archive.exists():
            urllib.request.urlretrieve(BASE + name, archive)
        if not (cache / folder).exists():
            with tarfile.open(archive, 'r:gz') as tar:
                tar.extractall(cache, filter='data')

    rng = random.Random(SEED)
    seen_bytes, seen_pixels = {}, {}
    for split, official, n in [('dev128', 'trainval', 64), ('heldout256', 'test', 128)]:
        breeds = collections.defaultdict(list)
        for line in (cache / 'annotations' / f'{official}.txt').read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            name, breed, species, species_breed = line.split()
            breeds[(int(species), int(breed))].append((name, int(species_breed)))
        rows = []
        for species in [1, 2]:
            keys = sorted(k for k in breeds if k[0] == species)
            rng.shuffle(keys)
            queues = {k: sorted(breeds[k]) for k in keys}
            for q in queues.values():
                rng.shuffle(q)
            needed = {k: n // len(keys) + (i < n % len(keys)) for i, k in enumerate(keys)}
            for key in keys:
                accepted = 0
                while accepted < needed[key]:
                    name, species_breed = queues[key].pop()
                    source = cache / 'images' / f'{name}.jpg'
                    try:
                        with Image.open(source) as im:
                            im.load()
                            rgb = im.convert('RGB')
                            width, height = rgb.size
                            pixel_sha = hashlib.sha256(f'{width}x{height}:RGB:'.encode() + rgb.tobytes()).hexdigest()
                    except Exception:
                        continue
                    sha = digest(source)
                    if sha in seen_bytes or pixel_sha in seen_pixels:   # duplicate image
                        continue
                    seen_bytes[sha] = name
                    seen_pixels[pixel_sha] = name
                    generated = {}
                    for size in [224, 448]:
                        dest = cache / f'letterbox{size}' / f'{name}.png'
                        dest.parent.mkdir(exist_ok=True)
                        canvas = ImageOps.pad(rgb, (size, size), method=Image.Resampling.LANCZOS,
                                              color=(127, 127, 127), centering=(.5, .5))
                        canvas.save(dest)
                        generated[str(size)] = {'path': str(dest), 'sha256': digest(dest)}
                    rows.append({'id': name, 'split': split, 'official_split': official,
                                 'label': 'cat' if species == 1 else 'dog', 'species_id': species,
                                 'breed_id': key[1], 'species_breed_id': species_breed,
                                 'breed': name.rsplit('_', 1)[0], 'original_path': str(source),
                                 'original_sha256': sha, 'rgb_pixel_sha256': pixel_sha,
                                 'original_width': width, 'original_height': height, 'images': generated})
                    accepted += 1
        rows.sort(key=lambda r: r['id'])
        (out / f'{split}.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
        print(split, len(rows))


if __name__ == '__main__':
    main()
