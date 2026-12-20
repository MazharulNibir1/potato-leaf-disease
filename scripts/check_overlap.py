"""Find test images that also appear in the training folder, altered copies included.

Every image is shrunk to 16 x 16. Each test image is compared with every training image in its
eight rotations and mirror images, and the closest one is compared again at 64 x 64. Copies with
shifted colours or other angles escape that, so photos are also matched by the PlantVillage photo ID
that starts their file name. Some training files were renamed to "image (N).JPG"; each is identical
to a file that kept its name, which gives its ID back.

    python scripts/check_overlap.py --data Dataset
"""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["Early blight", "Healthy", "Late blight"]  # alphabetical folder order, as Keras reads it
SAME_IMAGE_RMS = 3.0  # on the 0-255 scale, at 64 x 64


def list_images(root):
    """(path, class index) for every image, in Keras' order."""
    folders = sorted(p for p in Path(root).iterdir() if p.is_dir())
    return [(f, i) for i, d in enumerate(folders) for f in sorted(d.iterdir()) if f.suffix.lower() == ".jpg"]


def shrink(path, size):
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BOX), np.float32)


def turn(images, k, mirror):
    """Rotate by k quarter turns, then mirror; works on one image or a stack."""
    images = np.rot90(images, k, axes=(-3, -2))
    return images[..., ::-1, :] if mirror else images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="Dataset")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    train, test = list_images(f"{args.data}/train"), list_images(f"{args.data}/test")
    digest = lambda path: hashlib.md5(path.read_bytes()).hexdigest()
    photo_id = lambda path: (re.match(r"[0-9a-f-]{36}", path.name) or [None])[0]
    train_digests = {digest(p) for p, _ in train}
    ids = defaultdict(set)
    for path, _ in train + test:
        if photo_id(path):
            ids[digest(path)].add(photo_id(path))
    train_ids = set().union(*(ids[d] for d in train_digests))

    a = np.stack([shrink(p, 16) for p, _ in train]).reshape(len(train), -1)
    b = np.stack([shrink(p, 16) for p, _ in test])
    best = np.full(len(test), np.inf)
    match = [None] * len(test)
    for k in range(4):
        for mirror in (False, True):
            t = turn(b, k, mirror).reshape(len(test), -1)
            d = (t**2).sum(1)[:, None] + (a**2).sum(1) - 2 * t @ a.T
            nearest = d.argmin(1)
            for i, j in enumerate(nearest):
                if d[i, j] < best[i]:
                    best[i], match[i] = d[i, j], (j, k, mirror)

    rows = []
    for (path, label), (j, k, mirror) in zip(test, match):
        rms = float(np.sqrt(((turn(shrink(path, 64), k, mirror) - shrink(train[j][0], 64)) ** 2).mean()))
        kind = "identical file" if digest(path) in train_digests else "turned copy" if rms < SAME_IMAGE_RMS \
            else "other version" if photo_id(path) in train_ids else "none"
        rows.append([f"{path.parent.name}/{path.name}", CLASSES[label], kind, round(rms, 2),
                     f"{train[j][0].parent.name}/{train[j][0].name}", CLASSES[train[j][1]]])

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / "overlap.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_image", "class", "in_training", "rms_64", "closest_training_image", "its_class"])
        writer.writerows(rows)
    summary = {c: {kind: sum(r[1] == c and r[2] == kind for r in rows)
                   for kind in ("identical file", "turned copy", "other version", "none")} for c in CLASSES}
    (out / "overlap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
