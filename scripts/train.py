"""Retrain the three classifiers on a split with no photo on both sides.

    python scripts/train.py --data Dataset --out results

All versions of one photo (same file, or same PlantVillage photo ID) form a group, and each group goes
to one side only. Training keeps the augmented versions; validation and test keep one image per photo,
the unaltered one where it exists. The pretrained backbones are frozen, so their features are computed
once and only the new layers are trained on them, which gives the same model as training end to end.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")  # the pod already has PyTorch
import keras as K
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

L = K.layers
CLASSES = ["Early blight", "Healthy", "Late blight"]
APPS = {"vgg16": (K.applications.VGG16, K.applications.vgg16),
        "resnet50": (K.applications.ResNet50, K.applications.resnet50),
        "densenet121": (K.applications.DenseNet121, K.applications.densenet)}
SHARES = {"test": 0.15, "val": 0.15}


def make_split(root, seed):
    """[(path, class, photo, side)] with duplicates removed."""
    by_hash, label = defaultdict(list), {}
    for side in ("train", "test"):
        folders = sorted(p for p in (Path(root) / side).iterdir() if p.is_dir() and not p.name.startswith("."))
        assert len(folders) == 3, f"expected 3 class folders in {root}/{side}, found {[f.name for f in folders]}"
        for c, folder in enumerate(folders):
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() == ".jpg" and not path.name.startswith("."):
                    digest = hashlib.md5(path.read_bytes()).hexdigest()
                    assert label.setdefault(digest, c) == c, f"two labels for {path}"
                    by_hash[digest].append(path)
    photos = defaultdict(list)
    for digest, paths in by_hash.items():
        ids = sorted({m[0] for p in paths if (m := re.match(r"[0-9a-f-]{36}", p.name))})
        assert len(ids) <= 1, f"one file, two photo IDs: {paths}"
        named = [p for p in paths if re.match(r"[0-9a-f-]{36}", p.name)] or paths
        photos[label[digest], ids[0] if ids else digest].append(min(named, key=lambda p: (len(p.name), str(p))))
    rows, rng = [], np.random.default_rng(seed)
    for c in range(3):
        keys = sorted(k for k in photos if k[0] == c)
        keys = [keys[i] for i in rng.permutation(len(keys))]
        n_test, n_val = round(len(keys) * SHARES["test"]), round(len(keys) * SHARES["val"])
        for i, key in enumerate(keys):
            side = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            files = sorted(photos[key], key=lambda p: (len(p.name), p.name))  # the unaltered name is shortest
            rows += [(p, c, key[1], side) for p in (files if side == "train" else files[:1])]
    sides = defaultdict(set)
    for _, _, photo, side in rows:
        sides[photo].add(side)
    assert all(len(s) == 1 for s in sides.values()), "a photo is on two sides"
    return rows


def check_pixels(rows):
    """Count val/test images that match a training image in any quarter turn or mirror image."""
    small = np.stack([np.asarray(Image.open(p).convert("RGB").resize((16, 16), Image.BOX), np.float32) for p, *_ in rows])
    train = np.array([r[3] == "train" for r in rows])
    a, b, best = small[train].reshape(train.sum(), -1), small[~train], np.inf
    for k in range(4):
        for flip in (1, -1):
            t = np.rot90(b, k, (1, 2))[:, :, ::flip].reshape(len(b), -1)
            best = np.minimum(best, ((t**2).sum(1)[:, None] + (a**2).sum(1) - 2 * t @ a.T).min(1))
    return int((np.sqrt(np.maximum(best, 0) / a.shape[1]) < 1).sum())


def images(rows, batch=64):
    for i in range(0, len(rows), batch):
        yield np.stack([np.asarray(Image.open(r[0]).convert("RGB").resize((224, 224), Image.NEAREST), np.float32)
                        for r in rows[i:i + batch]])


def head(name):
    """The new layers of the 2024 notebooks; the softmax is added after training.

    Under PyTorch, Keras clips the loss of a softmax output, so a confident mistake gives no gradient
    and training can stop on one class. Training on the raw scores avoids that.
    """
    if name == "vgg16":
        return [L.Flatten(), L.Dense(256, "relu"), L.Dense(256, "relu"), L.Dense(3)]
    if name == "resnet50":
        return [L.Flatten(), L.Dense(3)]
    return [L.GlobalAveragePooling2D(), L.Dense(512, "relu"), L.Dense(3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="Dataset")
    parser.add_argument("--out", default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--models", nargs="+", choices=list(APPS), default=list(APPS))
    parser.add_argument("--limit", type=int, help="use only this many images per side, to try the script")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)

    rows = make_split(args.data, seed=0)
    overlap = check_pixels(rows)
    print("validation/test images with a pixel match in training:", overlap, flush=True)
    assert overlap == 0, "the split is not clean"
    with open(out / "split.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class", "photo", "side"])
        writer.writerows([p.relative_to(args.data), CLASSES[c], photo, side] for p, c, photo, side in rows)
    sides = {s: [r for r in rows if r[3] == s] for s in ("train", "val", "test")}
    counts = {s: np.bincount([r[1] for r in rs], minlength=3).tolist() for s, rs in sides.items()}
    print("images per class:", counts, flush=True)
    if args.limit:
        sides = {s: [rs[i] for i in np.random.default_rng(0).permutation(len(rs))[:args.limit]] for s, rs in sides.items()}
    y = {s: np.array([r[1] for r in rs]) for s, rs in sides.items()}

    report = {"classes": CLASSES, "images": counts, "epochs": args.epochs, "limit": args.limit,
              "torch": torch.__version__, "keras": K.__version__, "backend": K.backend.backend(), "models": {}}
    for name in args.models:
        build, module = APPS[name]
        start = time.time()
        K.utils.clear_session()
        backbone = build(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
        backbone.trainable = False
        x = {s: np.concatenate([backbone.predict_on_batch(module.preprocess_input(b)) for b in images(rs)])
             for s, rs in sides.items()}
        print(f"{name}: features in {time.time() - start:.0f} s", flush=True)
        runs, best = [], None
        for seed in range(args.seeds):
            K.utils.set_random_seed(seed)
            top = K.Sequential([K.Input(backbone.output_shape[1:]), *head(name)])
            top.compile(K.optimizers.Adam(1e-3), K.losses.SparseCategoricalCrossentropy(from_logits=True),
                        metrics=["accuracy"])
            history = top.fit(x["train"], y["train"], validation_data=(x["val"], y["val"]),
                              epochs=args.epochs, batch_size=32, verbose=0).history
            top = K.Sequential([*top.layers, L.Softmax()])
            probs = top.predict(x["test"], batch_size=64, verbose=0)
            guess = probs.argmax(1)
            runs.append({"seed": seed, "val_accuracy": history["val_accuracy"][-1], "val_loss": history["val_loss"][-1],
                         "test_accuracy": float((guess == y["test"]).mean()),
                         "test_macro_f1": float(f1_score(y["test"], guess, average="macro")),
                         "confusion_matrix_rows_true": confusion_matrix(y["test"], guess, labels=[0, 1, 2]).tolist(),
                         "history": history})
            print(f"{name} seed {seed}: val {runs[-1]['val_accuracy']:.4f} test {runs[-1]['test_accuracy']:.4f} "
                  f"macro F1 {runs[-1]['test_macro_f1']:.4f}", flush=True)
            if best is None or runs[-1]["val_loss"] < best[0]:  # chosen on validation, never on test
                best = (runs[-1]["val_loss"], seed, top, probs)
        _, seed, top, probs = best
        inputs = K.Input((224, 224, 3))
        model = K.Model(inputs, top(backbone(inputs, training=False)))
        first = next(images(sides["test"]))  # the joined model must answer like the one just scored
        gap = float(np.abs(model.predict(module.preprocess_input(first), verbose=0) - probs[:len(first)]).max())
        assert gap < 1e-2, gap
        model.save(out / f"{name}.keras")
        np.save(out / f"{name}_test_probs.npy", probs)
        report["models"][name] = {"saved_seed": seed, "parameters": model.count_params(), "runs": runs}
        (out / "results.json").write_text(json.dumps(report, indent=1) + "\n")
    print("\nfinished; mean test accuracy over seeds:")
    for name, m in report["models"].items():
        scores = [r["test_accuracy"] for r in m["runs"]]
        print(f"  {name:12} {np.mean(scores):.4f} (from {min(scores):.4f} to {max(scores):.4f})")


if __name__ == "__main__":
    main()
