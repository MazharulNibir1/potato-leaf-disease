"""Score a saved model on the whole test folder, as the notebooks prepared the images.

    python scripts/evaluate.py densenet121 models/Dense_net_1.h5 --data Dataset

Only inference: nothing is trained. The notebooks computed precision, recall and F1 on a single
batch of 32 images; here they cover all 1,677.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from check_overlap import CLASSES, list_images


def load(name, path):
    if name != "vgg16":
        return tf.keras.models.load_model(path, compile=False)
    # Saving VGG16 crashed in the notebook after the dense layers were written. Its backbone was
    # frozen at the ImageNet weights, so those plus the saved dense layers are the trained model.
    layers = tf.keras.layers
    backbone = tf.keras.applications.VGG16(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    dense = [layers.Dense(256, "relu"), layers.Dense(256, "relu"), layers.Dense(3, "softmax")]
    model = tf.keras.Sequential([backbone, layers.Flatten(), *dense])
    model.build((None, 224, 224, 3))
    with h5py.File(path) as f:
        for layer, key in zip(dense, ("dense", "dense_1", "dense_2")):
            group = f["model_weights"][key]
            layer.set_weights([group["kernel"][()], group["bias"][()]])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["vgg16", "resnet50", "densenet121"])
    parser.add_argument("weights")
    parser.add_argument("--data", default="Dataset")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    model = load(args.name, args.weights)
    test = list_images(f"{args.data}/test")
    scale = 1 / 255 if args.name == "resnet50" else 1  # only the ResNet notebook rescaled
    run = tf.function(lambda x: model(x, training=False))
    predicted = []
    for i in range(0, len(test), 32):
        batch = [np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.NEAREST), np.float32) * scale
                 for p, _ in test[i:i + 32]]
        predicted.append(run(tf.constant(np.stack(batch), tf.float32)).numpy())
    predicted = np.concatenate(predicted).argmax(1)
    truth = np.array([label for _, label in test])

    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="macro")
    result = {"model": args.name, "images": len(test), "accuracy": accuracy_score(truth, predicted),
              "macro_precision": precision, "macro_recall": recall, "macro_f1": f1, "classes": CLASSES,
              "confusion_matrix_rows_true": confusion_matrix(truth, predicted).tolist()}
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
