"""Convert the trained DenseNet121 to ONNX for the demo page, and check both give the same answer.

    python scripts/export_onnx.py models/Dense_net_1.h5 docs/models/densenet121.onnx
"""
import sys

import numpy as np
import onnx
import onnxruntime
import tensorflow as tf
import tf2onnx

weights, target = sys.argv[1:3]
model = tf.keras.models.load_model(weights, compile=False)
signature = [tf.TensorSpec([1, 224, 224, 3], tf.float32, name="image")]
run = tf.function(lambda image: {"probs": model(image, training=False)}, input_signature=signature)
graph, _ = tf2onnx.convert.from_function(run, input_signature=signature, opset=17)
onnx.save(graph, target)

session = onnxruntime.InferenceSession(target)
image = np.random.default_rng(0).uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
gap = np.abs(session.run(["probs"], {"image": image})[0] - model(image, training=False).numpy()).max()
assert gap < 1e-4, gap
print(f"wrote {target}, largest difference from Keras {gap:.1e}")
