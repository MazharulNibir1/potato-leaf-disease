"""Convert the trained DenseNet121 to ONNX for the demo page, and check both give the same answer.

The image scaling DenseNet expects is built into the ONNX model, so the page passes raw 0-255 pixels.

    python scripts/export_onnx.py results/densenet121.keras docs/models/densenet121.onnx
"""
import os
import sys

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import numpy as np
import onnx
import onnxruntime
import tensorflow as tf
import tf2onnx

tf.config.set_visible_devices([], "GPU")
weights, target = sys.argv[1:3]
model = keras.models.load_model(weights, compile=False)
signature = [tf.TensorSpec([1, 224, 224, 3], tf.float32, name="image")]
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
run = tf.function(lambda image: {"probs": model((image / 255 - mean) / std, training=False)}, input_signature=signature)
graph, _ = tf2onnx.convert.from_function(run, input_signature=signature, opset=17)
onnx.save(graph, target)

session = onnxruntime.InferenceSession(target)
image = np.random.default_rng(0).uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
expected = model.predict(keras.applications.densenet.preprocess_input(image.copy()), verbose=0)
gap = np.abs(session.run(["probs"], {"image": image})[0] - expected).max()
assert gap < 1e-4, gap
print(f"wrote {target}, largest difference from Keras {gap:.1e}")
