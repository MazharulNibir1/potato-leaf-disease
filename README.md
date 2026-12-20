# Potato leaf disease classification

Three ImageNet-pretrained networks, VGG16, ResNet50 and DenseNet121, compared on telling **early blight, late blight and healthy** potato leaves apart. The trained DenseNet121 runs in your web browser, with no server and no upload.

**[Open the live demo](https://mazharulnibir1.github.io/potato-leaf-disease/)** · by [Md. Mazharul Islam Nibir](https://personalportfoliowebsite-iota.vercel.app/)

[![The demo page: six sample leaves, the chosen leaf and the model's three class probabilities](docs/samples/demo.jpg)](https://mazharulnibir1.github.io/potato-leaf-disease/)

A group project for CSE299 Junior Design at North South University, spring 2024 ([team](#team)). In 2026 I returned to it, checked the test set, and found that the original scores cannot be trusted as a measure of performance on new leaves. Both are reported below.

## Results

| Model | Parameters | Test accuracy | Macro F1 | Test accuracy across repeated runs |
|---|---|---|---|---|
| VGG16 | 21.20 M | 97.7% | 0.976 | 95.4%, 97.7% |
| DenseNet121 *(demo model)* | 7.56 M | 97.2% | 0.970 | 97.2%, 97.1%, 95.8% |
| ResNet50 | 23.89 M | 71.2% | 0.690 | 71.6%, 71.2%, 78.6% |

1,677 test images, the saved weights of one run per model ([results/](results/)). The runs are in [notebooks/](notebooks/).

### The test set was not independent

**All 1,677 test images are versions of photos that are also in the training folder.** The dataset had been enlarged with rotated, mirrored and recoloured copies before it was split into training and test.

| Test class | Identical file | Turned or mirrored copy | Other version of the same photo | Not in training |
|---|---|---|---|---|
| Early blight | 314 | 326 | 0 | 0 |
| Healthy | 34 | 79 | 287 | 0 |
| Late blight | 265 | 372 | 0 | 0 |

So the accuracies above show how well the models recognise photos they have largely seen, not how they would do on new leaves. That cannot be recovered from this split. The fix is to split by original photo first, then augment only the training part, and retrain; that has not been done here. The check is [scripts/check_overlap.py](scripts/check_overlap.py), with one row per test image in [results/overlap.csv](results/overlap.csv).

## Method

- **Data:** 6,679 training and 1,677 test images in three classes. The file names are those of [PlantVillage](https://arxiv.org/abs/1511.08060): single leaves on a plain background. The images are not in this repository, apart from the few shown on the demo page.
- **Models:** the pretrained backbone is frozen and only a new classifier is trained. VGG16: two dense layers of 256 units. DenseNet121: global average pooling and one dense layer of 512. ResNet50: a single softmax layer.
- **Training:** Adam, cross-entropy, batch size 32, 224 × 224 images, on a MacBook Pro M3 Pro. ResNet50 also had shear, zoom and horizontal flips.
- **Demo:** DenseNet121 converted to ONNX and run with ONNX Runtime Web on the CPU. The page repeats Keras' image preparation.

## Limitations

- **Test scores are inflated** by the overlap above.
- **The comparison is not even.** None of the models got the input scaling its pretrained weights expect; ResNet50, the only one fed 0–1 pixels, scored far lower. That is a likely cause, not a tested one.
- **Five epochs, not ten.** The notebooks ask for ten, but the data loader ran out on every second one, so those epochs are empty.
- **No validation set was used** to choose settings. One ResNet50 run monitored the test set during training.
- **Laboratory-style photos only.** Nothing was tested on field photos.
- The precision, recall and F1 printed in the notebooks cover a single batch of 32 images. The figures above cover the whole test folder.

## Reproduce

Python 3.11. Put the images in `Dataset/train` and `Dataset/test`, one folder per class, and the weights from the [release](https://github.com/MazharulNibir1/potato-leaf-disease/releases/tag/v1.0) in `models/`.

```bash
pip install -r requirements.txt
python scripts/check_overlap.py
python scripts/evaluate.py vgg16 models/vgg_try.h5
python scripts/evaluate.py resnet50 models/Resnet50_new.h5
python scripts/evaluate.py densenet121 models/Dense_net_1.h5
python scripts/export_onnx.py models/Dense_net_1.h5 docs/models/densenet121.onnx
python -m http.server -d docs 8123        # the demo at http://127.0.0.1:8123
```

Saving VGG16 crashed in the notebook, so its file holds only the trained dense layers. `evaluate.py` adds the frozen ImageNet backbone back, and the result matches the notebook's accuracy.

## Repository

| Path | Contents |
|---|---|
| [notebooks/](notebooks/) | The final 2024 notebooks with their outputs; [earlier_runs/](notebooks/earlier_runs/) has the repeats. Only local paths and TensorFlow log lines were cleaned |
| [scripts/](scripts/) | Added in 2026: overlap check, full test set metrics, ONNX export, browser check |
| [results/](results/) | What the scripts wrote |
| [docs/](docs/) | The demo page |

## Team

Mahtab Newaz, Ramisa Lamya and Md. Mazharul Islam Nibir (CSE299, Section 18, Group 2), supervised by Dr. Mohammad Shifat-E-Rabbi. The 2026 scripts, metrics and demo page are by Nibir.

## Licences and credits

- **Code:** MIT ([LICENSE](LICENSE)).
- **Leaf photos:** PlantVillage. D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics", [arXiv:1511.08060](https://arxiv.org/abs/1511.08060). They are not covered by the MIT licence.
- **Libraries:** [TensorFlow and Keras](https://www.tensorflow.org), [ONNX Runtime Web](https://onnxruntime.ai) (MIT), Albert Sans (SIL OFL).

Also by the creator: [brain tumour segmentation in the browser](https://github.com/MazharulNibir1/brats-seg) and [tissue classification from hyperspectral images](https://github.com/MazharulNibir1/realtime-hsi-tissue-segmentation).
