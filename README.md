**CSE299 Junior Design project**, North South University, spring 2024<br>
**Supervisor:** Dr. Mohammad Shifat-E-Rabbi<br>
**Group members:** Mahtab Newaz, Ramisa Lamya, Md. Mazharul Islam Nibir

# Potato leaf disease classification

Three ImageNet-pretrained networks, VGG16, ResNet50 and DenseNet121, compared on telling **early blight, late blight and healthy** potato leaves apart. The trained DenseNet121 runs in your web browser, with no server and no upload.

**[Open the live demo](https://mazharulnibir1.github.io/potato-leaf-disease/)** · by [Md. Mazharul Islam Nibir](https://personalportfoliowebsite-iota.vercel.app/)

[![The demo page: six sample leaves, the chosen leaf and the model's three class probabilities](docs/samples/demo.jpg)](https://mazharulnibir1.github.io/potato-leaf-disease/)

The models were retrained in 2026 on a new split, and the results below are from those runs.

## Results

| Model | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|
| DenseNet121 *(demo model)* | 7.56 M | **98.8 ± 0.3%** | 0.977 ± 0.006 |
| ResNet50 | 23.89 M | **98.8 ± 0.5%** | 0.972 ± 0.012 |
| VGG16 | 21.20 M | 96.8 ± 0.8% | 0.937 ± 0.011 |

323 test photos, mean ± sd over three training runs ([results/results.json](results/results.json)).

- **DenseNet121 and ResNet50 score the same**, and DenseNet121 does it with a third of the parameters.
- **VGG16 is about two points behind**, mostly because it calls some late blight leaves healthy.

## Method

- **Data:** the potato leaves of [PlantVillage](https://arxiv.org/abs/1511.08060): early blight, late blight and healthy, single leaves on a plain background. The images are not in this repository, apart from the six on the demo page.
- **Split:** by original photo, 70 / 15 / 15: 1,506 training, 323 validation and 323 test photos ([results/split.csv](results/split.csv)). All versions of a photo stay on one side. Only training uses augmented copies, 4,294 images in all; validation and test hold one image per photo.
- **Models:** the ImageNet backbone is frozen and only a new classifier is trained. VGG16: two dense layers of 256 units. DenseNet121: global average pooling and one dense layer of 512. ResNet50: a single softmax layer. Each gets the input scaling its pretrained weights expect.
- **Training:** 10 epochs, Adam at 0.001, cross-entropy, batch size 32, 224 × 224 images, on one NVIDIA A100. The saved model of each type is the run with the lowest validation loss.
- **Demo:** DenseNet121 converted to ONNX and run with ONNX Runtime Web on the CPU. The converted model agrees with Keras on all 323 test photos. In Chrome the page gives the same class on 321 of them; browsers decode JPEG files slightly differently, which tips two borderline leaves.

## Limitations

- **Laboratory-style photos only.** Nothing was tested on field photos, which will be harder.
- **Only 23 healthy test photos,** so one mistake moves that class by 4 points.
- **The split is by photo, not by plant.** PlantVillage may hold several photos of one plant, and these are not grouped.
- **Three classes only.** Any other disease or object still gets one of the three answers.

## Reproduce

Python 3.11. Put the images in `Dataset/train` and `Dataset/test`, one folder per class; the script pools both folders and makes its own split.

```bash
pip install -r requirements.txt
python scripts/train.py --data Dataset --out results
python scripts/export_onnx.py results/densenet121.keras docs/models/densenet121.onnx
python -m http.server -d docs 8123        # the demo at http://127.0.0.1:8123
```

The trained models are in the [release](https://github.com/MazharulNibir1/potato-leaf-disease/releases/tag/v2.0).

## Repository

| Path | Contents |
|---|---|
| [scripts/](scripts/) | Split, training and evaluation, ONNX export, browser check |
| [results/](results/) | Scores, training curves and confusion matrices of every run, and the split |
| [docs/](docs/) | The demo page |
| [notebooks/](notebooks/) | The original 2024 notebooks, outputs cleared. They used an earlier train/test split, so their scores are not comparable with the table above |

## Team

Mahtab Newaz, Ramisa Lamya and Md. Mazharul Islam Nibir (CSE299, Section 18, Group 2), supervised by Dr. Mohammad Shifat-E-Rabbi. The 2026 scripts, retraining and demo page are by Nibir.

## Licences and credits

- **Code:** MIT ([LICENSE](LICENSE)).
- **Leaf photos:** PlantVillage. D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics", [arXiv:1511.08060](https://arxiv.org/abs/1511.08060). They are not covered by the MIT licence.
- **Libraries:** [Keras](https://keras.io), [PyTorch](https://pytorch.org), [ONNX Runtime Web](https://onnxruntime.ai) (MIT), Albert Sans (SIL OFL).

Also by the creator: [brain tumour segmentation in the browser](https://github.com/MazharulNibir1/brats-seg) and [tissue classification from hyperspectral images](https://github.com/MazharulNibir1/realtime-hsi-tissue-segmentation).
