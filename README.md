# MedVision AI — PathMNIST Histology Classification

An educational deep-learning project that trains a convolutional neural network (CNN) to classify 28×28 colorectal histology image patches from the public PathMNIST benchmark.

> **Research and learning project only. Not a medical device.** Predictions and Grad-CAM visualizations are not diagnoses, clinical explanations, or treatment recommendations.

## Project highlights

- CNN implemented with TensorFlow/Keras.
- PathMNIST data loading and a reproducible training/evaluation workflow.
- Per-class precision, recall and F1, confusion matrix, training curves, error examples and Grad-CAM visualizations.
- Synthetic-data smoke tests that do not require downloading the medical dataset.

## Reported experiment

The repository's recorded run reports a Colab T4 GPU, 20 training epochs, 7,180 held-out test images, accuracy **0.836**, and macro F1 **0.791**. Cancer-associated stroma remains a challenging class (recall **0.551**, F1 **0.485**); smooth muscle F1 is **0.450**. These are the project's recorded metrics, not an independent replication or a claim of clinical performance.

See [results](results/) for the available metrics and figures.

## Quick start

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

To train using PathMNIST:

```bash
python -m medvision.train --help
```

The notebook is in [notebooks/MedVision_AI.ipynb](notebooks/MedVision_AI.ipynb) and can be opened in Google Colab.

## Repository layout

- `medvision/`: data, model, training, evaluation, prediction and Grad-CAM code.
- `notebooks/`: guided notebook workflow.
- `tests/`: lightweight smoke tests.
- `results/`: recorded metrics and visualizations.

## Dataset and limitations

PathMNIST is part of the [MedMNIST collection](https://medmnist.com/). Read the dataset paper, documentation and applicable terms before reuse. Dataset benchmark performance does not establish clinical validity or generalization to real-world patient care. Grad-CAM highlights model activations and should not be interpreted as a causal or clinically validated explanation.

## License

The source code in this repository is released under the MIT License. Dataset assets remain subject to their own terms.
