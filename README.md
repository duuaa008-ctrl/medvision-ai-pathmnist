# MedVision AI

A small convolutional neural network for classifying PathMNIST histology patches. The notebook contains the training and evaluation workflow, smoke tests, and visual diagnostics.

## Real PathMNIST run

- Runtime: Google Colab T4 GPU
- Training: 20 epochs at 28 × 28 pixels
- Held-out test images: 7,180
- Test accuracy: 0.836
- Macro F1: 0.791
- Cancer-associated stroma: recall 0.551, F1 0.485
- Smooth muscle was also challenging, with F1 0.450

Figures and the full per-class report are in the results folder.

research and learning project, not a diagnostic tool