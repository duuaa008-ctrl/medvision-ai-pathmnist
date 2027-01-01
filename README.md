# MedVision AI — PathMNIST Histology Classification

An educational deep-learning project that trains a convolutional neural network (CNN) to classify 28×28 colorectal histology image patches from the public PathMNIST benchmark.

> **Research and learning project only. Not a medical device.** Predictions and Grad-CAM visualizations are not diagnoses, clinical explanations, or treatment recommendations.

## Project highlights

- CNN implemented with TensorFlow/Keras.
- PathMNIST data loading and a reproducible training/evaluation workflow.
- Per-class precision, recall and F1, confusion matrix, training curves, error examples and Grad-CAM visualizations.
- Synthetic-data smoke tests that do not require downloading the medical dataset.

## Results

Both runs use 20 epochs at 28 x 28 resolution. The test images come from a different clinical centre than the training images.

| Metric (test set, 7,180 images) | Run A: flips only | Run B: flips + rotation + colour jitter + class weights |
|---|---|---|
| Accuracy | 0.868 | 0.836 |
| Macro F1 | 0.829 | 0.791 |
| Stroma recall | 0.359 | 0.551 |
| Stroma precision | 0.770 | 0.433 |
| Smooth muscle recall | 0.938 | 0.355 |

Class weights and colour augmentation raised recall for the hard stroma class, but precision fell by about as much, and smooth muscle recall dropped sharply. Overall accuracy and macro F1 went down, so Run B is worse overall. Run A came from an earlier version of the notebook. Run B is the code in this repository.

## Dataset and limitations

PathMNIST is licensed CC BY 4.0. Please cite: Yang et al., "MedMNIST v2", Scientific Data 10, 41 (2023); and Kather et al., PLOS Medicine 16(1): e1002730 (2019).

PathMNIST is part of the [MedMNIST collection](https://medmnist.com/). Read the dataset paper, documentation and applicable terms before reuse. Dataset benchmark performance does not establish clinical validity or generalization to real-world patient care. Grad-CAM highlights model activations and should not be interpreted as a causal or clinically validated explanation.

## License

The source code in this repository is released under the MIT License. Dataset assets remain subject to their own terms.
