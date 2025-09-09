# MNIST Machine Learning Project

This repository contains solutions and experiments for the MIT MicroMasters Machine Learning course, Unit 2. The project focuses on the MNIST dataset and explores a variety of machine learning methods for image classification, including both classical and deep learning approaches.

## Project Structure

- **part1/**: Classical machine learning models for MNIST digit classification.
  - Linear Regression (with closed-form solution)
  - Support Vector Machines (SVM)
  - Softmax Regression
  - Feature engineering and kernel methods
- **part2-mnist/**: Deep learning models for MNIST using PyTorch.
  - Fully Connected Neural Networks (FC)
  - Convolutional Neural Networks (CNN)
- **part2-nn/**: Neural network basics and custom implementations.
- **part2-twodigit/**: Multi-digit MNIST experiments (e.g., two-digit recognition) with MLP and CNN architectures.
- **Datasets/**: Contains the MNIST dataset and related files.
- **utils.py**: Utility functions for data loading, visualization, and preprocessing.

## Methods Used

### Classical Machine Learning
- **Linear Regression**: Implements closed-form solution with L2 regularization for digit classification.
- **Support Vector Machines (SVM)**: One-vs-rest and multiclass SVMs using scikit-learn.
- **Softmax Regression**: Multiclass logistic regression with temperature scaling.
- **Feature Engineering**: Polynomial and kernel features to improve model performance.

### Deep Learning
- **Fully Connected Neural Networks (FC)**: Implemented in PyTorch, trained on MNIST for digit classification.
- **Convolutional Neural Networks (CNN)**: PyTorch-based CNNs for improved image recognition accuracy.
- **Multi-digit Recognition**: Custom MLP and CNN models for recognizing two digits in a single image.

## How to Run

1. Install dependencies (see below).
2. Run scripts in the respective folders for each part (e.g., `python part1/main.py` for classical ML, or `python part2-mnist/nnet_fc.py` for deep learning).

## Dependencies
- Python 3.x
- numpy
- matplotlib
- scikit-learn
- torch
- tqdm

Install with:
```bash
pip install numpy matplotlib scikit-learn torch tqdm
```

## Credits
This project is part of the MIT MicroMasters in Statistics and Data Science, Machine Learning Unit.
