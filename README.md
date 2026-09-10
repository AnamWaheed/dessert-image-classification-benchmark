# A Comparative Benchmark of Self-Supervised and Supervised Representation Learning for Fine-Grained Dessert Image Classification

I developed this project to compare supervised and self-supervised deep learning approaches for multi-class dessert image classification.

## Overview

I explored different approaches to visual representation learning by comparing:

- SimCLR with a ResNet-18 backbone
- Supervised ResNet-18
- DINOv2 with linear probing

I also analyzed the learned feature representations and model predictions using dimensionality reduction and Grad-CAM.

## What I Did

I prepared and modified a multi-class dessert image dataset and organized it into class-specific folders for image classification.

I implemented a stratified train-validation split to maintain the distribution of classes across the training and validation sets.

I then trained and evaluated multiple deep learning approaches to compare their representation quality and classification performance.

## Methods

### 1. SimCLR

I implemented SimCLR using a ResNet-18 backbone for self-supervised contrastive learning.

I generated multiple augmented views of each image and trained the model using the NT-Xent (InfoNCE) contrastive loss to learn meaningful visual representations.

After pretraining, I evaluated the learned representations using a linear classification probe.

### 2. Supervised ResNet-18

I trained a ResNet-18 model initialized with ImageNet pretrained weights for supervised dessert classification.

I replaced the original classification layer with a task-specific classification head and evaluated the model using standard classification metrics.

### 3. DINOv2

I used pretrained DINOv2 visual representations and evaluated their usefulness for dessert classification using a linear classification head.

This allowed me to compare pretrained self-supervised representations with both SimCLR and supervised ResNet representations.

## Additional Analysis

I performed additional experiments and visualizations to better understand the learned representations and model behavior:

- Stratified train-validation splitting
- Few-shot evaluation
- PCA dimensionality reduction
- t-SNE visualization of feature representations
- Grad-CAM for model interpretability
- Accuracy, precision, recall and F1-score evaluation

## Technologies

- Python
- PyTorch
- Torchvision
- timm
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset

I prepared and modified a multi-class dessert image dataset for this project.

I organized the images into class-specific folders compatible with the PyTorch `ImageFolder` format.

I used a stratified train-validation split to preserve class distribution during evaluation.

The dataset itself is not included in this repository.

## Project Structure

dessert-image-classification-benchmark/
│
├── README.md
└── Dessert_Image_Classification_Benchmark.ipynb
Running the Project

I developed the notebook to run in a GPU-enabled environment(Kaggle).

To reproduce the experiments:

Clone this repository.
Prepare the dataset in the required ImageFolder directory structure.
Update the dataset path in the notebook.
Install the required Python libraries.
Run the notebook sequentially.
Results

The notebook generates classification metrics, training curves, feature visualizations and Grad-CAM visualizations for analyzing the different approaches.

Detailed experimental results can be found in the notebook.

Author
Anam Waheed
