# Off-road Semantic Segmentation with DeepLabV3

Pixel-level semantic segmentation of images captured by a vehicle driving on rural trails, designed to run under tight GPU-memory and inference-time constraints.

Developed for the **Machine Learning** course, MSc in Computer Engineering, University of Salerno (A.Y. 2024-2025).

## Task

Each pixel is classified into one of 8 classes: **sky, rough trail, smooth trail, traversable grass, high vegetation, non-traversable low vegetation, puddle, obstacle**.

Constraints:
- the provided dataset (931 images, 1024×544) could not be extended with external data
- less than 5 GB of GPU memory during training and less than 4 GB during testing
- evaluation on per-class mean IoU, GPU memory usage and frame rate

## Approach

- **Model:** DeepLabV3 with a MobileNetV3-Large backbone (ImageNet-pretrained) and a modified classifier head, chosen for a good accuracy / memory / speed trade-off
- **Preprocessing:** resize to 512×512, ImageNet normalization, RGB-mask to class-ID conversion
- **Targeted data augmentation:** offline horizontal flips and zoom-ins centered on puddles and obstacles, applied only to training images that contain these rare classes, to counter the strong class imbalance
- **Training:** Adam optimizer, Focal Loss to handle class imbalance, weight decay 1e-3, early stopping (patience 5, max 20 epochs)
- **Split:** 80/20 random train/validation split with a check of class distributions (see `results/`)

## Results

- Best **validation mIoU ≈ 0.54**, reached at epoch 8; that checkpoint was selected as the final model
- 512×512 inputs and the lightweight MobileNetV3 backbone were chosen to stay within the 5 GB / 4 GB GPU-memory limits

## Repository structure

```
offroad_segmentation.ipynb   # Full pipeline: data, augmentation, IoU metric, training, test
results/                     # Class distribution of full, training and validation sets
```

The notebook was written for Google Colab and reads the data from Google Drive. The dataset and the trained weights are not included in this repository.

**Note on evaluation:** the projects were scored with an official test loop provided by the course instructors, run on a private test set. That code cannot be shared publicly, so it has been removed from the notebook; a note in its place describes what it computed (per-class IoU for each test image).

## Team

Maurizio Iandolo · Candido Simone Savino
