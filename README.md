# Offroad Segmentation Model Setup and Evaluation

This repository provides scripts to train and test a semantic segmentation model for identifying multiple offroad and urban classes (e.g., road, curb, obstacle, vegetation). The model leverages a **UNet architecture** with an **EfficientNet-B0 backbone** using the `segmentation-models-pytorch` library.

## 1. Environment & Dependency Requirements

Ensure you have a working Python 3.8+ environment. Running this project requires the following packages:
- `torch` & `torchvision`
- `numpy`
- `matplotlib`
- `Pillow` (PIL)
- `segmentation-models-pytorch`
- `albumentations`
- `torchmetrics`

**Installation Command**:
```bash
pip install torch torchvision numpy matplotlib Pillow segmentation-models-pytorch albumentations torchmetrics
```

*Note: For faster training, it is highly recommended to run this code on a machine with a CUDA-enabled GPU. `train.py` and `test.py` will automatically utilize the GPU if available.*

## 2. Dataset Preparation

### Training Data
- Place your dataset folder named `Offroad_Segmentation_Training_Dataset` in the root directory.
- `train.py` expects the directory structure to be:
  - `Offroad_Segmentation_Training_Dataset/train/Color_Images/`
  - `Offroad_Segmentation_Training_Dataset/train/Segmentation/`

### Testing Data
- `test.py` initially attempts to extract the test dataset from a specific path (e.g., `/content/drive/MyDrive/Offroad_Segmentation_testImages.zip` to `./Offroad_Test_Dataset`).
- If this file does not exist, it automatically falls back to utilizing subset indices from your training dataset folder.


## 3. Step-by-Step Instructions to Run and Test

### Training the Model
To start the training process from scratch:
```bash
python train.py
```
**What happens during training**:
1. The script automatically sets up the datasets and augmentation pipelines.
2. The PyTorch `DataLoader` splits the data into Training (70%), Validation (15%), and Test sets (15%).
3. The UNet model trains for 4 epochs (configurable in `main()`) using a `CombinedLoss` (CrossEntropy + DiceLoss).
4. Training metrics are calculated using `torchmetrics` (Accuracy, IoU, and F1-score).
5. At the end of training, the model weights are successfully saved to `unet_model.pth`.

### Testing and Evaluating the Model
To reproduce your final results using a trained model:
```bash
python test.py
```
**What happens during testing**:
1. `test.py` establishes the testing `DataLoader`.
2. It looks for `unet_model.pth` in your current directory, safely loading pre-trained weights if found.
3. It iterates over the testing distribution to compute global `Test Loss`, `IoU`, `F1`, and `Accuracy`.
4. It dynamically visualizes real-time predictions for the first evaluating batch.


## 4. Expected Outputs and Interpretation

### Terminal Output
Upon executing the testing script, the terminal will log evaluating metrics across your validation batches. You will see something similar to:
```
Test Loss: 1.8245 | IoU: 0.0008 | F1: 0.0016 | Acc: 0.0008
```
- **IoU (Intersection Over Union)**: Reflects the overlap between the predicted mask bounding box and the ground truth. Higher is better.
- **F1 Score**: Represents the harmonic mean of precision and recall. A robust marker for segmentation quality.
- **Acc (Micro-Accuracy)**: Ratio of globally correctly assigned pixels to the total amount of pixels in the evaluation subsets.

### Visual Output
During the `test.py` evaluation phase, a `matplotlib` pop-up window will appear displaying:
1. **Original Image**: The RGB testing image fed into the model.
2. **Ground Truth Mask**: The human-annotated segmentation baseline mapped to proper index colors.
3. **Predicted Mask**: The pixel-level classification generated directly by your model.

*Visually comparing the 'Ground Truth' and the 'Predicted Label' is the best way to interpret your model's real-world segmentation boundary mapping skills across specific edge limits.*
