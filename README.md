# CIFAR-10 Image Classification with a CNN in PyTorch

A convolutional neural network built from scratch in PyTorch to classify CIFAR-10 images into 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

**Final result: 78.8% accuracy on the hold-out test set after only 10 epochs of training.**

## Files

| File | Description |
| --- | --- |
| `CIFAR10_CNN_PyTorch.ipynb` | Full code: data loading, model, training, experiments and evaluation |
| `CIFAR10_Test_Predictions.csv` | The final model's predictions for the 4,000 test images (`image_id`, `predicted_class`) |
| `CIFAR10_Project_Plan.pdf` | Project plan written before development |
| `CIFAR10_Project_Report.pdf` | Report on the architecture, experiments and results |

## Data

- **Train:** the 50,000 official CIFAR-10 training images
- **Dev:** 6,000 images from the official test set, used to compare settings
- **Test:** the remaining 4,000 images, used once for the final evaluation

The dev/test split is stratified (600 dev and 400 test per class) with a fixed `random_state`, so it is the same on every run.

**Preprocessing:** pixels are scaled to 0–1, and a random half of each training batch is flipped left to right as data augmentation.

## Model

Three convolutional blocks, each **3×3 conv → batch norm → 2×2 max-pool → ReLU**, with 32, 64 and 128 filters (32×32 → 16×16 → 8×8 → 4×4). The 2,048 resulting features go through dropout and a linear layer that outputs 10 class scores. Training uses cross-entropy loss.

## Experiments

The baseline (3 conv layers, Adam, learning rate 0.001, batch size 64, dropout 0.5, 10 epochs) was compared against runs that each change one setting. Dev accuracy is averaged over the last 3 epochs.

| Run | Dev accuracy (%) |
| --- | --- |
| Baseline | 77.2 |
| 2 conv layers | 71.6 |
| SGD optimiser | 71.8 |
| Learning rate 0.01 | 71.2 |
| Batch size 128 | 76.2 |
| **Dropout 0.25 (final model)** | **77.7** |

Removing a layer, switching to SGD or raising the learning rate clearly hurt. Batch size and dropout made little difference.

## Results (final model)

| Set | Accuracy |
| --- | --- |
| Train | 81.8% |
| Dev | 77.8% |
| Test | 78.8% |

All accuracy curves were still rising at epoch 10, so training for more epochs would likely improve accuracy further.

Vehicles were classified best (automobile F1 0.90). Similar animals were the hardest, and the most common error was dogs predicted as cats.

## How to run

1. Open `CIFAR10_CNN_PyTorch.ipynb` in Google Colab.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. CIFAR-10 downloads automatically. Training all the experiments takes about 20–30 minutes.

Results vary by about 1–2% between runs because of random weight initialisation and shuffling.

**Built with:** Python, PyTorch, torchvision, scikit-learn, pandas, matplotlib
