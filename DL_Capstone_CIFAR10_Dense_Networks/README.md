<p align="center">
  <img src="images/01_cifar10_samples.png" alt="CIFAR-10 sample images" width="100%">
</p>

<h1 align="center">CIFAR-10 Image Classification with Dense Neural Networks</h1>

<p align="center">
  <b>How far can a network that only uses Dense layers go on real images, and how do you tune it with evidence instead of guesswork?</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.x-FF6F00?logo=tensorflow&logoColor=white">
  <img src="https://img.shields.io/badge/Layers-Dense%20only-555555">
  <img src="https://img.shields.io/badge/Images-60%2C000-1565C0">
  <img src="https://img.shields.io/badge/Test%20accuracy-55.1%25-2E7D32">
  <img src="https://img.shields.io/badge/Gain%20over%20baseline-%2B9.3%20pts-2E7D32">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/kbkzarea/AI-Model-Building-Development-Bootcamp-Tuwaiq/blob/main/DL_Capstone_CIFAR10_Dense_Networks/CIFAR10_DL_Capstone_Kureym_Alzarea.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<p align="center">
  Deep Learning Capstone · Kureym Alzarea · AI Model Building &amp; Development Bootcamp, Tuwaiq Academy
</p>

---

## The challenge

CIFAR-10 has 60,000 colour images (32 × 32 pixels) in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

The rules of the capstone make it hard on purpose:

- **Dense layers only.** No CNN, no Conv2D, no pretrained models. Every image is flattened into 3,072 numbers.
- **One fixed split.** 40,000 train / 10,000 validation / 10,000 test, seed 42.
- **Every decision chosen on validation data.** The test set is used **once**, at the very end.
- **At least 50 epochs** for every comparison, and every epoch is shown.
- **Every choice must be justified** by learning curves and validation results, not by intuition.

So the goal is not the highest number. The goal is a model where every hyperparameter has a reason you can point to on a learning curve.

---

## Results at a glance

<p align="center">
  <img src="images/00_improvement_journey.png" alt="Accuracy at each step" width="100%">
</p>

| | Baseline | Final model |
|---|---|---|
| Architecture | 1 hidden layer (256) | 512 → 256 → 128 |
| Validation accuracy | 46.0% | **55.3%** |
| Validation loss | 1.558 | **1.282** |
| Learning-curve diagnosis | Underfitting | Good fit, overfitting under control |
| Test accuracy (used once) | | **55.1%** |

Validation (55.3%) and test (55.1%) are almost the same, so the tuning did not overfit the validation set.

---

## Method: diagnose first, tune second

Every step follows the same loop:

1. **Read the learning curve** (train vs validation loss and accuracy).
2. **Diagnose** the pattern using the learning-curve diagnostic guide (good fit, underfitting, overfitting, high learning rate, noisy curves, plateau, validation better than training).
3. **Change one thing at a time** and train a fresh model with new weights.
4. **Pick the winner on validation loss**, then move to the next decision.

All search values come from the course's hyperparameter starter values: learning rate on a log scale, batch sizes 16 to 128, dropout 0.2 / 0.3 / 0.5, L2 on a log scale, early stopping with patience instead of a fixed number of epochs.

---

## What the learning curves showed

### 1. Baseline: underfitting

<img src="images/02_baseline_curves.png" alt="Baseline learning curves" width="100%">

One hidden layer of 256 ReLU units, Adam at 0.001, batch 64, 50 epochs (the course starter values).
Train and validation loss move together and the gap is small (about 6%), so there is **no overfitting**. But both stay high: training accuracy is only 52% and validation 46%. The model cannot even fit the training data well.
**Diagnosis: underfitting / limited capacity.** Next step: add capacity.

### 2. More depth: more overfitting, earlier

<img src="images/03_depth_shallow_medium_deep.png" alt="Shallow, Medium and Deep learning curves" width="100%">

| Model | Layers | Parameters | Best validation loss | Overfitting starts | Final gap |
|---|---|---|---|---|---|
| Shallow | 512 | 1,578,506 | **1.490** | epoch 20 | 10% |
| Medium | 512 → 256 → 128 | 1,738,890 | 1.513 | epoch 9 | 23% |
| Deep | 512 → 256 → 256 → 128 → 128 → 64 | 1,828,810 | 1.545 | epoch 6 | 23.5% |

Each extra layer raised training accuracy but made validation worse, and validation loss started rising earlier (epoch 20, then 9, then 6). **Deeper is not automatically better.**

**Why Medium was selected:** Shallow was only slightly better on validation, but its curves were already flat (limited capacity). Medium learned much more of the signal and its only problem was overfitting, which has clear fixes. The final result confirms the choice: tuned Medium reached 55.3%, while Shallow stopped at 48%.

### 3. Learning rate: the most sensitive knob

<img src="images/04_learning_rate.png" alt="Learning rate experiment" width="100%">

- **0.01:** about 33% accuracy and unstable curves. Steps are too big.
- **0.001:** fast, but overfits from epoch 9.
- **0.0001 (selected):** smoothest curves, lowest validation loss, 51.1% validation accuracy. Overfitting moves from epoch 9 to epoch 20.

This was the single biggest jump in the project (33% → 51%). Even at 0.0001 the model still overfits after epoch 20, which is why regularization came next.

**Other training settings** (one at a time, same model):

| Setting | Tested | Selected | Reason |
|---|---|---|---|
| Batch size | 16, 32, 64, 128 | **128** | Lowest validation loss, smallest gap, smoothest curves. 16 was noisy and overfit early |
| Optimizer | Adam vs SGD + momentum | **Adam** | 51.2% vs 48.8%, smoother. SGD got a higher learning rate (0.01) for a fair comparison |
| Activation | ReLU, LeakyReLU, Tanh | **ReLU** | All within about 1%. ReLU is the standard default and has no vanishing-gradient problem |

### 4. Fixing overfitting: each technique tested alone

<img src="images/05_dropout_effect.png" alt="No regularization, Dropout 0.2, Dropout 0.5" width="100%">

| Technique | Validation accuracy | Train-val gap | Decision |
|---|---|---|---|
| None | 51.2% | 27% | Overfitting |
| **Dropout 0.2** | 53.9% | **7%** | ✅ Lowest validation loss of all runs |
| Dropout 0.5 | 47.1% | −5% | ❌ Too strong, underfitting |
| **EarlyStopping** (patience 10) | 51.2% | | ✅ Stops at the best epoch and restores its weights |
| L2 1e-3 | 52.2% | 15% | ❌ Weaker than Dropout |
| **ReduceLROnPlateau** (factor 0.5) | **54.2%** | 16% | ✅ Best accuracy. A scheduler, not a regularizer |
| BatchNorm | 40.7% | 60% | ❌ Training 99%, validation 39%: faster memorizing |

Dropout cut the gap from 27% to 7%. With Dropout, validation is even better than training in early epochs. That is expected and is not leakage: Dropout is only active during training.

<img src="images/06_earlystopping_l2_reducelr.png" alt="EarlyStopping, L2 and ReduceLROnPlateau" width="100%">

<img src="images/07_batchnorm.png" alt="BatchNorm on Medium and Deep" width="100%">

BatchNorm was also tested on the Deep model. Same result: it makes training faster but our networks are not deep enough to have a vanishing-gradient problem, so it only speeds up overfitting.

**Ablation:** the final model was trained with and without Dropout. With Dropout: 55.3% and validation loss 1.282. Without: 54.2% and 1.351. Dropout stays because the evidence says it helps.

---

## Final model

<img src="images/08_final_model_curves.png" alt="Final model learning curves" width="100%">

| Setting | Value | Evidence |
|---|---|---|
| Architecture | Dense 512 → 256 → 128, softmax output (10) | Depth comparison |
| Activation | ReLU | Activation experiment |
| Optimizer / learning rate | Adam, 0.0001, halved by ReduceLROnPlateau | Learning-rate experiment |
| Batch size | 128 | Batch-size experiment |
| Dropout | 0.2 after each hidden layer | Regularization experiment + ablation |
| EarlyStopping | val_loss, patience 10, restore best weights | Regularization experiment |
| Epochs | Up to 100, EarlyStopping decides | Stopped at 79, restored epoch 69 |
| L2, BatchNorm | Not used | Did not help in their experiments |
| Trainable parameters | 1,738,890 | |

Validation loss goes down and flattens, and **never turns back up**. The learning rate was halved 7 times (1e-4 to 1e-6), each time giving a small extra improvement. Measured without Dropout, the gap is 14%, down from 23% for the untuned Medium model.

---

## Test evaluation and error analysis

**Test accuracy: 55.1%** (test loss 1.271), evaluated once after every decision was frozen.

<img src="images/09_confusion_matrix.png" alt="Confusion matrix" width="60%">

- **Easiest classes:** ship (F1 0.68), automobile (0.66), horse (0.63)
- **Hardest classes:** cat (0.37), bird (0.43), dog (0.45)
- **Most confused pairs:** cat ↔ dog (196 / 189), truck ↔ automobile (175 / 162), cat → frog (152), bird → deer (145)

<img src="images/10_misclassified_examples.png" alt="Misclassified test images" width="100%">

Most mistakes are brown animals on green backgrounds, or vehicles with similar shapes. A Dense network sees 3,072 separate numbers and does not know which pixels are next to each other, so it relies on colour and background instead of shape.

---

## Extra experiment: can a tuned Shallow model beat Medium?

Before tuning, Shallow (one layer of 512) had a slightly better validation loss than Medium, but Medium was selected. To check that decision, a separate notebook ([`CIFAR10_Shallow_Tuning_Kureym_Alzarea.ipynb`](CIFAR10_Shallow_Tuning_Kureym_Alzarea.ipynb)) tunes **Shallow only**, with the same rules and the same final recipe: learning rate, batch size, width (512 / 1024 / 2048), dropout and ReduceLROnPlateau, one change at a time, then EarlyStopping up to 100 epochs.

<img src="images/11_tuned_shallow_final_curves.png" alt="Tuned Shallow final learning curves" width="100%">

| | Tuned Shallow | Final Medium |
|---|---|---|
| Architecture | 1 x 2048, Dropout 0.3 | 512 → 256 → 128, Dropout 0.2 |
| Parameters | 6,313,994 | **1,738,890** |
| Validation loss | 1.285 | **1.282** |
| Validation accuracy | **56.3%** | 55.3% |
| Train-val gap | 19.3% | **13.9%** |
| Test accuracy | 55.2% | 55.1% |

**Result: a tie on the test set.** Medium reaches the same accuracy with 3.6 times fewer parameters and a smaller gap, so the original choice stands.

Two more lessons from this experiment:
- **Tuning mattered more than architecture.** Shallow went from 48.0% to 56.3% validation accuracy, mostly from the learning rate (0.0001) and overfitting control. Making the layer 4 times wider added only about half a point.
- **Both models stop at about 55% test accuracy**, which points to the ceiling of Dense networks on images.

---

## Limitations and next step

- **Dense networks ignore spatial structure.** Flattening the image throws away the neighbourhood of every pixel, which caps accuracy around 55%.
- **One random seed.** Small differences (for example between activations) are within run-to-run noise.
- **Next step: a CNN.** Convolutions keep pixel neighbourhoods, share the same filter across the image, and learn edges, then shapes, then objects.

---

## How to run

1. Click **Open in Colab** at the top of this page (or open `CIFAR10_DL_Capstone_Kureym_Alzarea.ipynb` in Jupyter).
2. In Colab, choose **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all.** CIFAR-10 downloads automatically through `keras.datasets`. A full run takes about 2 hours on a T4 GPU.

To run locally: `pip install -r requirements.txt`, then open the notebook with Jupyter.

---

## Project structure

```
DL_Capstone_CIFAR10_Dense_Networks/
├── CIFAR10_DL_Capstone_Kureym_Alzarea.ipynb   # Full notebook, 20 parts, every cell executed
├── CIFAR10_Shallow_Tuning_Kureym_Alzarea.ipynb # Extra experiment: tuning the Shallow model only
├── README.md
├── requirements.txt
├── images/                                     # Key figures used in this README
└── results/
    ├── experiment_tracking.csv                 # Every capstone experiment: epochs, best epoch, losses, accuracies, gap
    └── shallow_tuning_tracking.csv             # Every experiment of the Shallow tuning notebook
```

The notebook follows the 20 parts of the capstone brief: dataset understanding, data preparation, baseline, depth experiment, fair comparison, learning curves, architecture comparison, diagnosis, learning rate, batch size, optimizer, activation, regularization, batch normalization, ablation, final model, test evaluation, error analysis, experiment tracking, conclusion and reflection.
