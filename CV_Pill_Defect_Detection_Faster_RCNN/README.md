<p align="center">
  <img src="images/01_cover.png" alt="Pills on a blue background. Green boxes are normal pills and red boxes are damaged pills" width="100%">
</p>

<h1 align="center">Pill Defect Detection with Faster R-CNN</h1>

<p align="center">
  <b>Find every pill in a photo, and say if it is Normal or Damaged.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-Faster%20R--CNN%20ResNet50%20FPN%20v2-1565C0">
  <img src="https://img.shields.io/badge/PyTorch-torchvision-EE4C2C">
  <img src="https://img.shields.io/badge/Validation%20mAP-77.6%25-2E7D32">
  <img src="https://img.shields.io/badge/Damaged%20pills%20found-89%20of%20100-2E7D32">
  <img src="https://img.shields.io/badge/GPU-RTX%20PRO%206000%20%7C%2096%20GB-76B900">
</p>

<p align="center">
  <b>Group 3:</b> Kureym Alzarea · <a href="https://github.com/HassaanA1">Hassaan Masmali</a> · <a href="https://github.com/engalhammad/AI-Model-Building-Development-Bootcamp">Salman Alhammad</a><br>AI Model Building &amp; Development Bootcamp, Tuwaiq Academy
</p>

---

## Everything in this project

| | What it is |
|---|---|
| **1. Concept presentation** | How R-CNN, Fast R-CNN and Faster R-CNN work: [PDF, 25 slides](presentations/1_Concept_RCNN_to_Faster_RCNN.pdf) or the [interactive version](presentations/1_Concept_RCNN_to_Faster_RCNN_interactive.html) with live demos (download it and open it in a browser) |
| **2. Project presentation** | Our data, training, results and limits: [PDF, 15 slides](presentations/2_Project_Pill_Defect_Detection.pdf) |
| **3. The three papers** | [Summary of R-CNN, Fast R-CNN and Faster R-CNN](papers/README.md) |
| **4. The code** | [Notebook with all outputs](Pill_Defect_Detection_Faster_RCNN.ipynb) and [prepare.py](prepare.py), which builds the data |

---

## Part 1: The idea behind the model

<img src="images/07_faster_rcnn_diagram.jpg" alt="Diagram: one network suggests boxes and names the objects" width="100%">

Each paper fixed the slowest part of the one before it:

| | R-CNN | Fast R-CNN | Faster R-CNN |
|---|---|---|---|
| Boxes come from | Selective Search | Selective Search | **RPN, inside the network** |
| CNN runs per image | about 2,000 | 1 | 1 |
| Time per image | 47 s | 1.8 s | **0.2 s** |
| mAP on VOC 2007 | 66.0% | 66.9% | **69.9%** |

*All with VGG16, trained on VOC 2007. Times come from different papers and GPUs. More in the [paper summary](papers/README.md).*

---

## Part 2: Our project

### The data problem, and copy-paste

Only 41 of our real photos had more than one pill. So we cut pills out of their photos and pasted them on new backgrounds. The boxes are automatic, because we know where we pasted each pill.

<img src="images/03_copy_paste_scenes.png" alt="Three training scenes made with copy-paste" width="100%">

### Three ways to train the same model

| Experiment | What learns | Parameters that learn | Validation mAP |
|---|---|---|---|
| Feature extraction | Detection part only | 16.4 M | 74.3% |
| **Partial fine-tuning (selected)** | + last backbone layers and FPN | 34.7 M | **77.6%** |
| Full fine-tuning | Everything | 43.2 M | 74.2% |

The first training used 2 photos at a time because of GPU memory. We rented a 96 GB GPU and trained with 32.

### Test results of the selected model

| Test photos | mAP | Damaged pills found |
|---|---|---|
| Copy-paste scenes | 80.2% | 89% |
| PharmaVision, one pill | 75.0% | **89 of 100** |
| Defective Pill Classifier, one pill | 90.2% | 3 of 3 (too few to trust) |
| EnSpire, many pills in a **new place** | 54.5% | 11 of 13 |

We used a low threshold on purpose, because missing a damaged pill is worse than a false alarm. The cost was 73 false alarms on PharmaVision.

### What went wrong: a new background confuses it

<img src="images/08_new_place.png" alt="The model marks the white tray as damaged" width="100%">

On a white tray it never saw in training, the model found the damaged pill but also called the tray itself damaged. **The real challenge is a new place, not a new pill.**

---

## The notebook in this folder: a second study of the learning rate

The presentation above shows the group's final run. [The notebook](Pill_Defect_Detection_Faster_RCNN.ipynb) is a separate version (V3) of the same task, with bigger pills in the scenes and one more question: **should fine-tuning use the same learning rate or a lower one?**

| Experiment | Learning rate | Validation score | PharmaVision test mAP | Damaged found | False alarms |
|---|---|---|---|---|---|
| Feature extraction | 0.01 | 0.920 | 0.787 | 78 of 100 | 13 |
| Partial, same rate | 0.01 | 0.931 | 0.850 | 83 of 100 | 18 |
| **Full, same rate (selected on validation)** | 0.01 | **0.939** | 0.812 | 74 of 100 | 8 |
| Partial, lower rate | 0.001 | 0.920 | 0.800 | 81 of 100 | 14 |
| Full, lower rate | 0.001 | 0.936 | 0.803 | 74 of 100 | 12 |

- Fine-tuning helped, but the two learning rates ended very close.
- Partial had the best test mAP, but we do not choose a model from the test set.
- The two versions use different training data, and the final run also removed 18 near-duplicate photos, so their scores should not be compared directly.

<img src="images/06_predictions.png" alt="Real boxes on top, predictions at the bottom" width="100%">

---

## Limits

- Few real photos with many pills, and all the training ones are on blue cloth.
- The PharmaVision boxes were made with an AI tool and were not all checked by hand.
- Each experiment was run once, so small differences may be luck.
- The PharmaVision test photos were also used in an earlier version of the project.
- This is a study project, not a real inspection system.

## Run it

You need a strong GPU. The two datasets are already in `data/`.

```bash
pip install -r requirements.txt
jupyter notebook Pill_Defect_Detection_Faster_RCNN.ipynb
```

## Data

- [PharmaVision](https://doi.org/10.5281/zenodo.22773411): 640 photos, CC BY 4.0. We added the boxes.
- [Defective Pill Classifier](https://universe.roboflow.com/pill-defect-detection/defective-pill-classifier), Roboflow Universe: 191 photos, CC BY 4.0.
