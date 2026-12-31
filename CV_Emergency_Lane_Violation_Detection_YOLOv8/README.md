<p align="center">
  <img src="images/01_hero.jpg" alt="Left: a car inside the emergency lane is marked as a violation. Right: a free emergency lane with no violation" width="100%">
</p>

<h1 align="center">Emergency Lane Violation Detection</h1>

<p align="center">
  <b>When a car drives in the emergency lane, an ambulance waits. This project catches it from a dashcam image or video.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Model-YOLOv8n--OBB-1565C0">
  <img src="https://img.shields.io/badge/Data-Roboflow-6706CE">
  <img src="https://img.shields.io/badge/Demo-Gradio-F97316">
  <img src="https://img.shields.io/badge/Test%20mAP50-0.964-2E7D32">
  <img src="https://img.shields.io/badge/Lanes%20found-8%20of%208-2E7D32">
  <img src="https://img.shields.io/badge/Real%20violations%20found-3%20of%203-2E7D32">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/kbkzarea/AI-Model-Building-Development-Bootcamp-Tuwaiq/blob/main/CV_Emergency_Lane_Violation_Detection_YOLOv8/Emergency_Lane_Demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open the demo in Colab"></a>
</p>

<p align="center">
  <b>Team:</b>
  <a href="https://github.com/kbkzarea">Kureym Alzarea</a> ·
  <a href="https://github.com/MohammedHAbuhaimed/AI-Model-Development-and-Building-Bootcamp">Mohammed Abuhaimed</a> ·
  <a href="https://github.com/AbdulazizAmri/Tuwaiq-Academy-Building-and-Developing-AI-Models-Bootcamp">Abdulaziz Alamri</a>
  <br>
  AI Model Building &amp; Development Bootcamp, Tuwaiq Academy
</p>

---

## See it on a real video

<p align="center">
  <img src="images/00_video_demo.gif" alt="The model follows the emergency lane and the cars in a highway video" width="70%">
</p>

The model was not trained on this road. It found the emergency lane in all 221 frames and gave no false violation. *(Video: Udacity CarND-LaneLines-P1, MIT License.)*

---

## How it works

```mermaid
flowchart LR
    A[Dashcam image or video] --> B[YOLOv8n-OBB]
    B --> C[Cars]
    B --> D[Emergency lane<br>rotated box]
    C --> E{40% or more of the bottom<br>of the car inside the lane?}
    D --> E
    E -->|Yes| F[Violation, red]
    E -->|No| G[Normal, blue]
```

1. **The model only learns two things:** `car` and `emergency_lane`.
2. **A simple rule makes the decision.** We take the bottom third of the car, because the wheels show where the car really is on the road. If 40% or more of it is inside the lane, it is a violation.

**Why rotated boxes (OBB)?** The lane is tilted in the image. A normal box would also cover the road next to it, and correct cars would look like violations.

---

## Results

The best model was chosen on validation only. The numbers below are from **9 test images** that were not used in training or in choosing the model.

| Precision | Recall | mAP50 | mAP50-95 | mAP50 car | mAP50 emergency lane |
|---|---|---|---|---|---|
| 0.906 | 0.933 | **0.964** | 0.668 | 0.929 | 1.000 |

| | Found |
|---|---|
| Emergency lanes | **8 of 8** |
| Cars | **27 of 30** |
| Real violations | **3 of 3** |
| False violations | 2 |

<img src="images/05_violations_test_set.png" alt="Predictions on the 9 test images" width="100%">

---

## The turning point: better data, not a bigger model

Our first dataset failed. The model found the cars but **could not find the lane on a new road**. The reason was in the data: the train images had an emergency lane from only 2 roads.

So we kept the same size (60 images) and replaced 24 images that had no lane with 24 images from different highways.

| | Version 1 | Version 2 |
|---|---|---|
| Images | 60 | 60 |
| Train images with a lane | 19 | **33** |
| Different roads with a lane in train | 2 | **16** |
| Lanes found in the test set | 0 of 3 | **8 of 8** |

*The two versions have different test images, so this shows the effect of more roads but it is not an exact comparison.*

---

## Data

<img src="images/02_labels.png" alt="Train images with labels" width="100%">

| Split | Images | After augmentation |
|---|---|---|
| Train | 37 | 111 |
| Validation | 14 | 14 |
| Test | 9 | 9 |

- **Built in Roboflow:** upload, label, split, augment and export in YOLOv8 OBB format.
- **Labels:** the first labels were made with AI help (a pre-trained detector for the cars).
- **No leakage:** frames from the same source video always stay in the same split.
- **Light augmentation, train only:** horizontal flip, brightness ±15%, blur up to 1 px.

---

## Experiments: one change at a time

All runs: 60 epochs, early stopping with patience 20, AdamW, image size 640, seed 42, Tesla T4 on Colab.

| Experiment | What changed | mAP50 | mAP50-95 |
|---|---|---|---|
| E1 Baseline | YOLOv8n, COCO weights, LR 0.001, batch 8 | **0.912** | 0.587 |
| E2 | Learning rate 0.01 | 0.785 | 0.406 |
| E3 | Learning rate 0.0001 | 0.879 | 0.496 |
| E4 | DOTA weights (aerial photos) | 0.871 | 0.589 |
| **E5 (selected)** | **Batch 16** | 0.892 | **0.600** |
| E6 | Bigger model, YOLOv8s | 0.885 | 0.565 |

*Validation scores.*

<img src="images/03_learning_curves.png" alt="Learning curves of the six experiments" width="100%">

- **Learning rate mattered most.** 0.01 was too high and training was unstable at the start.
- **A bigger model did not help.** With 60 images, YOLOv8s was a little worse than YOLOv8n.
- **E1, E4 and E5 are very close.** Validation has 14 images, so we do not claim that batch 16 is always better.

---

## What went wrong and why

<img src="images/04_found_and_missed.png" alt="Found, missed and false alarms on the test set" width="100%">

*Green = found, orange = missed, red = not in our labels.*

| Problem | Why | Next step |
|---|---|---|
| A far car on the other road was marked as a violation | The lane gets narrow far away, but the box is a rectangle and covers extra area | Ignore very small cars, use segmentation |
| A normal lane was marked as an emergency lane | Only 4 of the 37 train images have no emergency lane | Add more roads without one |
| 3 cars were missed | A white truck, a far car and a hidden car | More examples of trucks and far cars |

**Limits:** the test set is small, and its 3 violations come from one video. This is a learning project and a prototype, not a system for giving fines.

---

## Run it

**Demo in Colab (no training, no API key):** open [Emergency_Lane_Demo.ipynb](Emergency_Lane_Demo.ipynb), run the two cells and open the `gradio.live` link.

**On your computer:**

```bash
git clone https://github.com/kbkzarea/AI-Model-Building-Development-Bootcamp-Tuwaiq.git
cd AI-Model-Building-Development-Bootcamp-Tuwaiq/CV_Emergency_Lane_Violation_Detection_YOLOv8
pip install -r requirements.txt
python app.py
```

Upload an image, or a short video (up to 900 frames).

**Train again:** open [Emergency_Lane_Training_and_Evaluation.ipynb](Emergency_Lane_Training_and_Evaluation.ipynb) in Colab with a GPU. The data is already in this folder.

## Files

| Path | What is inside |
|---|---|
| `Emergency_Lane_Training_and_Evaluation.ipynb` | The six experiments, evaluation and error analysis, with outputs |
| `Emergency_Lane_Demo.ipynb` | Two cells that start the demo |
| `app.py` | Gradio app for images and videos |
| `model/best.pt` | The trained model (E5) |
| `data/emergency-lane-v2/` | The dataset in YOLOv8 OBB format |
| `results/` | Validation and test scores as CSV |

## Data sources

- [emergency-lane-misuse](https://universe.roboflow.com/traffic-violation-detection-project/emergency-lane-misuse), Roboflow Universe (CC BY 4.0): 36 images, labeled again for this project.
- [BDD100K](https://github.com/bdd100k/bdd100k), Berkeley DeepDrive, through Roboflow Universe: 24 images. The images stay under the [BDD100K license](https://doc.bdd100k.com/license.html).
- Model trained with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
