<p align="center">
  <img src="images/06_best_predictions.png" alt="Predicted remaining life against actual remaining life. The error is small when the engine is close to failure" width="60%">
</p>

<h1 align="center">When Will This Jet Engine Fail?</h1>

<p align="center">
  <b>A neural network reads 30 flights of sensor data and predicts how many flights the engine has left.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Data-NASA%20C--MAPSS%20FD001-0B3D91">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00">
  <img src="https://img.shields.io/badge/Random%20search-41%20trials-555555">
  <img src="https://img.shields.io/badge/Test%20MAE-9.77%20cycles-2E7D32">
  <img src="https://img.shields.io/badge/Test%20R%C2%B2-0.885-2E7D32">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/kbkzarea/AI-Model-Building-Development-Bootcamp-Tuwaiq/blob/main/DL_NASA_Engine_Life_Prediction/NASA_Engine_RUL_Hyperparameter_Tuning.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<p align="center">Kureym Alzarea · AI Model Building &amp; Development Bootcamp, Tuwaiq Academy</p>

<p align="center">
  <a href="NASA_Engine_RUL_Hyperparameter_Tuning.ipynb"><b>Notebook</b></a> ·
  <a href="presentation/NASA_Engine_Life_Presentation.pdf"><b>Slides</b></a>
</p>

---

## Why it matters

Changing an engine part too early wastes money. Changing it too late is dangerous. If we can predict the **Remaining Useful Life (RUL)**, maintenance happens at the right time.

## Results

| | Baseline | Tuned model | Change |
|---|---|---|---|
| Test MAE (cycles) | 10.73 | **9.77** | 9.0% better |
| Test RMSE (cycles) | 15.12 | **14.03** | 7.3% better |
| Test R² | 0.866 | **0.885** | |

**The part that matters most:** the model is most accurate when the engine is close to failure.

| Real remaining life | Baseline MAE | Tuned MAE |
|---|---|---|
| **0 to 25 cycles** | 2.97 | **2.61** |
| 26 to 50 | 8.65 | 7.38 |
| 51 to 75 | 15.21 | 12.89 |
| 76 to 100 | 15.83 | 15.11 |
| 101 to 125 | 10.84 | 10.05 |

---

## Data

- **100 engines**, each one recorded from the first flight until it fails: 20,631 rows, 21 sensors and 3 settings.
- **Split by engine, not by row:** engines 1 to 60 train, 61 to 80 validation, 81 to 100 test. The model never sees any flight of a test engine.
- **Window of 30 cycles:** the model sees how the sensors change, not only one moment.
- **RUL cap of 125:** a new engine shows no wear, so numbers above 125 cannot be predicted from the sensors.

<img src="images/01_target.png" alt="The RUL target stays at 125, then goes down to 0" width="85%">

## How I tuned it

```mermaid
flowchart LR
    A[Baseline<br>16-8, ReLU] --> B[Random search<br>41 trials]
    B --> C[Top 5 again<br>on 3 seeds]
    C --> D[Best on validation]
    D --> E[Test set, once]
```

<img src="images/03_random_search.png" alt="Validation MAE of the random search trials" width="85%">

- **9 of the 41 trials failed** (the loss became NaN).
- **More layers was not always better.** Good and bad trials appear at every depth.
- **The top 5 were trained again with 3 seeds,** so the winner is not just a lucky run. It had the lowest mean error (10.88) and the smallest spread (0.07).

| | Baseline | Best |
|---|---|---|
| Layers | 16, 8 | 128, 64, 32 |
| Activation | ReLU | GELU |
| Optimizer and learning rate | Adam, 0.001 | Adam, 0.0001 |
| Batch | 32 | 16 |
| Regularization | None | L2 0.001, early stopping, learning rate reduction |
| Epochs | 20 | Stopped at 48, best at 38 |

### Learning curves of the best model

<img src="images/04_best_curves.png" alt="Loss and MAE curves of the best model" width="100%">

Training error is lower than validation error (7.66 against 10.96), so there is still some overfitting.

---

## Limits and next steps

- This is my own split of the FD001 training file, not NASA's official test file, so the scores cannot be compared directly with published papers.
- FD001 has one flight condition and one type of failure. Real engines are harder.
- A dense network does not know the order of time. An LSTM or a 1D CNN is the next thing to try.

## Files

| Path | What is inside |
|---|---|
| `NASA_Engine_RUL_Hyperparameter_Tuning.ipynb` | The full work with outputs |
| `presentation/` | Slides |
| `data/train_FD001.txt` | The data |
| `results/` | Tables as CSV |

**Data:** NASA C-MAPSS turbofan engine dataset (Saxena and Goebel, NASA Ames), from [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).
