# High Spender Prediction: Classification Model Comparison

Predict whether a customer will spend **250 SAR or more in October 2026** (High Spender), using data up to 30 Sep 2026, and compare 7 classification algorithms.

## Dataset
| File | Rows | Content |
|---|---|---|
| `data/customer_profiles_challenge.csv` | 420 | one row per customer |
| `data/customer_transactions_challenge.csv` | 4,887 | one row per order, Jun to Oct 2026 |

Class balance: 191 High / 229 Not High.

## Steps
1. **EDA:** missing values, duplicates, impossible ages, messy labels, class balance
2. **Preprocessing:** parse 3 date formats, drop duplicate or impossible orders, compute net spend, and clean city, tier and channel labels. Impossible ages and household sizes are set to missing
3. **Feature engineering:** 10 history features (RFM, median order, discount rate, return rate, last 30 and previous 30 days spend, active months, category count) plus profile columns
4. **Leakage check:** `app_sessions_30d` and `support_tickets_90d` dropped
5. **Pipeline:** median fill + scaling for numbers, most-frequent fill + one-hot for categories
6. **Models:** Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVC, Naive Bayes
7. **Tuning:** GridSearchCV, 5-fold stratified, ROC-AUC, training set only
8. **Evaluation:** Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC on an 84-customer test set

## Results
| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.749** | 0.679 | 0.704 | 0.500 | 0.585 | 0.796 |
| Gradient Boosting | 0.736 | 0.667 | 0.708 | 0.447 | 0.548 | 0.761 |
| Logistic Regression | 0.735 | 0.679 | 0.704 | 0.500 | 0.585 | 0.776 |
| SVC | 0.733 | 0.607 | 0.778 | 0.184 | 0.298 | 0.799 |
| Naive Bayes | 0.725 | 0.690 | 0.714 | 0.526 | 0.606 | 0.755 |
| Decision Tree | 0.715 | 0.667 | 0.778 | 0.368 | 0.500 | 0.761 |
| KNN | 0.694 | 0.643 | 0.654 | 0.447 | 0.531 | 0.711 |

**Best model: Random Forest.** It had the highest validation ROC-AUC. Averaging many shallow trees captures non-linear thresholds in past spending while keeping variance low. Top drivers: `monetary`, `median_order_value`, `spend_last_30d`.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Classification_Model_Comparison_Kureym_Alzarea.ipynb
```

**Author:** Kureym Alzarea
