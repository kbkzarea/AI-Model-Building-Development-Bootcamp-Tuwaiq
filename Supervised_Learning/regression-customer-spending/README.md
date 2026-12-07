# Customer Next-Month Spending: Regression Model Comparison

Predict each customer's **October 2026 net spend (SAR)** from their orders up to 30 Sep 2026, and compare 6 regression algorithms.

## Dataset
| File | Rows | Content |
|---|---|---|
| `data/customer_profiles_challenge.csv` | 420 | one row per customer |
| `data/customer_transactions_challenge.csv` | 4,887 | one row per order, Jun to Oct 2026 |

## Steps
1. **EDA:** missing values, duplicates, messy labels, target distribution
2. **Preprocessing:** parse 3 date formats, drop duplicate or impossible orders, compute net spend = (subtotal − discount) − refund, with cancelled orders = 0
3. **Feature engineering:** 8 customer-level features (RFM, median order, discount rate, return rate, last 30 days and previous 30 days spend)
4. **Leakage check:** `app_sessions_30d` and `support_tickets_90d` dropped
5. **Models:** Linear Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, SVR
6. **Tuning:** GridSearchCV, 5-fold, MAE, training set only. Target capped at the 99th percentile inside each fit
7. **Evaluation:** MAE, RMSE, R² on an 84-customer test set

## Results
| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| **Linear Regression** (selected) | **243.0** | 185.7 | **241.7** | **0.450** |
| SVR | 243.8 | **184.7** | 256.8 | 0.380 |
| Decision Tree | 244.0 | 193.4 | 252.6 | 0.400 |
| Random Forest | 245.7 | 196.8 | 253.0 | 0.398 |
| KNN | 250.2 | 191.8 | 252.9 | 0.398 |
| Gradient Boosting | 252.8 | 189.9 | 242.1 | 0.449 |

**Selected model: Linear Regression.** It had the lowest validation MAE (243.0). SVR came within 1 SAR, so a simple linear model is competitive for this dataset. SVR has the lowest test MAE (184.7), but a worse RMSE and R², and selection is based on validation.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Regression_Model_Comparison_Kureym_Alzarea.ipynb
```

**Author:** Kureym Alzarea
