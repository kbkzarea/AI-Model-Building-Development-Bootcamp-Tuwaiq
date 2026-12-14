# Customer Segmentation: Unsupervised Learning

Same customer data as the Regression and Classification projects, with **no target**. The goal is to find customer segments, unusual customers, and the main patterns in buying behaviour.

## Data
| File | Rows |
|---|---|
| `data/customer_profiles_challenge.csv` | 420 customers |
| `data/customer_transactions_challenge.csv` | 4,887 orders |

Only orders up to **30 Sep 2026** are used. The supervised targets (October spend, High Spender) are excluded and only used afterwards to interpret the segments.

## Steps
1. **Preparation:** cleaning, 10 behaviour features (RFM, order value, discount and return rates, 30-day windows, active months, categories), log transform, StandardScaler
2. **Clustering:** K-Means (elbow + silhouette, k = 2 to 10), Hierarchical (ward / complete / average), DBSCAN (k-distance + eps × min_samples grid)
3. **PCA:** explained variance, loadings, before/after plots, clustering with vs without PCA
4. **Anomaly detection:** Isolation Forest + LOF
5. **Interpretation:** algorithm comparison, segment profiles, link to the supervised targets

## Results
| Segment (K-Means, k=3) | Customers | Avg October spend | High Spenders |
|---|---|---|---|
| Loyal high-value | 194 | 509 SAR | 63% |
| Occasional | 161 | 206 SAR | 30% |
| Lapsed | 65 | 205 SAR | 31% |

- **Selected:** K-Means k=3. It gives clear and stable segments. Ward finds the same groups but mixes two of them, and DBSCAN finds no density gaps.
- **PCA:** PC1 (44%) is overall activity. 5 components keep 87% of the variance and give almost the same clusters (ARI 0.966).
- **Anomalies:** 21 customers (10 flagged by both methods). Most are near-inactive or return-heavy buyers, plus the extreme spender who was capped in the regression project.
- **Key insight:** customers with almost no September orders still spent as much in October as the active occasional buyers.

## Run
```bash
pip install -r requirements.txt
jupyter notebook Unsupervised_Learning_Customer_Segmentation_Kureym_Alzarea.ipynb
```
**Author:** Kureym Alzarea
