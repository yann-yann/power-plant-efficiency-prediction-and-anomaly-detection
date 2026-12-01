# Power Plant Efficiency Prediction and Anomaly Detection

Machine learning on 10-minute sensor data from a coal-fired steam power plant. The project predicts HP turbine efficiency and flags abnormal operating periods without labels.

Course project for SK5016 (Research-Based Learning), Institut Teknologi Bandung.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-regression-brightgreen)
![TensorFlow](https://img.shields.io/badge/TensorFlow-autoencoder-orange)
![Status](https://img.shields.io/badge/status-course%20project-lightgrey)

## Contents

- [Summary](#summary)
- [Key results](#key-results)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Data](#data)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Authors](#authors)

## Summary

| | |
|---|---|
| Data | Industrial Power Plant Dataset (2022), 50,091 rows, 55 sensor columns, 10-minute interval |
| Task 1 | Regression: predict HP turbine efficiency |
| Task 2 | Unsupervised anomaly detection: Isolation Forest, LOF, Autoencoder, majority vote |
| Best regressor | LightGBM, RMSE 0.3418, MAE 0.2742 (efficiency in %) |
| Anomaly rate | About 2.4% of rows flagged by the ensemble (1.60% to 3.00% per month) |
| Stack | Python, pandas, scikit-learn, XGBoost, LightGBM, TensorFlow/Keras, SHAP |

## Key results

### Plant behavior is very stable

Boiler efficiency averages 93.674% (std 0.051). HP turbine efficiency averages 80.776% (std 0.342). Gross load averages 296.4 MW. Boiler efficiency barely varies, so the regression task focuses on the HP turbine.

![Temporal variation of key parameters in 2022](images/temporal_variation.png)

*Weekly trend and daily mean of boiler efficiency, HP turbine efficiency, gross load, coal flow, SO2 and NOx over 2022.*

### Regression

Time-based 80/20 split, no shuffling.

| Model | RMSE | MAE | R² | MAPE (%) |
|---|---|---|---|---|
| XGBoost | 0.3445 | 0.2765 | -0.0497 | 0.3422 |
| LightGBM | 0.3418 | 0.2742 | -0.0333 | 0.3394 |

R² is slightly negative. In plain terms, the model does not beat a constant mean on the test period. Residuals are centered at zero with no visible bias. Predictions stay in a narrow band and miss sharp swings. See [Limitations](#limitations).

![LightGBM predicted vs actual, residuals, and time series](images/model_performance.png)

*Left: predicted vs actual (the red line is the ideal fit). Middle: residual distribution. Right: actual vs predicted over a short window.*

### Feature importance (SHAP)

Pressure drop across the main steam line, gross load, high exhaust pressure and condenser vacuum are among the top drivers of the LightGBM predictions. The SHAP values are small in absolute terms, which fits the weak R².

![SHAP summary for HP turbine efficiency](images/shap_summary.png)

*SHAP summary plot for the HP turbine efficiency model.*

### Anomaly detection

Three detectors vote. A row is anomalous if at least 2 of 3 agree.

| Method | Idea |
|---|---|
| Isolation Forest | Anomalies are easier to isolate with random splits |
| Local Outlier Factor | Anomalies sit in low-density regions |
| Autoencoder | Anomalies have high reconstruction error |

![Anomalies over time](images/anomaly_timeseries.png)

*Ensemble anomalies (red) on boiler efficiency, HP turbine efficiency and gross load. Panel (d) shows the daily anomaly count.*

![Anomalies in PCA space](images/anomaly_pca.png)

*Each detector and the ensemble in a 2D PCA projection. The ensemble flags 1,186 rows.*

Monthly anomaly rate from the ensemble:

| Month | Rows | Anomalies | Rate |
|---|---|---|---|
| Jan | 4,464 | 134 | 3.00% |
| Feb | 4,032 | 109 | 2.70% |
| Mar | 4,464 | 127 | 2.84% |
| Apr | 4,320 | 101 | 2.34% |
| May | 4,464 | 132 | 2.96% |
| Jun | 4,320 | 80 | 1.85% |
| Jul | 4,464 | 89 | 1.99% |
| Aug | 4,464 | 108 | 2.42% |
| Sep | 4,320 | 91 | 2.11% |
| Oct | 4,464 | 109 | 2.44% |
| Nov | 4,320 | 109 | 2.52% |
| Dec | 1,995 | 32 | 1.60% |

December has fewer rows because the data ends before the month does.

Anomalous rows show lower coal flow, boiler oxygen, NOx and SO2 compared with normal rows. Differences are small, all under 0.2%.

![Parameter deviation, anomaly vs normal](images/anomaly_profile.png)

*Percentage deviation of each parameter in anomalous rows relative to normal rows.*

> **Note on figures.** Axis labels and titles in the images are in Indonesian, because they come from the original report. Main terms: *Efisiensi* = efficiency, *Beban* = load, *Batubara* = coal, *Vakum Kondenser* = condenser vacuum, *Suhu* = temperature, *Terukur/Aktual* = actual, *Prediksi* = predicted.

## Method

1. **Preprocessing.** Parse timestamps, sort by time, extract hour, month, quarter and day features. Fill missing values with the median. Standardize with `StandardScaler`, fitted on the training split only.
2. **EDA.** Distributions, daily trends, monthly and hourly patterns, correlation heatmap, scatter plots of key parameters.
3. **Feature engineering.** Steam-to-coal ratio, temperature drop and pressure drop between boiler and turbine side, net-to-gross load ratio, rolling means (1 h, 3 h, 1 day).
4. **Regression.** Random Forest, XGBoost and LightGBM. Boosting models use 300 trees, learning rate 0.05, max depth 8. Metrics: RMSE, MAE, R², MAPE.
5. **Explainability.** SHAP on the best model.
6. **Anomaly detection.** 13 operating variables, standardized. Isolation Forest (200 trees) and LOF (20 neighbors) with contamination set to 3%. Autoencoder (13 > 32 > 16 > 4 > 16 > 32 > 13), 30 epochs, threshold at the 97th percentile of reconstruction error. Majority vote of the three.

## Repository structure

```
.
├── notebooks/
│   └── Power_Plant_Analysis.ipynb
├── report/
│   └── Laporan_RBL_SK5016.pdf       # full report (Indonesian)
├── images/                           # figures used in this README
├── data/                             # not included, see below
├── requirements.txt
└── README.md
```

## Data

The raw dataset is not included in this repository. Download it from: **[dataset](https://drive.google.com/file/d/1B89CtLiDWSVutzxSLESP7O9XWwqh9mQX/view)**

Place the CSV in `data/` as `industrial_dataset.csv`. The notebook expects a `Timestamp` column and the 55 sensor columns.

## How to run

The notebook was written for Google Colab and asks you to upload the CSV in the loading cell.

To run it locally:

```bash
git clone https://github.com/yann-yann/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook notebooks/Power_Plant_Analysis.ipynb
```

Then replace the Colab upload cell with:

```python
df_raw = pd.read_csv("data/industrial_dataset.csv")
```

## Limitations

- **Negative R².** The regressors capture the average level, not the short-term swings. They work as a baseline monitor, not as a precise predictor. Next steps: lagged targets, longer rolling windows, load-change features, and a comparison against a naive mean or persistence baseline.
- **No ground truth for anomalies.** The 3% contamination rate is an assumption. Anomaly rates and monthly patterns reflect that choice, so they are not validated fault events. Maintenance logs would be needed to check them.
- **Autoencoder threshold.** It is set by percentile, so it flags about 3% of rows by construction.
- **Single plant, single year.** Results may not transfer to other plants.
- **Time-based split is one split.** A rolling or blocked cross-validation would give a more reliable error estimate.

## Authors

- Ahmad Alfian Tri Saputro
- Naufaldo Indra Pratama
- Nasya Nabila

Institut Teknologi Bandung, course SK5016.
