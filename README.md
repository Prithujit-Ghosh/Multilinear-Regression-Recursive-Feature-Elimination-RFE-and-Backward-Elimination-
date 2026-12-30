# Housing Price Prediction with Multilinear Regression (Recursive Feature Elimination (RFE) and Backward Elimination)

An end-to-end statistical modeling and price estimation notebook using `Housing.csv` (545 listings).
---

## Project Overview

- **Dataset:** `Housing.csv` (545 observations, 13 raw features including `price`, structural counts, binary amenities, and `furnishingstatus`).
- **Objective:** Build an interpretable multiple linear regression model that explains housing price variation and estimates valuations for custom property profiles.
- **Train / Test Split:** 381 training rows (70%) / 164 test rows (30%).
- **Final Model (`lm2`):** 9-feature OLS regression selected via RFE + p-value/VIF pruning.

---

## Workflow

1. **Exploratory Data Analysis & Preprocessing**
   - Copied raw data (`housing_original`) to preserve source integrity; checked duplicates and missing values.
   - Mapped binary `yes`/`no` indicators (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`) to `1`/`0`.
   - One-hot encoded `furnishingstatus` (`semi-furnished`, `unfurnished`, with `furnished` as the reference baseline).
   - Scaled numeric columns (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`) with `MinMaxScaler` fit on the training split.
2. **Feature Selection (RFE)**
   - Applied `sklearn.feature_selection.RFE` with `LinearRegression` to retain the top 10 features.
   - Eliminated `semi-furnished` (Rank 4), `basement` (Rank 3), and `unfurnished` (Rank 2).
3. **Iterative OLS Modeling (`statsmodels`)**
   - **Model 1 (`lm1`):** 10 RFE features — $R^2 = 0.669$, Adj. $R^2 = 0.660$.
   - **Pruning:** Removed `bedrooms` due to $p = 0.074 > 0.05$ (all VIFs were already low, ranging from $1.07$ to $1.36$).
   - **Model 2 (`lm2`, Final):** 9 statistically significant features ($p < 0.005$ for all predictors) with low multicollinearity ($\text{VIF} \le 1.36$).
4. **Residual Diagnostics & Validation**
   - Visualized **Error Terms histogram**, **Residuals vs. Fitted**, **Q-Q Plot of Standardized Residuals**, and **Test: Actual vs. Predicted**.
   - Evaluated out-of-sample predictions on `X_test` (164 rows).
5. **Explainability & Scenario Price Calculator**
   - Ranked normalized feature weights by coefficient share.
   - Implemented `predict_house_price_lm2(...)` to compare baseline vs. upgraded property profiles.

---

## Final Model Equation (`lm2`)

$$\begin{aligned}
\text{Price} =\; & 2{,}030{,}000 \\
& + 2{,}734{,}000 \cdot \text{area} \\
& + 2{,}391{,}000 \cdot \text{bathrooms} \\
& + 1{,}266{,}000 \cdot \text{stories} \\
& + 619{,}600 \cdot \text{mainroad} \\
& + 450{,}200 \cdot \text{guestroom} \\
& + 1{,}064{,}000 \cdot \text{hotwaterheating} \\
& + 820{,}400 \cdot \text{airconditioning} \\
& + 772{,}300 \cdot \text{parking} \\
& + 753{,}700 \cdot \text{prefarea}
\end{aligned}$$

*Note: Continuous features (`area`, `bathrooms`, `stories`, `parking`) are min-max scaled before entering the equation.*

---

## Key Results

| Metric | Model 1 (`lm1`, 10 features) | Final Model (`lm2`, 9 features) |
| :--- | :---: | :---: |
| **Observations (Train)** | 381 | 381 |
| **$R^2$** | 0.669 | 0.666 |
| **Adjusted $R^2$** | 0.660 | 0.658 |
| **F-statistic** | 74.89 | 82.37 |
| **Prob (F-statistic)** | $1.28 \times 10^{-82}$ | $6.67 \times 10^{-83}$ |
| **Max VIF** | 1.36 | 1.36 |
| **Durbin-Watson** | 2.098 | 2.107 |
| **Jarque-Bera (p-value)** | 286.07 ($7.60 \times 10^{-63}$) | 315.40 ($3.25 \times 10^{-69}$) |

### Diagnostic Findings
- **Linearity & Variance:** Residuals center around zero across mid-market listings (`2M`–`5M`), with widening spread at higher predicted prices (heteroscedasticity).
- **Normality:** Standardized residuals track the normal Q-Q line through the center and lower tail, then curve sharply upward above $z \approx 2$ (peaking near $z \approx 5.0$), reflecting positive skew (`1.044`) and heavy upper tails (`kurtosis = 6.938`).
- **Test Fit:** Strong positive alignment on mid-range homes, with mild under-prediction on high-value luxury properties (`> 8M`).

---

## Scenario Demo (`predict_house_price_lm2`)

Using the same footprint (`area = 4000`, `stories = 1`, `parking = 1`, `mainroad = yes`):

| Profile | Key Differences | Estimated Price |
| :--- | :--- | :---: |
| **Profile A (Baseline)** | 1 bathroom, no AC, not in preferred area | `3,427,367.63` |
| **Profile B (Upgraded)** | 2 bathrooms, AC = `yes`, preferred area = `yes` | `6,197,018.65` |
| **Value Premium Added** | — | **`+2,769,651.02`** |

---

## Getting Started

### Prerequisites
- Python 3.9+
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `statsmodels`

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

### Usage
1. Clone this repository and ensure `Housing.csv` is in the expected directory.
2. Open the notebook in Jupyter or Google Colab and run cells sequentially from top to bottom.
3. Update `house_profile_a` / `house_profile_b` in Section 11 to test custom property valuations.
