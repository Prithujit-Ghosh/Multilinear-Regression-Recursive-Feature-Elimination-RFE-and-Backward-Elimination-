# Housing Price Prediction with RFE and Backward Elimination (OLS)

An end-to-end supervised regression pipeline for predicting property prices on `Housing.csv` (545 records, 13 raw columns, zero missing values). Built with Python, `scikit-learn`, and `statsmodels`, the project covers leak-safe preprocessing, Recursive Feature Elimination (RFE), Ordinary Least Squares (OLS) modeling with Backward Elimination, VIF and residual diagnostics, holdout evaluation, and a reusable pricing utility.

## Table of Contents

1. [Project Highlights](#project-highlights)
2. [Notebook Workflow](#notebook-workflow)
3. [Final Model Summary (Model 2)](#final-model-summary-model-2)
4. [Final Regression Equation](#final-regression-equation)
5. [Feature Impact Ranking](#feature-impact-ranking)
6. [Scenario Simulation](#scenario-simulation)
7. [Tech Stack](#tech-stack)
8. [Setup and Usage](#setup-and-usage)

## Project Highlights

- **Leak-Safe Data Pipeline:** Applies binary mapping to `yes`/`no` attributes, one-hot encoding to `furnishingstatus` (avoiding the dummy-variable trap), a 70/30 train-test split (381 training / 164 test records), and `MinMaxScaler` fitted strictly on the training set.
- **Iterative Feature Selection:** Combines RFE with Backward Elimination and modular VIF/Tolerance diagnostics (`evaluate_vif`) to prune redundant predictors while retaining explanatory power.
- **Diagnostic Rigor:** Pairs OLS summary statistics with training residual distributions, normality tests (Shapiro-Wilk and D'Agostino $K^2$), test-set actual-vs-predicted scatter plots, and relative coefficient share charts.
- **Inference Utility:** Provides `estimate_property_price`, a schema-safe prediction helper aligned to `lm2.params.index` and the fitted scaler.

## Notebook Workflow

```text
Housing.csv (545 rows, 13 columns)
  └── Data Validation & Encoding (binary map + one-hot)
        └── Exploratory Data Analysis (distributions, boxplots, correlations)
              └── 70/30 Train-Test Split & MinMaxScaler (train-only fit)
                    └── Feature Selection (RFE)
                          └── OLS Modeling, VIF Diagnostics & Backward Elimination (Model 2)
                                └── Residual Analysis (Shapiro-Wilk, D'Agostino K^2)
                                      └── Test-Set Alignment & Visual Evaluation
                                            └── Feature Impact Ranking & Price Calculator
```

1. Data loading, validation, and encoding (`Housing.csv`)
2. Exploratory Data Analysis (distributions, boxplots, and correlation matrix)
3. Train-test split and `MinMaxScaler` normalization
4. Feature selection via RFE
5. OLS modeling, VIF/Tolerance diagnostics, and Backward Elimination (Model 2)
6. Residual analysis (bias metrics, histogram/KDE, Shapiro-Wilk & D'Agostino $K^2$ tests)
7. Test-set feature alignment and prediction execution
8. Visual model evaluation (actual vs. predicted scatter plot)
9. Final model equation and coefficient summary
10. Model explainability (relative weight table and annotated bar chart)
11. Price calculator utility (`estimate_property_price`) and scenario simulation

## Final Model Summary (Model 2)

After removing `bedrooms` during Backward Elimination, all remaining **9 predictors** satisfy $p < 0.05$ and $\text{VIF} < 5$ (ranging from `area`: `4.52` and `mainroad`: `4.26` down to `hotwaterheating`: `1.12`).

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Training Observations | 381 | 70% split |
| Test Observations | 164 | 30% split |
| $R^2$ (Train) | 0.666 | Explains 66.6% of training price variance |
| Adjusted $R^2$ (Train) | 0.658 | Strong parsimony after dropping `bedrooms` |
| $F$-statistic | 82.37 | $p = 6.67 \times 10^{-83}$ |
| Durbin-Watson | 2.107 | No significant serial autocorrelation |
| Condition Number | 10.0 | Well-conditioned design matrix |
| Residual Skew / Kurtosis | 1.044 / 6.938 | Positive right tail driven by high-value listings |

## Final Regression Equation

$$\widehat{\text{Price}} = 2{,}030{,}000 + 2{,}734{,}000\,\text{area} + 2{,}391{,}000\,\text{bathrooms} + 1{,}266{,}000\,\text{stories} + 619{,}600\,\text{mainroad} + 450{,}200\,\text{guestroom} + 1{,}064{,}000\,\text{hotwaterheating} + 820{,}400\,\text{airconditioning} + 772{,}300\,\text{parking} + 753{,}700\,\text{prefarea}$$

## Feature Impact Ranking

Ranked by relative coefficient share across the 9 scaled predictors:

| Rank | Feature | Coefficient | Share (%) | Tier |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `area` | `2.734e+06` | 25.15% | Structural Core |
| 2 | `bathrooms` | `2.391e+06` | 22.00% | Structural Core |
| 3 | `stories` | `1.266e+06` | 11.64% | Structural Core |
| 4 | `hotwaterheating` | `1.064e+06` | 9.79% | Utility & Climate |
| 5 | `airconditioning` | `8.204e+05` | 7.55% | Utility & Climate |
| 6 | `parking` | `7.723e+05` | 7.10% | Access, Parking & Space |
| 7 | `prefarea` | `7.537e+05` | 6.93% | Access, Parking & Space |
| 8 | `mainroad` | `6.196e+05` | 5.70% | Access, Parking & Space |
| 9 | `guestroom` | `4.502e+05` | 4.14% | Access, Parking & Space |

## Scenario Simulation

Comparing two 4,000-unit-area, single-story listings with main-road access and one parking space using `estimate_property_price`:

| Profile | Key Attributes | Estimated Price |
| :--- | :--- | :---: |
| **Profile A (Baseline)** | 1 bathroom, no AC, not in preferred area | `3,427,367.63` |
| **Profile B (Upgraded)** | 2 bathrooms, AC enabled, preferred area | `6,197,018.65` |
| **Value Premium Delta** | Upgrade impact | **`+2,769,651.02` (`+80.80%`)** |

## Tech Stack

- **Language & Core Data:** Python (`numpy`, `pandas`, `scipy`)
- **Modeling & Diagnostics:** `statsmodels`, `scikit-learn`
- **Visualization:** `matplotlib`, `seaborn`

## Setup and Usage

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```
2. Install the required dependencies:
   ```bash
   pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn jupyter
   ```
3. Launch the Jupyter Notebook and run all cells top-to-bottom:
   ```bash
   jupyter notebook
   ```
