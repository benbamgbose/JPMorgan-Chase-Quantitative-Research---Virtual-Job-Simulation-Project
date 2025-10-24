# JPMorgan Chase Quantitative Research - Virtual Job Simulation Project

This repository contains the code for two quantitative analysis projects completed during the JPM QR Virtual Job Simulation.

## Project 1: Natural Gas Storage Contract Pricer

This project builds a model to price a natural gas storage contract. It involves forecasting daily gas prices from limited monthly data and then building a complete cash flow model to determine the contract's value.

* **Dataset:** `Nat_Gas.csv` (Monthly prices from Oct 2020 - Sep 2024).
* **Techniques:** Time-Series Analysis, Cash Flow Modeling, Cubic Spline Interpolation, Seasonal & Trend Regression.
* **Models:**
  * `scipy.interpolate.CubicSpline` (for interpolating prices between known monthly data points).
  * `sklearn.linear_model.LinearRegression` (for extrapolating future prices with seasonal & trend features).
* **Result:** A `price_contract` function that calculates the contract's "fair value" (total P&L) by summing all estimated cash inflows (sales) and outflows (purchases, storage fees, etc.).

## Project 2: Retail Loan Default Risk Modeling

This project involved building machine learning models to predict credit risk for a retail bank. The goals were to predict the Probability of Default (PD) for individual loans and to find the optimal method for binning FICO scores into risk categories.

* **Dataset:** `Task 3 and 4_Loan_Data.csv` (Customer financial data with FICO scores and default status).
* **Task 1: PD & Expected Loss Model**
  * **Techniques:** Supervised Learning, Handling Imbalanced Data (`class_weight='balanced'`), Feature Scaling (`StandardScaler`).
  * **Model:** `sklearn.linear_model.LogisticRegression` (within a `Pipeline`).
  * **Result:** An `get_expected_loss` function that returns the predicted monetary loss (`PD * LGD * EAD`) for a given loan.
* **Task 2: Optimal FICO Binning Analysis**
  * **Techniques:** Supervised vs. Unsupervised Learning, Model-Based Binning, Quantization.
  * **Models Compared:**
    * **Unsupervised (MSE):** `sklearn.cluster.KMeans`.
    * **Supervised (Log-Likelihood proxy):** `sklearn.tree.DecisionTreeClassifier`.
  * **Result:** A "Rating Map" that demonstrated the Decision Tree (supervised) method is far superior for creating predictive risk buckets, as it directly optimizes for separating defaulters from non-defaulters.
