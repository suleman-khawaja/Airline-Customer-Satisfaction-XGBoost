# ✈️ Airline Customer Satisfaction Prediction using XGBoost

Predicting passenger satisfaction based on flight experience, service ratings, and demographic data using **XGBoost Classifier**.

---

## 📌 Overview
This repository contains a Machine Learning workflow to classify airline passenger experience into **Satisfied** or **Neutral/Dissatisfied**. By identifying key pain points in flight and booking services, airlines can optimize customer experience and boost loyalty.

---

## 📊 Dataset Details
- **Source**: [Kaggle - Airline Passenger Satisfaction Dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- **Dataset Size**: 
  - **Train Set**: 103,904 rows & 25 columns
  - **Test Set**: 25,976 rows & 25 columns
- **Features Include**:
  - **Passenger Info**: Age, Gender, Customer Type (Loyal/Disloyal)
  - **Flight Info**: Type of Travel, Class, Flight Distance
  - **In-flight & Pre-flight Services**: Wifi service, Food & Drink, Seat Comfort, Inflight Entertainment, Baggage Handling, Cleanliness, Delays, etc.
  - **Target Variable**: `satisfaction` (`satisfied` vs `neutral or dissatisfied`)

---

## 🛠️ Data Preprocessing & Pipeline
1. **Handling Missing Values**:
   - Imputed missing values in `Arrival Delay in Minutes` using median imputation for both train and test sets.
2. **Feature Encoding**:
   - Converted categorical variables (`Gender`, `Customer Type`, `Type of Travel`, `Class`) using **One-Hot Encoding** (`pd.get_dummies`).
   - Mapped the target variable `satisfaction`: `satisfied -> 1` and `neutral or dissatisfied -> 0`.
3. **Feature Dropping**:
   - Removed non-predictive columns (`Unnamed: 0`, `id`).

---

## 🚀 Model Architecture & Training
- **Model**: `XGBClassifier` (Gradient Boosted Decision Trees)
- **Hyperparameters**:
  - `n_estimators`: 100
  - `max_depth`: 5
  - `random_state`: 42
- **Training Setup**:
  - Separate train/test datasets used for realistic performance evaluation without data leakage.

---

⚠️ Disclaimer
This repository is created strictly for educational and portfolio presentation purposes only. The analysis, code, and predictions provided herein are provided "as is" without any guarantees or warranties. The author takes no responsibility for any errors, inaccuracies, or losses resulting from the use or implementation of this code. Use it at your own risk.

👤 Author
Muhammad Suleman Khawaja

LinkedIn: msuleman-khawaja

GitHub: suleman-khawaja

## 📈 How to Run
```bash
# Clone the repository
git clone [https://github.com/suleman-khawaja/Airline-Customer-Satisfaction-XGBoost.git](https://github.com/suleman-khawaja/Airline-Customer-Satisfaction-XGBoost.git)

# Install dependencies
pip install numpy pandas matplotlib scikit-learn xgboost

# Run the notebook / script
jupyter notebook


