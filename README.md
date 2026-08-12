# ✈️ Airline Customer Satisfaction Prediction Using XGBoost

A machine learning project that predicts **airline passenger satisfaction** using demographic information, travel details, and flight service ratings with the **XGBoost Classifier**.

The goal of this project is to demonstrate how machine learning can be applied to passenger experience data to predict whether a customer is **Satisfied** or **Neutral/Dissatisfied**.

---

## 📌 Overview

Customer satisfaction is an important factor in the airline industry. Passenger feedback contains valuable information about service quality, travel experience, and areas that may influence customer loyalty.

This project uses the **XGBoost classification algorithm** to predict passenger satisfaction based on features such as:

- Passenger demographics
- Customer type
- Travel type
- Travel class
- Flight distance
- In-flight services
- Online services
- Baggage handling
- Cleanliness
- Flight delays
- Other passenger experience ratings

The project includes data preprocessing, categorical feature encoding, model training, prediction, accuracy evaluation, and feature-importance analysis.

---

## 📊 Dataset

**Dataset Source:** [Kaggle – Airline Passenger Satisfaction Dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)

### Dataset Size

| Dataset | Rows | Columns |
|---|---:|---:|
| Training Set       | 103,904 | 25 |
| Test Set           | 25,976  | 25 |

### 🔹 Passenger Information

- Age
- Gender
- Customer Type

### 🔹 Flight Information

- Type of Travel
- Class
- Flight Distance

### 🔹 Service & Experience Features

The dataset contains passenger ratings for several airline services, including:

- Inflight Wi-Fi Service
- Departure/Arrival Time Convenience
- Ease of Online Booking
- Gate Location
- Food and Drink
- Online Boarding
- Seat Comfort
- Inflight Entertainment
- On-board Service
- Leg Room Service
- Baggage Handling
- Check-in Service
- Inflight Service
- Cleanliness

### 🔹 Delay Information

- Departure Delay in Minutes
- Arrival Delay in Minutes

### 🎯 Target Variable

The `satisfaction` column is converted into a binary target:

| Original Value | Encoded Value |
|---|---:|
| `satisfied`                 | `1` |
| `neutral or dissatisfied`   | `0` |

---

## 🛠️ Data Preprocessing

The notebook performs several preprocessing steps before training the model.

### 1. Handling Missing Values

Missing values in `Arrival Delay in Minutes` are replaced using the **median value** of the corresponding dataset.

```
df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].fillna(
    df['Arrival Delay in Minutes'].median()
)

```

The same preprocessing approach is applied to the test dataset.

### 2. Encoding Categorical Variables

Categorical features are converted into numerical features using **One-Hot Encoding** with Pandas `get_dummies()`.

The following columns are encoded:

- `Gender`
- `Customer Type`
- `Type of Travel`
- `Class`

```
df = pd.get_dummies(
    df,
    columns=['Gender', 'Customer Type', 'Type of Travel', 'Class']
)

```

### 3. Target Encoding

The target variable is converted from text labels to binary numerical values:

```
df['satisfaction'] = df['satisfaction'].map({
    'satisfied': 1,
    'neutral or dissatisfied': 0
})

```

### 4. Removing Unnecessary Columns

The following columns are removed before model training:

- `Unnamed: 0`
- `id`
- `satisfaction` from the feature matrix

The `satisfaction` column is retained separately as the target variable.

---

## 🤖 Machine Learning Model

### XGBoost Classifier

The project uses **XGBoost**, an optimized gradient boosting algorithm based on decision trees.

The classifier is initialized with the following parameters:

```
model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

```

### Model Parameters

| Parameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth`    | 5   |
| `random_state` | 42  |

The model is trained using the provided training dataset and then used to generate predictions for both the training and test datasets.

---

## 🔄 Machine Learning Workflow

```
                ┌─────────────────────┐
                │    Airline Dataset  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Data Preprocessing │
                └──────────┬──────────┘
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
     Missing Value Handling       Categorical Encoding
             │                           │
             └─────────────┬─────────────┘
                           ▼
                  Target Encoding
                           │
                           ▼
                 Feature Preparation
                           │
                           ▼
                 XGBoost Classifier
                           │
                    ┌──────┴──────┐
                    ▼             ▼
             Train Prediction   Test Prediction
                    │             │
                    └──────┬──────┘
                           ▼
                   Accuracy Evaluation
                           │
                           ▼
                  Feature Importance

```

---

## 📈 Model Evaluation

The notebook evaluates the trained model using **classification accuracy**.

Predictions are generated for both:

- Training dataset
- Test dataset

The test-set accuracy provides an indication of how well the model performs on unseen passenger data.

The model achieved a **96.34% test accuracy**, while the training accuracy was **96.91%**.

### Results

| Metric | Score |
|---|---:|
| Training Accuracy | **96.91%** |
| Test Accuracy | **96.34%** |

---

## 🔍 Feature Importance

XGBoost provides feature-importance scores that can be used to identify which passenger or service-related features have the greatest influence on the model's predictions.

The notebook visualizes the **Top 10 most important features** using a bar chart.

This analysis can help identify which aspects of the passenger experience are most strongly associated with the model's satisfaction predictions.

---

## 📂 Project Structure

```
Airline-Customer-Satisfaction-XGBoost/
│
├── Airline_Customer_Satisfaction_XGBoost.ipynb
├── train.csv
├── test.csv
├── requirements.txt
└── README.md

```

> The dataset files can be downloaded directly from Kaggle if they are not included in the repository.

---

## 🚀 How to Run

### 1. Clone the Repository

```
git clone https://github.com/suleman-khawaja/Airline-Customer-Satisfaction-XGBoost.git

```

Move into the project directory:

```
cd Airline-Customer-Satisfaction-XGBoost

```

### 2. Download the Dataset

Download the following files from the [Kaggle Airline Passenger Satisfaction Dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction):

```
train.csv
test.csv

```

Place them in the same directory as the Jupyter Notebook.

### 3. Install Dependencies

```
pip install numpy pandas matplotlib scikit-learn xgboost jupyter

```

Or install the dependencies using:

```
pip install -r requirements.txt

```

### 4. Launch Jupyter Notebook

```
jupyter notebook

```

Open:

```
Airline_Customer_Satisfaction_XGBoost.ipynb

```

Run the notebook cells sequentially.

---

## 🧰 Technologies & Libraries

| Technology | Purpose |
|---|---|
| **Python**           | Programming language                      |
| **Pandas**           | Data manipulation and preprocessing       |
| **NumPy**            | Numerical computing                       |
| **Matplotlib**       | Data visualization                        |
| **Scikit-learn**     | Evaluation and machine learning utilities |
| **XGBoost**          | Classification model                      |
| **Jupyter Notebook** | Development environment                   |

---

## 🎯 Project Objectives

This project demonstrates a complete machine learning workflow for a binary classification problem.

### Key objectives:

- Preprocess real-world airline passenger data
- Handle missing values
- Encode categorical variables
- Prepare features for machine learning
- Train an XGBoost classification model
- Evaluate predictions using accuracy
- Analyze feature importance
- Demonstrate an end-to-end machine learning workflow

---

## 💡 Potential Applications

A customer satisfaction prediction system could potentially help airlines:

- Identify factors associated with passenger satisfaction
- Analyze service-quality trends
- Prioritize areas for service improvement
- Understand passenger experience patterns
- Support data-driven customer-experience strategies

---

## ⚠️ Disclaimer

This project is created **strictly for educational and portfolio purposes**.

The code, analysis, and predictions are provided **"as is"** without any guarantees or warranties. The author assumes no responsibility for errors, inaccuracies, or losses resulting from the use or implementation of this project.

---

## 👤 Author

### Muhammad Suleman Khawaja

🎓 Student & Machine Learning Enthusiast

- 💼 [LinkedIn](https://www.linkedin.com/in/msuleman-khawaja/)
- 💻 [GitHub](https://github.com/suleman-khawaja)

---

## ⭐ Support

If you found this project useful or interesting, consider giving the repository a ⭐ on GitHub.
