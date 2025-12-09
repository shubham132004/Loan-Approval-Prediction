# 📌 Loan Approval Prediction – Machine Learning Project
### 🚀 Sprint 3 – End-to-End Model Building

This project focuses on building a complete **Machine Learning pipeline** to predict **loan approval status** using applicant financial, demographic, and credit-related attributes.  
The process includes **EDA, preprocessing, feature engineering, SMOTE balancing, model development, and performance evaluation**.

---

## 📂 Dataset Overview

**Dataset Used:** `cleaned_credit_risk_dataset.csv`

### 🔑 Key Features
- `person_age`  
- `person_income`  
- `person_home_ownership`  
- `loan_intent`, `loan_grade`  
- `loan_amnt`  
- `loan_int_rate`  
- `loan_percent_income`  
- `cb_person_default_on_file`  
- `cb_person_cred_hist_length`  

**Target Variable:**  
- `loan_status` → (`yes`, `no`)

---

## 🧹 Data Preprocessing

The following preprocessing steps were applied:

### ✔ Step 1: Exploratory Data Analysis
- Checked missing values  
- Data type inspection  
- Distribution analysis  
- Class imbalance check  

### ✔ Step 2: Feature Engineering
- Separated numerical & categorical columns  
- Applied **OneHotEncoder** to categorical values  
- Applied **StandardScaler** to numerical features  

### ✔ Step 3: Train-Test Split
- Split ratio: **70% training / 30% testing**

---

## ⚠️ Handling Class Imbalance (SMOTE)

The target variable was highly imbalanced:

<img width="866" height="605" alt="image" src="https://github.com/user-attachments/assets/8709ebf3-f242-4b64-a325-fd1f9075253f" />

### Before SMOTE: Counter({'no': 24713, 'yes': 6808})
#### - Applied **SMOTE** to oversample minority class:

### After SMOTE: Counter({'yes': 17315, 'no': 17315})

This ensures the model trains on equally sized classes for better performance.

---

## 🤖 Machine Learning Models Implemented

The following models were trained and evaluated:

1. **Logistic Regression**
2. **Decision Tree Classifier**
3. **Random Forest Classifier**
4. **Support Vector Machine (SVM)**

### Evaluation Metrics Used:
- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  

---

## 🏆 Best Performing Model

### ⭐ **Random Forest Classifier**

Random Forest achieved the **highest F1-score** and best-balanced performance across metrics after SMOTE balancing.  
It is chosen as the final model for loan approval prediction.

---

## 📊 Visualizations Included

- Countplot of target before & after SMOTE  
- Model performance comparison table  
- Data distributions  
- Confusion matrices  
- Sample predictions  

---

## 🛠 Tech Stack

- **Python**
- **Pandas, NumPy**
- **Matplotlib, Seaborn**
- **Scikit-learn**
- **Imbalanced-Learn (SMOTE)**

---

## 📜 Project Summary

### This project develops a robust Loan Approval Prediction System capable of assisting financial institutions in:

- Reducing loan default risk

- Automating approval workflows

- Improving decision-making accuracy

- The end-to-end pipeline ensures clean preprocessing, balanced learning, and high-performing model selection.

## 🚀 How to Clone & Run the Project
### 📥 Clone the Repository

```
git clone https://github.com/shubham132004/Loan-Approval-Prediction.git
cd loan
```

## 📦 Install Requirements
```
pip install -r req.txt
```

## ▶️ Run the Project
#### If using Jupyter Notebook
```
jupyter notebook


Then open:
Model_Building_loan_approval-Copy1.ipynb
```

📌 Author

Shubham Parmar
