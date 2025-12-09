# 📊 Loan Approval EDA Analysis

Comprehensive Exploratory Data Analysis (EDA) of credit risk dataset (32,581 records) to uncover patterns in loan default behavior through data cleaning, visualization, and statistical analysis. [file:31]

## 🔍 Project Overview
Performed end-to-end EDA on loan approval dataset analyzing applicant demographics, financial history, and loan characteristics to identify key predictors of default risk (loan_status: Yes/No).

## 📊 Dataset Features (12 columns, 32,581 records)
person_age - person_income - person_homeownership - person_emplength
loan_intent - loan_grade (A-G) - loan_amnt - loan_int_rate
loan_status (Target) - loan_percent_income - cb_person_default_on_file
cb_person_cred_hist_length

## 🔧 Data Cleaning Performed
✅ Handled 895 missing person_emplength values (dropped NaN & 0.0 outliers)
✅ Imputed 3,116 missing loan_int_rate values with median (9.62% missing)
✅ Converted categorical features to lowercase consistency
✅ Final dataset: 0% missing values​

## 📈 EDA Highlights
- **Statistical Summary**: Age (20-144), Income ($4K-$6M), Loan amounts ($500-$35K)
- **Visualizations**: Box plots (7x4 grid), histograms, correlation analysis
- **Data Separation**: Numerical (7 cols) vs Categorical (5 cols) analysis
- **Target Mapping**: loan_status (1→Yes, 0→No) for default analysis

## 🎯 Key Findings
- Successfully cleaned dataset from 10.56% missing to 0%
- Identified data quality issues & outliers in employment length
- Comprehensive visualization of feature distributions & relationships
- Ready for feature engineering & ML model development

## 🛠️ Tech Stack
Python | Pandas | NumPy | Matplotlib | Seaborn | Jupyter Notebook


## 💼 Skills Demonstrated
**Data Cleaning • EDA • Statistical Analysis • Visualization • Outlier Treatment**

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
LoanApproval.ipynb
```

**Author**: Shubham Parmar  
