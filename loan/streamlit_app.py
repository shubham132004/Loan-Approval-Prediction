# app.py

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

# ---------------------------------------------------------
# 1. Page config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Loan Approval / Credit Risk",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------------------------------
# 2. Load cleaned data (same as notebook)
# ---------------------------------------------------------
@st.cache_data
def load_data():
    # file name from your model-building notebook [file:11]
    df = pd.read_csv("Datasets/cleaned_credit_risk_dataset.csv")
    return df

df = load_data()

# ---------------------------------------------------------
# 3. Build training pipeline (as in Model_Building_loan_approval)
# ---------------------------------------------------------
@st.cache_resource
def build_pipeline(df: pd.DataFrame):
    # X, y as in notebook: target loanstatus, rest are features [file:11]
    y = df["loan_status"]
    X = df[[
        "person_age", "person_income", "person_home_ownership",
        "person_emp_length", "loan_intent", "loan_grade",
        "loan_amnt", "loan_int_rate", "loan_percent_income",
        "cb_person_default_on_file", "cb_person_cred_hist_length"
    ]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.7, random_state=42
    )  # [file:11]

    # Separate numerical and categorical [file:11]
    X_train_num = X_train.select_dtypes(include=["int64", "float64"])
    X_test_num = X_test.select_dtypes(include=["int64", "float64"])
    X_train_cat = X_train.select_dtypes(include="object")
    X_test_cat = X_test.select_dtypes(include="object")

    # Scale numeric features (StandardScaler) [file:11]
    scaler = StandardScaler()
    X_train_num_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_num),
        columns=X_train_num.columns,
        index=X_train_num.index,
    )
    X_test_num_scaled = pd.DataFrame(
        scaler.transform(X_test_num),
        columns=X_test_num.columns,
        index=X_test_num.index,
    )

    # OneHotEncoder on categorical (drop='first', min_frequency=10) [file:11]
    encoder = OneHotEncoder(
        drop="first",
        min_frequency=10,
        handle_unknown="ignore",
        sparse_output=False,
    )
    X_train_cat_ohe = pd.DataFrame(
        encoder.fit_transform(X_train_cat),
        columns=encoder.get_feature_names_out(X_train_cat.columns),
        index=X_train_cat.index,
    )
    X_test_cat_ohe = pd.DataFrame(
        encoder.transform(X_test_cat),
        columns=encoder.get_feature_names_out(X_test_cat.columns),
        index=X_test_cat.index,
    )

    # Concatenate scaled numeric + encoded categorical [file:11]
    X_train_transformed = pd.concat([X_train_num_scaled, X_train_cat_ohe], axis=1)
    X_test_transformed = pd.concat([X_test_num_scaled, X_test_cat_ohe], axis=1)

    # SMOTE to balance classes (After SMOTE yes/no equal) [file:11]
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_transformed, y_train)

    # Train all classifiers as in runallclassifiers() [file:11]
    def train_all_models(X_tr, X_te, y_tr, y_te):
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier(),
            "SVM": SVC(probability=True),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
        }

        results = []
        reports = {}
        cms = {}

        for name, clf in models.items():
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)

            acc = accuracy_score(y_te, y_pred)
            prec = precision_score(y_te, y_pred, average="weighted", zero_division=0)
            rec = recall_score(y_te, y_pred, average="weighted", zero_division=0)
            f1 = f1_score(y_te, y_pred, average="weighted", zero_division=0)

            results.append(
                {
                    "Model": name,
                    "Accuracy": acc,
                    "Precision": prec,
                    "Recall": rec,
                    "F1-Score": f1,
                }
            )
            reports[name] = classification_report(
                y_te, y_pred, output_dict=True
            )
            cms[name] = confusion_matrix(y_te, y_pred)

        results_df = pd.DataFrame(results).sort_values(
            "F1-Score", ascending=False
        ).reset_index(drop=True)

        best_model_name = results_df.iloc[0]["Model"]
        best_clf = models[best_model_name]

        return results_df, best_model_name, best_clf, reports, cms

    results_df, best_name, best_clf, reports, cms = train_all_models(
        X_res, X_test_transformed, y_res, y_test
    )  # [file:11]

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_transformed": X_train_transformed,
        "X_test_transformed": X_test_transformed,
        "X_res": X_res,
        "y_res": y_res,
        "scaler": scaler,
        "encoder": encoder,
        "num_cols": X_train_num.columns.tolist(),
        "cat_cols": X_train_cat.columns.tolist(),
        "results_df": results_df,
        "best_name": best_name,
        "best_model": best_clf,
        "reports": reports,
        "cms": cms,
    }


assets = build_pipeline(df)
scaler = assets["scaler"]
encoder = assets["encoder"]
num_cols = assets["num_cols"]
cat_cols = assets["cat_cols"]
best_model = assets["best_model"]

# ---------------------------------------------------------
# 4. Sidebar navigation
# ---------------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "EDA", "Model Training", "Model Comparison", "Predict Approval"],
)

# ---------------------------------------------------------
# 5. Overview
# ---------------------------------------------------------
if page == "Overview":
    st.title("💳 Loan Approval / Credit Risk Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Project")
        st.write(
            "This app uses your cleaned credit risk dataset to predict loan approval risk "
            "and compare several machine learning models."
        )
        st.write(
            "- Target: **loanstatus** (yes / no)\n"
            "- Numeric: personage, personincome, personemplength, loanamnt, loanintrate, "
            "loanpercentincome, cbpersoncredhistlength\n"
            "- Categorical: personhomeownership, loanintent, loangrade, cbpersondefaultonfile."
        )
    with col2:
        st.markdown("### Data snapshot")
        st.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        st.dataframe(df.head())

    st.markdown("### Loan status distribution")
    st.bar_chart(df["loan_status"].value_counts())

# ---------------------------------------------------------
# 6. EDA
# ---------------------------------------------------------
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")

    st.markdown("### Numerical summary")
    st.dataframe(
        df[
            [
                "person_age",
                "person_income",
                "person_emp_length",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
            ]
        ].describe()
    )  # [file:12]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Numerical distribution")
        num_feature = st.selectbox(
            "Select numeric feature",
            [
                "person_age",
                "person_income",
                "person_emp_length",
                "loan_amnt",
                "loan_int_rate",
                "loan_percent_income",
                "cb_person_cred_hist_length",
            ],
        )
        st.bar_chart(df[num_feature].value_counts().sort_index())

    with col2:
        st.markdown("### Categorical distribution")
        cat_feature = st.selectbox(
            "Select categorical feature",
            ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"],
        )
        st.bar_chart(df[cat_feature].value_counts())

    st.markdown("### Loanstatus vs selected feature")
    feat = st.selectbox(
        "Feature for loanstatus comparison",
        df.columns.drop("loan_status"),
    )
    st.bar_chart(
        df.groupby(feat)["loan_status"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
    )

# ---------------------------------------------------------
# 7. Model Training
# ---------------------------------------------------------
elif page == "Model Training":
    st.title("🤖 Training Pipeline")

    st.markdown("### Steps used (from notebook)")
    st.write(
        "- Train-test split: 70% train, 30% test (random_state=42).\n"
        "- Separate numeric and categorical features.\n"
        "- Scale numeric with StandardScaler.\n"
        "- OneHotEncode categoricals with OneHotEncoder (drop='first', min_frequency=10).\n"
        "- Concatenate scaled numeric + encoded categoricals.\n"
        "- Apply SMOTE to balance yes/no loanstatus.\n"
        "- Train multiple models with evaluation metrics."
    )  # [file:11]

    st.markdown("### Transformed training features (sample)")
    st.dataframe(assets["X_train_transformed"].head())

    st.markdown("### SMOTE-balanced shapes")
    st.write(f"X_res: {assets['X_res'].shape}, y_res: {assets['y_res'].shape}")

# ---------------------------------------------------------
# 8. Model Comparison
# ---------------------------------------------------------
elif page == "Model Comparison":
    st.title("📈 Model Comparison")

    st.markdown("### Metrics on test data")
    st.dataframe(assets["results_df"])

    st.markdown("### Best model")
    st.write(f"Best model by F1-Score: **{assets['best_name']}**")

    model_name = st.selectbox(
        "Select model for detailed report",
        list(assets["reports"].keys()),
        index=list(assets["reports"].keys()).index(assets["best_name"]),
    )

    st.markdown("#### Classification report")
    st.json(assets["reports"][model_name])

    st.markdown("#### Confusion matrix")
    st.write(assets["cms"][model_name])

# ---------------------------------------------------------
# 9. Prediction page
# ---------------------------------------------------------
elif page == "Predict Approval":
    st.title("🔍 Predict Loan Approval Risk")

    st.markdown(
        f"Current deployed model: **{assets['best_name']}** "
        "(using scaling, OneHotEncoder, and SMOTE)."
    )

    with st.form("predict_form"):
        c1, c2 = st.columns(2)

        with c1:
            age = st.number_input("Person Age", min_value=18, max_value=100, value=30)
            income = st.number_input(
                "Person Income", min_value=0, max_value=1_000_000, value=50_000, step=1000
            )
            empl = st.number_input(
                "Employment Length (years)", min_value=0.0, max_value=50.0, value=5.0, step=1.0
            )
            loan_amnt = st.number_input(
                "Loan Amount", min_value=500, max_value=35_000, value=8_000, step=500
            )
            intrate = st.number_input(
                "Interest Rate", min_value=5.0, max_value=25.0, value=11.0, step=0.1
            )
            loan_pct_income = st.number_input(
                "Loan Percent Income", min_value=0.0, max_value=1.0, value=0.15, step=0.01
            )
            cred_hist = st.number_input(
                "Credit History Length", min_value=0, max_value=30, value=5
            )

        with c2:
            home = st.selectbox(
                "Home Ownership", sorted(df["person_home_ownership"].unique())
            )
            intent = st.selectbox(
                "Loan Intent", sorted(df["loan_intent"].unique())
            )
            grade = st.selectbox(
                "Loan Grade", sorted(df["loan_grade"].unique())
            )
            default_file = st.selectbox(
                "Historical Default on File", sorted(df["cb_person_default_on_file"].unique())
            )

        submitted = st.form_submit_button("Predict")

    if submitted:
        single = pd.DataFrame(
            {
                "person_age": [age],
                "person_income": [income],
                "person_home_ownership": [home],
                "person_emp_length": [empl],
                "loan_intent": [intent],
                "loan_grade": [grade],
                "loan_amnt": [loan_amnt],
                "loan_int_rate": [intrate],
                "loan_percent_income": [loan_pct_income],
                "cb_person_default_on_file": [default_file],
                "cb_person_cred_hist_length": [cred_hist],
            }
        )


        # Same preprocessing as training [file:11]
        single_num = single[num_cols]
        single_cat = single[cat_cols]

        single_num_scaled = pd.DataFrame(
            scaler.transform(single_num),
            columns=single_num.columns,
            index=single_num.index,
        )

        single_cat_ohe = pd.DataFrame(
            encoder.transform(single_cat),
            columns=encoder.get_feature_names_out(cat_cols),
            index=single_cat.index,
        )

        # Align with training transformed columns
        train_cat_cols = assets["X_train_transformed"].columns.drop(num_cols)
        single_cat_ohe = single_cat_ohe.reindex(
            columns=train_cat_cols, fill_value=0
        )

        single_final = pd.concat([single_num_scaled, single_cat_ohe], axis=1)

        pred = best_model.predict(single_final)[0]
        if hasattr(best_model, "predict_proba"):
            proba = best_model.predict_proba(single_final)[0][
                list(best_model.classes_).index("yes")
            ]
        else:
            proba = None

        st.markdown("---")
        if pred == "yes":
            if proba is not None:
                st.error(
                    f"Model prediction: **High default risk (loan likely to be non-approved / risky)** "
                    f"(probability of default: {proba:.2f})"
                )
            else:
                st.error("Model prediction: **High default risk**")
        else:
            if proba is not None:
                st.success(
                    f"Model prediction: **Low default risk (loan more likely safe)** "
                    f"(probability of default: {proba:.2f})"
                )
            else:
                st.success("Model prediction: **Low default risk**")

        st.markdown("#### Entered details")
        st.json(single.to_dict(orient="records")[0])
