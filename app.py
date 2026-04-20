import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Placement Predictor", layout="wide")

# =========================
# LOAD MODEL (CACHED)
# =========================
@st.cache_resource
def load_models():
    clf_model = joblib.load("artifacts/best_clf_model.pkl")
    reg_model = joblib.load("artifacts/best_reg_model.pkl")
    config    = joblib.load("artifacts/preprocess_config.pkl")

    return clf_model, reg_model, config


clf_model, reg_model, config = load_models()

categorical_features = config["categorical_features"]
numerical_features   = config["numerical_features"]

# =========================
# TITLE
# =========================
st.title("Student Placement & Salary Predictor")
st.markdown("Isi semua data untuk mendapatkan prediksi.")

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("Input Data")

input_data = {}

# ambil sample buat dropdown
df_sample = pd.read_csv("ingested/B.csv")

# =========================
# CATEGORICAL
# =========================
for col in categorical_features:

    if "id" in col.lower():
        continue  # skip student_id

    unique_vals = df_sample[col].dropna().unique().tolist()

    if len(unique_vals) == 0:
        input_data[col] = st.sidebar.text_input(col, key=col)
    else:
        input_data[col] = st.sidebar.selectbox(col, unique_vals, key=col)

# =========================
# NUMERICAL
# =========================
for col in numerical_features:

    col_lower = col.lower()

    if "id" in col_lower:
        continue  # skip student_id

    if col_lower == "cgpa":
        input_data[col] = st.sidebar.slider(col, 1.0, 10.0, 5.0, key=col)

    elif col_lower == "internship_count":
        input_data[col] = st.sidebar.slider(col, 0, 4, 1, key=col)

    elif col_lower == "live_projects":
        input_data[col] = st.sidebar.slider(col, 0, 5, 1, key=col)

    elif col_lower == "certifications":
        input_data[col] = st.sidebar.slider(col, 0, 5, 1, key=col)

    elif col_lower == "work_experience_months":
        input_data[col] = st.sidebar.slider(col, 0, 25, 0, key=col)

    elif col_lower == "backlogs":
        input_data[col] = st.sidebar.slider(col, 0, 5, 0, key=col)

    else:
        input_data[col] = st.sidebar.slider(
            label=f"{col} (0 - 100)",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            key=col
        )

# =========================
# FORM
# =========================
st.subheader("Student Form")

with st.form("prediction_form"):
    submit = st.form_submit_button("Predict")

    if submit:

        # pastikan semua kolom tetap ada (termasuk yang di-skip seperti id)
        all_cols = categorical_features + numerical_features

        for col in all_cols:
            if col not in input_data:
                input_data[col] = 0

        df = pd.DataFrame([input_data])

        placement = clf_model.predict(df)[0]
        salary    = reg_model.predict(df)[0]

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if placement == "Placed":
                st.success(f"Placement: {placement}")
            else:
                st.error(f"Placement: {placement}")

        with col2:
            st.metric("Estimated Salary (LPA)", f"{salary:.2f}")