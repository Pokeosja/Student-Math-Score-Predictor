import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ------------------------------
# Page configuration
# ------------------------------
st.set_page_config(
    page_title="Math Score Predictor",
    page_icon="📊",
    layout="centered"
)

# ------------------------------
# Title and description
# ------------------------------
st.title("📐 Student Math Score Predictor")
st.markdown("""
Enter a student's demographic and academic details below to predict their **math score**.
The model was trained on a dataset of student performance and uses features like
gender, ethnicity, parental education, lunch type, test prep course, and reading/writing scores.
""")

# ------------------------------
# Load the trained model (cached)
# ------------------------------
@st.cache_resource
def load_model():
    """Load the pre-trained pipeline (includes preprocessor + model)."""
    # Use your saved model filename
    model_path = "best_student_model_Lasso.pkl"
    try:
        pipeline = joblib.load(model_path)
        return pipeline
    except FileNotFoundError:
        st.error(f"Model file not found: {model_path}. Please ensure the file exists in the app directory.")
        st.stop()

pipeline = load_model()

# ------------------------------
# Define input fields
# ------------------------------
st.header("📝 Student Information")

# Use columns for a compact layout
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["female", "male"])
    race_ethnicity = st.selectbox(
        "Race/Ethnicity",
        ["group A", "group B", "group C", "group D", "group E"]
    )
    parental_education = st.selectbox(
        "Parental Level of Education",
        [
            "some high school",
            "high school",
            "some college",
            "associate's degree",
            "bachelor's degree",
            "master's degree"
        ]
    )

with col2:
    lunch = st.selectbox("Lunch Type", ["standard", "free/reduced"])
    test_prep = st.selectbox("Test Preparation Course", ["none", "completed"])
    reading_score = st.slider("Reading Score", min_value=0, max_value=100, value=70, step=1)
    writing_score = st.slider("Writing Score", min_value=0, max_value=100, value=70, step=1)

# ------------------------------
# Prediction button
# ------------------------------
st.markdown("---")
if st.button("🎯 Predict Math Score", type="primary"):
    # Compute derived features that the model expects
    total_score = reading_score + writing_score
    average = total_score / 2

    # Build a DataFrame with all columns the model was trained on
    input_data = pd.DataFrame({
        "gender": [gender],
        "race_ethnicity": [race_ethnicity],
        "parental_level_of_education": [parental_education],
        "lunch": [lunch],
        "test_preparation_course": [test_prep],
        "reading_score": [reading_score],
        "writing_score": [writing_score],
        "total_score": [total_score],
        "average": [average]
    })

    # Make prediction
    prediction = pipeline.predict(input_data)[0]
    rounded_pred = round(prediction, 1)

    # Display result with nice formatting
    st.success(f"### Predicted Math Score: **{rounded_pred}**")
    st.caption("The model uses the input features plus computed `total_score` and `average` to generate this estimate.")

# ------------------------------
# Sidebar with model info
# ------------------------------
st.sidebar.header("ℹ️ About the Model")
st.sidebar.markdown("""
- **Algorithm**: The best‑performing model from a comparison of Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, KNN, and SVR.
- **Preprocessing**: Numerical features (`reading_score`, `writing_score`, `total_score`, `average`) are standardized; categorical features are one‑hot encoded.
- **Training data**: Cleaned student performance dataset with derived `total_score` and `average` features.
- **Performance**: The selected model achieves an R² score of **~0.88** on the test set.
""")

st.sidebar.header("📁 File")
st.sidebar.markdown("Model file: `best_student_model_Lasso.pkl`")