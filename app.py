import streamlit as st
import pandas as pd
import pickle


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Personality Predictor",
    page_icon="🧠",
    layout="wide"
)


# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: #1f3c88;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #666666;
    margin-bottom: 30px;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(135deg, #eef4ff, #ffffff);
    border: 1px solid #d8e3ff;
    text-align: center;
    margin-top: 20px;
}

.result-title {
    font-size: 20px;
    color: #555555;
}

.result-value {
    font-size: 36px;
    font-weight: 700;
    color: #1f3c88;
}

.section-title {
    font-size: 22px;
    font-weight: 600;
    color: #1f3c88;
    margin-top: 15px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# LOAD MODEL FILES
# ---------------------------------------------------------

try:

    with open("personality_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    with open("label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

except FileNotFoundError as e:

    st.error(
        f"Required model file not found: {e.filename}. "
        "Make sure all .pkl files are in the same folder as app.py."
    )

    st.stop()


# ---------------------------------------------------------
# LOAD DATASET ONLY TO GET FEATURE NAMES
# ---------------------------------------------------------

try:

    df = pd.read_csv("personality_synthetic_dataset.csv")

except FileNotFoundError:

    st.error(
        "personality_synthetic_dataset.csv not found. "
        "Keep the CSV file in the same folder as app.py."
    )

    st.stop()


# ---------------------------------------------------------
# FEATURES USED DURING MODEL TRAINING
# ---------------------------------------------------------

dropped_columns = [
    "personality_type",
    "emotional_stability",
    "stress_handling",
    "creativity"
]

feature_columns = [
    column
    for column in df.columns
    if column not in dropped_columns
]


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.markdown(
    '<div class="title">🧠 Personality Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict personality type using Logistic Regression'
    '</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("📌 About the Model")

    st.write(
        "This application uses a trained Logistic Regression "
        "model to predict personality type."
    )

    st.divider()

    st.write("**Algorithm**")
    st.write("Logistic Regression")

    st.write("**Preprocessing**")
    st.write("StandardScaler")

    st.write("**Input Features**")
    st.write(len(feature_columns))

    st.divider()

    st.info(
        "Enter values between 0 and 10 for the personality-related "
        "features."
    )


# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

st.markdown(
    '<div class="section-title">📝 Enter Personality Traits</div>',
    unsafe_allow_html=True
)

st.write(
    "Adjust the values below and click **Predict Personality**."
)


# ---------------------------------------------------------
# FORM
# ---------------------------------------------------------

with st.form("personality_form"):

    input_values = {}

    # Split features into two columns
    left_features = feature_columns[:len(feature_columns) // 2]
    right_features = feature_columns[len(feature_columns) // 2:]

    col1, col2 = st.columns(2)

    # ---------------------------------------------
    # LEFT COLUMN
    # ---------------------------------------------

    with col1:

        for feature in left_features:

            label = feature.replace("_", " ").title()

            input_values[feature] = st.slider(
                label,
                min_value=0.0,
                max_value=10.0,
                value=5.0,
                step=0.01
            )

    # ---------------------------------------------
    # RIGHT COLUMN
    # ---------------------------------------------

    with col2:

        for feature in right_features:

            label = feature.replace("_", " ").title()

            input_values[feature] = st.slider(
                label,
                min_value=0.0,
                max_value=10.0,
                value=5.0,
                step=0.01
            )

    st.write("")

    predict_button = st.form_submit_button(
        "🔮 Predict Personality",
        use_container_width=True
    )


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if predict_button:

    # Create DataFrame in EXACT same feature order
    input_df = pd.DataFrame(
        [input_values],
        columns=feature_columns
    )

    try:

        # Scale input using saved scaler
        input_scaled = scaler.transform(input_df)

        # Prediction
        prediction_encoded = model.predict(input_scaled)[0]

        # Convert encoded value back to personality name
        prediction_label = label_encoder.inverse_transform(
            [prediction_encoded]
        )[0]

        # Prediction probabilities
        probabilities = model.predict_proba(input_scaled)[0]

        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.markdown(
            '<div class="result-box">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="result-title">Predicted Personality</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="result-value">{prediction_label}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")

        # -------------------------------------------------
        # PROBABILITY
        # -------------------------------------------------

        st.subheader("📊 Prediction Probability")

        probability_data = []

        for class_value, probability in zip(
            model.classes_,
            probabilities
        ):

            class_name = label_encoder.inverse_transform(
                [class_value]
            )[0]

            probability_data.append({
                "Personality": class_name,
                "Probability": probability
            })

        probability_df = pd.DataFrame(probability_data)

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        )

        # Sort highest probability first
        probability_df = probability_df.sort_values(
            by="Probability",
            ascending=False
        )

        # Display probability bars
        for _, row in probability_df.iterrows():

            personality = row["Personality"]
            probability = row["Probability"]

            st.write(
                f"**{personality} — {probability:.2f}%**"
            )

            st.progress(
                int(round(probability))
            )

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

with st.expander("ℹ️ Model Information"):

    st.write(
        "### Features used by the model"
    )

    st.write(feature_columns)

    st.write(
        "### Features excluded from the model"
    )

    st.write(dropped_columns)

    st.write(
        "### Prediction Pipeline"
    )

    st.code(
        """
User Input
    ↓
DataFrame
    ↓
StandardScaler
    ↓
Logistic Regression
    ↓
Label Encoder
    ↓
Personality Type
        """
    )