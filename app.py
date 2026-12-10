
import streamlit as st
import joblib

# Page configuration
st.set_page_config(
    page_title="Smart Agriculture",
    page_icon="🌱",
    layout="wide"
)

# Load trained ML model
model = joblib.load("crop_recommendation_model.pkl")

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #f1f8e9;
}

h1, h2, h3 {
    color: #1b5e20 !important;
}

p, label, .stMarkdown {
    color: #263238 !important;
}

.stNumberInput label {
    color: #263238 !important;
    font-weight: bold;
}

.stNumberInput input {
    background-color: white !important;
    color: #263238 !important;
}

.stButton button {
    background-color: #2e7d32 !important;
    color: white !important;
    border-radius: 10px;
    font-weight: bold;
    padding: 10px;
}

.result-box {
    background-color: #dcedc8;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.result-box h2 {
    color: #1b5e20 !important;
}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("🌱 Smart Agriculture")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Crop Recommendation", "About Project"]
)

# HOME PAGE
if page == "Home":

    st.title("🌱 Smart Agriculture")
    st.subheader("Crop Recommendation System")

    st.write(
        "Find the most suitable crop based on "
        "your soil nutrients and weather conditions."
    )

    st.info(
        "This project uses Machine Learning "
        "to recommend suitable crops."
    )

# CROP RECOMMENDATION PAGE
elif page == "Crop Recommendation":

    st.title("🌱 Crop Recommendation")
    st.write("Enter your soil and climate information below.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        nitrogen = st.number_input("Nitrogen (N)", min_value=0.0)
        phosphorus = st.number_input("Phosphorus (P)", min_value=0.0)
        potassium = st.number_input("Potassium (K)", min_value=0.0)
        temperature = st.number_input("Temperature (°C)", min_value=0.0)

    with col2:
        humidity = st.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0
        )
        ph = st.number_input(
            "Soil pH", min_value=0.0, max_value=14.0
        )
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0)

    if st.button("🌾 Recommend Crop", use_container_width=True):

        input_data = [[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        ]]

        prediction = model.predict(input_data)

        st.markdown(
            f"""
            <div class="result-box">
                <h2>🌾 Recommended Crop</h2>
                <h1>{str(prediction[0]).title()}</h1>
                <p>Based on the soil and climate information provided.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ABOUT PAGE
elif page == "About Project":

    st.title("📘 About Our Project")

    st.write("""
    **Project Title:** Smart Agriculture Crop Recommendation

    **Domain:** Artificial Intelligence and Data Science

    **Frontend:** Streamlit

    **Backend:** Python

    **Machine Learning Algorithm:** Random Forest Classifier

    **Model:** Trained Crop Recommendation Model

    **Objective:** To recommend suitable crops based on
    Nitrogen, Phosphorus, Potassium, Temperature,
    Humidity, Soil pH and Rainfall.
    """)
