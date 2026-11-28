
import streamlit as st
import pandas as pd
import joblib
import base64

st.set_page_config(
    page_title="Titanic | Ocean Predictor",
    page_icon="🚢",
    layout="wide"
)

FEATURES = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Load and encode the ocean background video
with open("static/ocean.mp4", "rb") as video_file:
    video_bytes = video_file.read()

video_base64 = base64.b64encode(video_bytes).decode("utf-8")


# FULL-SCREEN OCEAN VIDEO BACKGROUND
st.markdown(f"""
<video autoplay muted loop playsinline id="ocean-background">
    <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
</video>

<div id="ocean-overlay"></div>

<style>
#ocean-background {{
    position: fixed;
    right: 0;
    bottom: 0;
    min-width: 100%;
    min-height: 100%;
    width: 100%;
    height: 100%;
    object-fit: cover;
    z-index: -2;
}}

#ocean-overlay {{
    position: fixed;
    inset: 0;
    background: rgba(3, 17, 32, 0.68);
    z-index: -1;
    pointer-events: none;
}}


/* Brighter and larger typography */


/* Brighter and larger typography */
.stApp {{
    color: #ffffff;
}}

h1 {{
    color: #ffffff !important;
    font-size: 44px !important;
    font-weight: 800 !important;
}}

h2, h3, h4 {{
    color: #ffffff !important;
    font-weight: 700 !important;
}}

p, label, .stMarkdown {{
    color: #f2fbff;
    font-size: 18px;
}}

[data-testid="stWidgetLabel"] p {{
    color: #ffffff !important;
    font-size: 19px !important;
    font-weight: 700 !important;
}}

[data-testid="stMetricValue"] {{
    color: #55f5e5 !important;
    font-size: 38px !important;
}}

.stButton button,
.stFormSubmitButton button {{
    font-size: 19px !important;
    font-weight: 800 !important;
    min-height: 55px;
}}

</style>
""", unsafe_allow_html=True)



# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background: transparent;
    color: #e8f4f8;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

.hero {
    padding: 35px;
    border-radius: 22px;
    text-align: center;
    background: linear-gradient(120deg, #10364b, #07536a);
    border: 1px solid #287b91;
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #c3e8f0;
    font-size: 17px;
}

.panel {
    background: rgba(17, 51, 68, 0.75);
    border: 1px solid #286078;
    border-radius: 18px;
    padding: 25px;
    min-height: 250px;
}

.result {
    background: linear-gradient(135deg, #104b50, #087d78);
    border: 1px solid #35bdb1;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #8baab8;
    padding: 30px;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #00a6a6, #00c6c8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #00dddd;
    color: #06202c;
}

[data-testid="stMetricValue"] {
    color: #46e2d0;
}
</style>
""", unsafe_allow_html=True)


# HERO SECTION
st.markdown("""
<div class="hero">
    <h1>🚢 TITANIC SURVIVAL PREDICTOR</h1>
    <p>Explore the past. Discover the power of Machine Learning.</p>
    <p>Enter passenger details and let our AI model make a prediction.</p>
</div>
""", unsafe_allow_html=True)


# MAIN LAYOUT

# CENTRED PASSENGER INFORMATION
left_space, center, right_space = st.columns([1, 2.5, 1])

with center:
    st.subheader("👤 Passenger Information")
    st.write("Enter the passenger details below.")

    with st.form("passenger_form"):
        pclass = st.selectbox(
            "🎫 Ticket Class",
            [1, 2, 3]
        )

        sex = st.radio(
            "Gender",
            ["Female", "Male"],
            horizontal=True
        )

        age = st.slider(
            "🎂 Passenger Age",
            1, 80, 30
        )

        fare = st.slider(
            "💰 Ticket Fare",
            0, 500, 30
        )

        submitted = st.form_submit_button(
            "🚀 Predict Survival"
        )



# PREDICTION
if submitted:
    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0][1]

        st.divider()
        st.subheader("📊 Prediction Results")

        if prediction == 1:
            st.markdown(f"""
            <div class="result">
                <h2>🟢 Passenger Survived</h2>
                <p>The model predicts that this passenger survived.</p>
                <h1>{probability:.1%}</h1>
                <p>Estimated survival probability</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result">
                <h2>🔴 Passenger Did Not Survive</h2>
                <p>The model predicts that this passenger did not survive.</p>
                <h1>{probability:.1%}</h1>
                <p>Estimated survival probability</p>
            </div>
            """, unsafe_allow_html=True)

        st.progress(float(probability))

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception as error:
        st.error(f"Prediction error: {error}")


# FOOTER
st.markdown("""
<div class="footer">
    🚢 TITANIC SURVIVAL PREDICTOR<br>
    Built with Python • Streamlit • Machine Learning<br><br>
    Educational project. Predictions are estimates, not guarantees.
</div>
""", unsafe_allow_html=True)
