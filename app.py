
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Apex | Smart Car Price Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_resource
def load_artifact():
    return joblib.load(Path(__file__).parent / "model.pkl")

artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
numeric_cols = artifact["numeric_cols"]
categorical_cols = artifact["categorical_cols"]

if "page" not in st.session_state:
    st.session_state.page = "home"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: #08090d;
    color: #f5f5f5;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] {
    background: transparent;
}
#MainMenu, footer {
    visibility: hidden;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}
.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #ff303b;
}
.hero {
    padding: 75px 48px;
    border-radius: 18px;
    background:
      linear-gradient(90deg, rgba(5,6,10,.97) 0%,
      rgba(5,6,10,.82) 48%, rgba(5,6,10,.25) 100%),
      url('https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=1800&q=85');
    background-size: cover;
    background-position: center;
    border: 1px solid #292b32;
    min-height: 440px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.eyebrow {
    color: #ff424c;
    letter-spacing: 4px;
    font-size: 12px;
    font-weight: 700;
}
.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(34px, 5vw, 58px);
    line-height: 1.15;
    margin: 18px 0;
    color: white;
}
.hero p {
    color: #d0d0d5;
    font-size: 16px;
    line-height: 1.8;
    max-width: 540px;
}
.section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 24px;
    font-weight: 700;
    margin: 30px 0 8px;
}
.feature {
    background: #13151b;
    border: 1px solid #292b32;
    border-radius: 12px;
    padding: 23px;
    min-height: 155px;
}
.feature h3 {
    color: #ff424c;
    font-size: 16px;
}
.feature p {
    color: #b8bac3;
    font-size: 14px;
    line-height: 1.6;
}
div.stButton > button {
    background: #ed2634;
    color: white;
    border: 1px solid #ed2634;
    border-radius: 6px;
    padding: 0.72rem 1.5rem;
    font-weight: 700;
    transition: .2s;
}
div.stButton > button:hover {
    background: #b91522;
    border-color: #ff505a;
    color: white;
}
div[data-testid="stForm"] {
    background: #12141a;
    border: 1px solid #30323b;
    border-radius: 12px;
    padding: 24px;
}
div[data-baseweb="input"] input {
    background: #1b1d24;
}
.footer {
    color: #777b86;
    font-size: 12px;
    text-align: center;
    padding: 24px 0;
}
</style>
""", unsafe_allow_html=True)


def show_header():
    left, right = st.columns([3, 1])
    with left:
        st.markdown(
            '<div class="brand">APEX <span style="color:white">AUTOMOTIVE</span></div>',
            unsafe_allow_html=True
        )
    with right:
        st.caption("AI-POWERED VALUATION")


if st.session_state.page == "home":

    show_header()
    st.write("")

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">INTELLIGENCE MEETS PERFORMANCE</div>
        <h1>SMART CAR<br>PRICE PREDICTOR</h1>
        <p>
        Discover an estimated used-car selling price with machine learning.
        Enter vehicle specifications, run the prediction, and explore a
        smarter way to understand car valuations.
        </p>
        <div style="color:#ff424c; font-size:12px; letter-spacing:3px;
                    font-weight:700; margin-top:12px;">
            DATA. INTELLIGENCE. PERFORMANCE.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        if st.button("START PRICE PREDICTION  →", use_container_width=True):
            st.session_state.page = "predict"
            st.rerun()

    st.markdown(
        '<div class="section-title">BUILT FOR SMARTER DECISIONS</div>',
        unsafe_allow_html=True
    )
    st.caption("An AI / Machine Learning university project")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="feature">
            <h3>01 / SMART ESTIMATION</h3>
            <p>Use vehicle details to generate a model-based estimated price.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature">
            <h3>02 / MACHINE LEARNING</h3>
            <p>Random Forest Regression learns patterns from historical car listings.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature">
            <h3>03 / SIMPLE EXPERIENCE</h3>
            <p>A clean interface makes it easy to enter specifications and view results.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown(
        '<div class="footer">POWERED BY PYTHON • SCIKIT-LEARN • STREAMLIT'
        '<br>Estimates are based on historical Indian used-car data.</div>',
        unsafe_allow_html=True
    )


else:
    show_header()

    if st.button("← BACK TO HOME"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown(
        '<div class="section-title">VEHICLE CONFIGURATION</div>',
        unsafe_allow_html=True
    )
    st.caption(
        "Enter the vehicle specifications below to estimate its selling price."
    )

    with st.form("car_details"):
        values = {}

        st.subheader("Vehicle Details")

        for col in features:
            if col in numeric_cols:
                defaults = {
                    "year": (2015, 1990, 2025),
                    "km_driven": (50000, 0, 500000),
                    "mileage": (18.0, 1.0, 50.0),
                    "engine": (1200.0, 100.0, 7000.0),
                    "max_power": (80.0, 1.0, 1000.0),
                    "seats": (5.0, 2.0, 20.0),
                }

                default, minimum, maximum = defaults.get(
                    col, (0.0, 0.0, 1000000.0)
                )

                values[col] = st.number_input(
                    col.replace("_", " ").title(),
                    min_value=float(minimum),
                    max_value=float(maximum),
                    value=float(default),
                    step=1.0,
                    key=col
                )

            elif col in categorical_cols:
                options = {
                    "fuel": [
                        "Diesel", "Petrol", "CNG", "LPG", "Electric"
                    ],
                    "seller_type": [
                        "Individual", "Dealer", "Trustmark Dealer"
                    ],
                    "transmission": ["Manual", "Automatic"],
                    "owner": [
                        "First Owner", "Second Owner", "Third Owner",
                        "Fourth & Above Owner", "Test Drive Car"
                    ],
                    "brand": [
                        "maruti", "hyundai", "honda", "toyota", "tata",
                        "mahindra", "ford", "chevrolet", "renault",
                        "volkswagen", "kia", "bmw", "audi", "other"
                    ],
                }

                choices = options.get(col)

                if choices is None:
                    values[col] = "unknown"
                else:
                    values[col] = st.selectbox(
                        col.replace("_", " ").title(),
                        choices,
                        key=col
                    )

        submitted = st.form_submit_button(
            "PREDICT CAR PRICE",
            use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame([values], columns=features)

        try:
            prediction = float(model.predict(input_df)[0])

            # Fixed approximate exchange rate used by the current project
            INR_TO_PKR = 3.25
            price_pkr = prediction * INR_TO_PKR

            st.markdown("---")
            st.subheader("Estimated Selling Price")
            st.success(f"PKR {price_pkr:,.0f}")

            st.caption(
                "This is an indicative estimate converted from INR using "
                "a fixed approximate rate. The model was trained on Indian "
                "used-car data, so this is not a validated Pakistani-market price."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")

    st.markdown(
        '<div class="footer">APEX AUTOMOTIVE • SMART CAR PRICE PREDICTOR</div>',
        unsafe_allow_html=True
    )
