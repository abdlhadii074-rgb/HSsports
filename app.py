
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Car Price Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_artifact():
    model_path = Path(__file__).parent / "model.pkl"
    return joblib.load(model_path)


try:
    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]
    numeric_cols = artifact["numeric_cols"]
    categorical_cols = artifact["categorical_cols"]
except Exception as error:
    st.error(
        "Model load nahi ho saka. Check karo ke model.pkl "
        "aur app.py same GitHub folder mein hain."
    )
    st.code(str(error))
    st.stop()


# Approximate INR-to-PKR conversion.
# This is only an estimate, not a live exchange rate.
INR_TO_PKR = 3.25


# --------------------------------------------------
# CAR IMAGE SEARCH
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def find_car_image(brand, car_model, year):
    search_text = f"{brand} {car_model} {year} car"

    api_url = "https://commons.wikimedia.org/w/api.php"

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": search_text,
        "gsrnamespace": 6,
        "gsrlimit": 10,
        "prop": "imageinfo",
        "iiprop": "url",
        "iiurlwidth": 900,
        "format": "json"
    }

    headers = {
        "User-Agent": "SmartCarPricePredictor/1.0"
    }

    try:
        response = requests.get(
            api_url,
            params=params,
            headers=headers,
            timeout=10
        )
        response.raise_for_status()

        data = response.json()
        pages = data.get("query", {}).get("pages", {})

        for page in pages.values():
            image_info = page.get("imageinfo", [])

            if not image_info:
                continue

            image_data = image_info[0]

            image_url = image_data.get("thumburl")
            if not image_url:
                image_url = image_data.get("url")

            if image_url:
                return image_url

    except Exception:
        return None

    return None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 85% 10%,
                rgba(220, 20, 40, 0.15),
                transparent 30%
            ),
            linear-gradient(135deg, #080808, #121212 60%, #080808);
        color: #f5f5f5;
    }

    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif !important;
        color: #ffffff !important;
    }

    .brand {
        font-family: 'Orbitron', sans-serif;
        font-size: 17px;
        font-weight: 800;
        letter-spacing: 3px;
        color: #ffffff;
    }

    .brand span {
        color: #ff2638;
    }

    .hero {
        padding: 65px 35px;
        border: 1px solid #343434;
        border-radius: 22px;
        background:
            linear-gradient(
                110deg,
                rgba(10, 10, 10, 0.98),
                rgba(38, 8, 12, 0.94)
            );
        text-align: center;
        margin-top: 28px;
        margin-bottom: 25px;
    }

    .hero-tag {
        color: #ff3448;
        letter-spacing: 4px;
        font-size: 12px;
        font-weight: 800;
        margin-bottom: 22px;
    }

    .hero-title {
        font-family: 'Orbitron', sans-serif;
        font-size: clamp(30px, 5vw, 56px);
        line-height: 1.25;
        font-weight: 800;
        color: white;
        margin: 0;
    }

    .hero-title span {
        color: #ff2638;
    }

    .hero-description {
        max-width: 650px;
        margin: 22px auto 0 auto;
        color: #b8b8b8;
        font-size: 16px;
        line-height: 1.8;
    }

    .section-label {
        color: #ff3448;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 3px;
        margin-bottom: 8px;
    }

    .feature-card {
        background: #151515;
        border: 1px solid #303030;
        border-radius: 14px;
        padding: 23px;
        min-height: 150px;
        margin-bottom: 12px;
    }

    .feature-card h3 {
        font-size: 16px !important;
        margin-bottom: 12px;
    }

    .feature-card p {
        color: #b8b8b8;
        font-size: 14px;
        line-height: 1.7;
    }

    .price-card {
        background: linear-gradient(135deg, #21090d, #111111);
        border: 1px solid #ff2638;
        border-radius: 18px;
        padding: 28px;
        margin: 15px 0;
    }

    .price-label {
        color: #c5c5c5;
        font-size: 13px;
        letter-spacing: 2px;
    }

    .price-value {
        color: #ff3448;
        font-family: 'Orbitron', sans-serif;
        font-size: clamp(25px, 4vw, 42px);
        font-weight: 800;
        margin-top: 12px;
        overflow-wrap: anywhere;
    }

    .info-card {
        background: #151515;
        border: 1px solid #303030;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 10px;
    }

    .info-label {
        color: #929292;
        font-size: 12px;
        margin-bottom: 7px;
    }

    .info-value {
        color: #ffffff;
        font-size: 16px;
        font-weight: 700;
        overflow-wrap: anywhere;
    }

    div.stButton > button {
        background: #ff2638;
        color: white;
        border: 1px solid #ff2638;
        border-radius: 9px;
        min-height: 48px;
        font-weight: 800;
        letter-spacing: 1px;
        transition: 0.2s;
    }

    div.stButton > button:hover {
        background: #d91427;
        color: white;
        border: 1px solid #ff5260;
    }

    div[data-testid="stFormSubmitButton"] button {
        background: #ff2638;
        color: white;
        border: 0;
        border-radius: 9px;
        min-height: 48px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #d91427;
        color: white;
    }

    label, .stMarkdown p {
        color: #eeeeee;
    }

    input, textarea {
        color: white !important;
    }

    [data-baseweb="select"] > div {
        background-color: #191919;
        border-color: #383838;
    }

    hr {
        border-color: #303030;
    }

    .footer {
        text-align: center;
        color: #777777;
        font-size: 12px;
        padding-top: 25px;
        margin-top: 35px;
        border-top: 1px solid #292929;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def format_pkr(amount):
    return f"PKR {amount:,.0f}"


def show_vehicle_details(details):
    detail_columns = st.columns(3)

    display_items = [
        ("Brand", details["brand"]),
        ("Model", details["car_model"]),
        ("Year", details["year"]),
        ("Fuel", details["fuel"]),
        ("Transmission", details["transmission"]),
        ("Mileage", f'{details["km_driven"]:,} km'),
        ("Engine", f'{details["engine"]} cc'),
        ("Max Power", f'{details["max_power"]} bhp'),
        ("Seats", details["seats"]),
        ("Owner", details["owner"]),
        ("Seller Type", details["seller_type"]),
        ("Mileage Efficiency", f'{details["mileage"]} km/l'),
    ]

    for index, (label, value) in enumerate(display_items):
        with detail_columns[index % 3]:
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-label">{label}</div>
                    <div class="info-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# --------------------------------------------------
# TOP NAVIGATION
# --------------------------------------------------

nav_left, nav_right = st.columns([3, 1])

with nav_left:
    st.markdown(
        '<div class="brand">SMART<span>CAR</span> PREDICTOR</div>',
        unsafe_allow_html=True
    )

with nav_right:
    if st.button("HOME", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

st.markdown("---")


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if st.session_state.page == "home":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-tag">AI POWERED AUTOMOTIVE SYSTEM</div>
            <div class="hero-title">
                SMART CAR<br>
                <span>PRICE PREDICTOR</span>
            </div>
            <div class="hero-description">
                Discover an estimated used-car value with machine learning.
                Enter your vehicle specifications and get an instant
                prediction through our intelligent prediction system.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    left_space, center, right_space = st.columns([1, 2, 1])

    with center:
        if st.button(
            "START PRICE PREDICTION  →",
            use_container_width=True
        ):
            st.session_state.page = "predict"
            st.rerun()

    st.markdown("")
    st.markdown(
        '<div class="section-label">WHY USE OUR SYSTEM?</div>',
        unsafe_allow_html=True
    )
    st.markdown("## Built for smarter car-price estimates")

    feature_one, feature_two, feature_three = st.columns(3)

    with feature_one:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🤖 AI POWERED</h3>
                <p>
                    A trained machine-learning model analyzes
                    vehicle specifications to estimate a price.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with feature_two:
        st.markdown(
            """
            <div class="feature-card">
                <h3>⚡ QUICK RESULTS</h3>
                <p>
                    Enter your car details and receive a
                    prediction without lengthy calculations.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with feature_three:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🚘 VEHICLE DETAILS</h3>
                <p>
                    Review the specifications you entered
                    alongside your estimated vehicle price.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("")
    st.info(
        "Note: The model was trained using Indian used-car data. "
        "The PKR figure is a rough currency conversion, not a verified "
        "market valuation for Pakistan."
    )


# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif st.session_state.page == "predict":

    st.markdown(
        '<div class="section-label">VEHICLE ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.title("Car Price Prediction")
    st.write(
        "Enter the details of your car below to estimate its price."
    )

    with st.form("car_prediction_form"):

        st.subheader("01 — Basic Information")

        col1, col2 = st.columns(2)

        with col1:
            brand = st.selectbox(
                "Car Brand",
                [
                    "Maruti", "Hyundai", "Honda", "Toyota",
                    "Ford", "Mahindra", "Tata", "Volkswagen",
                    "BMW", "Mercedes-Benz", "Audi", "Kia",
                    "Renault", "Skoda", "Nissan", "Other"
                ]
            )

            car_model = st.text_input(
                "Car Model / Variant",
                placeholder="e.g. Civic, Corolla, Swift"
            )

            year = st.number_input(
                "Manufacturing Year",
                min_value=1990,
                max_value=2026,
                value=2020,
                step=1
            )

        with col2:
            km_driven = st.number_input(
                "Kilometers Driven",
                min_value=0,
                max_value=2000000,
                value=50000,
                step=1000
            )

            fuel = st.selectbox(
                "Fuel Type",
                ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
            )

            transmission = st.selectbox(
                "Transmission",
                ["Manual", "Automatic"]
            )

        st.markdown("---")
        st.subheader("02 — Technical Specifications")

        col3, col4, col5 = st.columns(3)

        with col3:
            mileage = st.number_input(
                "Mileage (km/l)",
                min_value=0.1,
                max_value=100.0,
                value=18.0,
                step=0.5
            )

        with col4:
            engine = st.number_input(
                "Engine (cc)",
                min_value=100,
                max_value=10000,
                value=1200,
                step=100
            )

        with col5:
            max_power = st.number_input(
                "Max Power (bhp)",
                min_value=1.0,
                max_value=2000.0,
                value=80.0,
                step=1.0
            )

        col6, col7 = st.columns(2)

        with col6:
            seats = st.selectbox(
                "Number of Seats",
                [2, 4, 5, 6, 7, 8, 9, 10, 12, 14]
            )

        with col7:
            owner = st.selectbox(
                "Previous Owner",
                [
                    "First Owner",
                    "Second Owner",
                    "Third Owner",
                    "Fourth & Above Owner",
                    "Test Drive Car"
                ]
            )

        seller_type = st.selectbox(
            "Seller Type",
            ["Individual", "Dealer", "Trustmark Dealer"]
        )

        submitted = st.form_submit_button(
            "PREDICT CAR PRICE  →",
            use_container_width=True
        )

    if submitted:

        if not car_model.strip():
            st.error("Please enter your car model.")
        else:
            input_values = {
                "year": int(year),
                "km_driven": int(km_driven),
                "mileage": float(mileage),
                "engine": int(engine),
                "max_power": float(max_power),
                "seats": int(seats),
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "brand": brand
            }

            # Build input using the exact feature order
            # saved with the trained model.
            try:
                input_df = pd.DataFrame(
                    [[input_values[column] for column in features]],
                    columns=features
                )

                prediction_inr = float(
                    model.predict(input_df)[0]
                )

                prediction_pkr = prediction_inr * INR_TO_PKR

                st.session_state.prediction_result = {
                    "details": {
                        **input_values,
                        "car_model": car_model.strip()
                    },
                    "prediction_inr": prediction_inr,
                    "prediction_pkr": prediction_pkr
                }

            except Exception as error:
                st.error(
                    "Prediction nahi ho saki. Model ke feature names "
                    "aur input columns check karne honge."
                )
                st.code(str(error))

    # --------------------------------------------------
    # SHOW PREDICTION RESULT
    # --------------------------------------------------

    result = st.session_state.prediction_result

    if result is not None:

        details = result["details"]

        st.markdown("---")
        st.markdown(
            '<div class="section-label">YOUR RESULTS</div>',
            unsafe_allow_html=True
        )
        st.title("Your Estimated Car Price")

        st.markdown(
            f"""
            <div class="price-card">
                <div class="price-label">ESTIMATED PRICE IN PKR</div>
                <div class="price-value">
                    {format_pkr(result["prediction_pkr"])}
                </div>
                <div style="color:#aaaaaa; margin-top:12px;">
                    Approximate conversion from the model's INR prediction:
                    INR {result["prediction_inr"]:,.0f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.subheader(
            f'{details["brand"]} {details["car_model"]} '
            f'({details["year"]})'
        )

        with st.spinner("Looking for a car image..."):
            car_image = find_car_image(
                details["brand"],
                details["car_model"],
                details["year"]
            )

        if car_image:
            st.image(
                car_image,
                caption=(
                    "Illustrative image found online; "
                    "it may not match the exact variant."
                ),
                use_container_width=True
            )
        else:
            st.info(
                "Car image nahi mili. Aap car ka naam online search "
                "karke image dekh sakte hain."
            )

        st.subheader("Vehicle Specifications")
        show_vehicle_details(details)

        st.warning(
            "Important: This estimate is based on an Indian used-car "
            "dataset and a fixed INR-to-PKR conversion. It should not "
            "be treated as an actual Pakistani market price."
        )

        if st.button(
            "PREDICT ANOTHER CAR",
            use_container_width=True
        ):
            st.session_state.prediction_result = None
            st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        SMART CAR PRICE PREDICTOR |
        MACHINE LEARNING PROJECT |
        BUILT WITH PYTHON & STREAMLIT
    </div>
    """,
    unsafe_allow_html=True
)
