
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="APEX | Smart Car Price Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- LOAD TRAINED MODEL ----------------

@st.cache_resource
def load_artifact():
    return joblib.load(Path(__file__).parent / "model.pkl")


artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
numeric_cols = artifact["numeric_cols"]
categorical_cols = artifact["categorical_cols"]


# ---------------- FIND CAR IMAGE ----------------

@st.cache_data(ttl=3600)
def find_car_image(brand, car_model, year):
    search_text = f"{brand} {car_model} {year} car"

    try:
        response = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": search_text,
                "gsrnamespace": 6,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 1000,
                "format": "json",
            },
            headers={
                "User-Agent": "APEXCarPricePredictor/1.0"
            },
            timeout=12,
        )

        response.raise_for_status()
        pages = response.json().get(
            "query", {}
        ).get("pages", {})

        # Try the most relevant image results first.
        for page in pages.values():
            info = page.get("imageinfo", [])
            if info:
                image_url = (
                    info[0].get("thumburl")
                    or info[0].get("url")
                )
                if image_url:
                    return image_url

    except (requests.RequestException, ValueError, KeyError):
        pass

    return None


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap');

.stApp {
    background: #08090d;
    color: #f5f5f7;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #ff303b;
}

.hero {
    padding: 65px 45px;
    border-radius: 18px;
    border: 1px solid #30313a;
    background:
        linear-gradient(90deg,
        rgba(5,6,10,.97) 0%,
        rgba(5,6,10,.83) 48%,
        rgba(5,6,10,.25) 100%),
        url('https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=1800&q=85');
    background-size: cover;
    background-position: center;
    min-height: 420px;
}

.eyebrow {
    color: #ff424c;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 4px;
}

.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(34px, 5vw, 58px);
    line-height: 1.2;
    color: white;
    margin: 20px 0;
}

.hero p {
    max-width: 550px;
    color: #d0d0d5;
    font-size: 16px;
    line-height: 1.8;
}

.section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 25px;
    font-weight: 700;
    margin: 28px 0 8px;
}

.feature {
    background: #13151b;
    border: 1px solid #292b32;
    border-radius: 12px;
    padding: 23px;
    min-height: 160px;
}

.feature h3 {
    color: #ff424c;
    font-size: 15px;
}

.feature p {
    color: #b8bac3;
    font-size: 14px;
    line-height: 1.7;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #ed2634;
    color: white;
    border: 1px solid #ed2634;
    border-radius: 7px;
    padding: 0.7rem 1rem;
    font-weight: 700;
    min-height: 45px;
    transition: .2s;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #b91522;
    border-color: #ff505a;
    color: white;
}

div[data-testid="stForm"] {
    background: #12141a;
    border: 1px solid #30323b;
    border-radius: 14px;
    padding: 24px;
}

div[data-baseweb="input"] input {
    background: #1b1d24;
}

div[data-baseweb="select"] > div {
    background: #1b1d24;
}

.result-card {
    background: linear-gradient(135deg, #191b22, #101116);
    border: 1px solid #38303a;
    border-radius: 14px;
    padding: 25px;
}

.price-label {
    color: #b9bbc5;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: 700;
}

.price-value {
    color: #ff303b;
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    margin: 12px 0;
    overflow-wrap: anywhere;
}

.footer {
    color: #777b86;
    font-size: 12px;
    text-align: center;
    padding: 28px 0;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

def show_header():
    left, right = st.columns([3, 1])

    with left:
        st.markdown(
            '<div class="brand">APEX <span style="color:white">'
            'AUTOMOTIVE</span></div>',
            unsafe_allow_html=True
        )

    with right:
        st.caption("AI-POWERED VALUATION")


# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


# ==================================================
# PAGE 1: WELCOME / HOME
# ==================================================

if st.session_state.page == "home":

    show_header()
    st.write("")

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">INTELLIGENCE MEETS PERFORMANCE</div>

        <h1>SMART CAR<br>PRICE PREDICTOR</h1>

        <p>
        Discover an estimated used-car selling price with machine learning.
        Enter vehicle specifications, explore the results, and experience
        a smarter approach to car valuation.
        </p>

        <div style="color:#ff424c; font-size:12px;
                    letter-spacing:3px; font-weight:700;">
            DATA. INTELLIGENCE. PERFORMANCE.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    _, center, _ = st.columns([1, 2, 1])

    with center:
        if st.button(
            "START PRICE PREDICTION  →",
            use_container_width=True
        ):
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
            <p>
            Enter vehicle specifications to generate a model-based
            selling-price estimate.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature">
            <h3>02 / MACHINE LEARNING</h3>
            <p>
            Random Forest Regression learns patterns from historical
            used-car listings.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature">
            <h3>03 / VEHICLE SHOWCASE</h3>
            <p>
            View your estimated price alongside vehicle details and
            a relevant car image when available.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        POWERED BY PYTHON • SCIKIT-LEARN • STREAMLIT
        <br>
        Estimates are based on historical Indian used-car data.
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# PAGE 2: VEHICLE INPUT
# ==================================================

elif st.session_state.page == "predict":

    show_header()

    st.write("")

    if st.button("← BACK TO HOME"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown(
        '<div class="section-title">VEHICLE CONFIGURATION</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Enter the vehicle details to generate your estimated price."
    )

    with st.form("car_details"):

        st.subheader("Vehicle Identity")

        display_model = st.text_input(
            "Car Model / Variant",
            placeholder="e.g. Toyota Corolla, Honda Civic"
        )

        st.caption(
            "Enter the model name to help find a relevant car image."
        )

        st.subheader("Technical Specifications")

        values = {}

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
                        "Diesel", "Petrol", "CNG",
                        "LPG", "Electric"
                    ],
                    "seller_type": [
                        "Individual", "Dealer",
                        "Trustmark Dealer"
                    ],
                    "transmission": [
                        "Manual", "Automatic"
                    ],
                    "owner": [
                        "First Owner",
                        "Second Owner",
                        "Third Owner",
                        "Fourth & Above Owner",
                        "Test Drive Car"
                    ],
                    "brand": [
                        "maruti", "hyundai", "honda",
                        "toyota", "tata", "mahindra",
                        "ford", "chevrolet", "renault",
                        "volkswagen", "kia", "bmw",
                        "audi", "other"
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
            "🏎️ PREDICT CAR PRICE",
            use_container_width=True
        )

    # ---------------- PREDICTION ----------------

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=features
        )

        try:
            prediction = float(model.predict(input_df)[0])

            # Fixed approximate INR-to-PKR conversion
            INR_TO_PKR = 3.25
            price_pkr = prediction * INR_TO_PKR

            # Search for a relevant car image
            car_image = find_car_image(
                values.get("brand", "car"),
                display_model.strip(),
                int(values.get("year", 2015))
            )

            st.session_state.prediction_result = {
                "price_pkr": price_pkr,
                "car_image": car_image,
                "model_name": display_model.strip(),
                "values": values.copy(),
            }

        except Exception as error:
            st.error(f"Prediction error: {error}")

    # ---------------- STYLISH RESULT ----------------

    result = st.session_state.prediction_result

    if result is not None:

        st.write("")
        st.markdown("---")

        st.markdown(
            '<div class="section-title">YOUR VEHICLE SHOWCASE</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Your submitted details and machine-learning price estimate."
        )

        left, right = st.columns([1.15, 1])

        with left:

            if result["car_image"]:

                st.image(
                    result["car_image"],
                    use_container_width=True
                )

            else:

                st.markdown("""
                <div class="feature">
                    <h3>VEHICLE IMAGE UNAVAILABLE</h3>
                    <p>
                    We could not find a suitable image right now.
                    Your prediction and vehicle details are still available.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.caption(
                "The image is a relevant search result and may not match "
                "the exact year, trim or variant."
            )

        with right:

            st.markdown("""
            <div class="result-card">
                <div class="price-label">YOUR ESTIMATED PRICE</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<div class="price-value">'
                f'PKR {result["price_pkr"]:,.0f}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f"### {result['model_name'] or 'Selected Vehicle'}"
            )

            v = result["values"]

            st.markdown("#### Vehicle Specifications")

            details = [
                ("Brand", str(v.get("brand", "N/A")).title()),
                ("Model / Variant", result["model_name"] or "Not specified"),
                ("Year", str(v.get("year", "N/A"))),
                ("Fuel", str(v.get("fuel", "N/A"))),
                ("Transmission", str(v.get("transmission", "N/A"))),
                ("Distance Driven", f"{v.get('km_driven', 'N/A')} km"),
                ("Mileage", f"{v.get('mileage', 'N/A')} km/l"),
                ("Engine", f"{v.get('engine', 'N/A')} cc"),
                ("Max Power", str(v.get("max_power", "N/A"))),
                ("Seats", str(v.get("seats", "N/A"))),
                ("Seller Type", str(v.get("seller_type", "N/A"))),
                ("Ownership", str(v.get("owner", "N/A"))),
            ]

            for label, value in details:
                a, b = st.columns([1, 1.3])

                with a:
                    st.caption(label)

                with b:
                    st.write(value)

        st.info(
            "Important: The model was trained on Indian used-car listings. "
            "The displayed PKR amount is an INR prediction converted using "
            "a fixed approximate rate of 3.25, not a validated Pakistani "
            "market price."
        )

        if st.button(
            "🔄 PREDICT ANOTHER CAR",
            use_container_width=True
        ):
            st.session_state.prediction_result = None
            st.rerun()

    st.markdown("""
    <div class="footer">
        APEX AUTOMOTIVE • SMART CAR PRICE PREDICTOR
        <br>
        PYTHON • RANDOM FOREST • STREAMLIT
    </div>
    """, unsafe_allow_html=True)
