from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

@st.cache_resource
def load_artifact():
    return joblib.load(Path(__file__).parent / "model.pkl")

artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
numeric_cols = artifact["numeric_cols"]
categorical_cols = artifact["categorical_cols"]

st.title("🚗 Smart Car Price Prediction")
st.write(
    "Enter the vehicle details to estimate its selling price. "
    "The estimate is based on historical Indian used-car data."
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
                "fuel": ["Diesel", "Petrol", "CNG", "LPG", "Electric"],
                "seller_type": ["Individual", "Dealer", "Trustmark Dealer"],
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
                "model_name": ["other", "swift", "alto", "wagon", "city", "i20", "bolero"]
            }

            choices = options.get(col)

            if choices is None:
                st.caption(
                    f"{col.replace('_', ' ').title()}: "
                    "No preset options available."
                )
                values[col] = "unknown"
            else:
                values[col] = st.selectbox(
                    col.replace("_", " ").title(),
                    choices,
                    key=col
                )

    submitted = st.form_submit_button("Predict Car Price")


if submitted:
    input_df = pd.DataFrame([values], columns=features)

    try:
        prediction = model.predict(input_df)[0]

        # INR se PKR conversion (approximate rate)
        INR_TO_PKR = 3.25
        price_pkr = prediction * INR_TO_PKR

        st.success(
            f"Estimated Car Price: PKR {price_pkr:,.0f}"
        )
        st.caption(
            "Note: Model trained on Indian used-car data. "
            "PKR amount is a converted estimate, not a Pakistani market prediction."
        )

    except Exception as error:
        st.error(f"Prediction error: {error}")
