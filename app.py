from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
TARGET = "price"
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Housing (1).csv"
MODEL_PATH = ROOT / "model" / "house_price_model.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    return data.drop_duplicates().dropna(subset=FEATURES + [TARGET])


@st.cache_resource
def train_model() -> tuple[LinearRegression, pd.DataFrame, pd.DataFrame]:
    data = load_data()
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model, X_test, y_test


def format_price(value: float) -> str:
    return f"{value:,.0f}"


def validate_inputs(area: float, bedrooms: int, bathrooms: int, stories: int, parking: int) -> str | None:
    if area <= 0:
        return "Area must be greater than zero."
    if bedrooms < 0 or bathrooms < 0 or stories <= 0 or parking < 0:
        return "Use non-negative whole numbers for the property details."
    return None


st.set_page_config(
    page_title="House Price Estimator",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1120px; padding-top: 2rem; }
    .hero {
        padding: 1.8rem 2rem; border-radius: 16px;
        background: linear-gradient(135deg, #166534, #2f7a48);
        color: white; margin-bottom: 1.25rem;
    }
    .hero h1 { color: white; margin-bottom: 0.35rem; }
    .hero p { color: rgba(255,255,255,.9); margin: 0; max-width: 62ch; }
    .result-card {
        min-height: 238px; border: 1px solid #CDD7CF; border-radius: 10px;
        background: white; padding: 1.25rem; box-shadow: 0 1px 2px rgba(23,33,27,.06);
    }
    .result-value { color: #D97706; font-size: 2.25rem; font-weight: 800;
                    letter-spacing: -.03em; margin: 1.5rem 0 .25rem; }
    .meta { color: #68766D; font-size: 0.875rem; }
    .status {
        display: inline-block; border-radius: 999px; background: #E9F4EC;
        color: #166534; padding: .35rem .65rem; font-size: .75rem; font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <div>PROPERTY VALUATION · HOME</div>
      <h1>House Price Estimator</h1>
      <p>Explore an estimated market value from a few key property details.
      Adjust the inputs to see how a home's features shape its valuation.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("🏠 Property details")
    st.caption("Enter the home's specifications to generate an estimate.")

    area = st.number_input("Area (sq ft)", min_value=1.0, value=7420.0, step=50.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, value=4, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=0, value=2, step=1)
    stories = st.number_input("Stories", min_value=1, value=3, step=1)
    parking = st.number_input("Parking spaces", min_value=0, value=2, step=1)

    predict = st.button("Predict price", type="primary", use_container_width=True)

with right:
    st.markdown('<div class="result-card"><span class="status">Ready</span>', unsafe_allow_html=True)
    st.markdown("### Estimated house price")

    if predict:
        error = validate_inputs(float(area), int(bedrooms), int(bathrooms), int(stories), int(parking))
        if error:
            st.error(error)
        else:
            try:
                with st.spinner("Calculating a property estimate…"):
                    model, _, _ = train_model()
                    features = pd.DataFrame([{
                        "area": float(area),
                        "bedrooms": int(bedrooms),
                        "bathrooms": int(bathrooms),
                        "stories": int(stories),
                        "parking": int(parking),
                    }])
                    estimate = float(model.predict(features)[0])
                st.markdown(
                    f'<div class="result-value">Rs. {format_price(estimate)}</div>',
                    unsafe_allow_html=True,
                )
                st.success("Estimate calculated")
            except Exception:
                st.error("The estimate could not be calculated right now. Please try again later.")
    else:
        st.markdown('<div class="meta">Enter the property details and select Predict price to see a result.</div>', unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.subheader("Estimate summary")

summary_left, summary_right = st.columns([1, 1], gap="large")
with summary_left:
    st.markdown("**Property snapshot**")
    snapshot = pd.DataFrame(
        {
            "Detail": ["Area", "Bedrooms", "Bathrooms", "Stories", "Parking"],
            "Value": [f"{int(area):,} sq ft", bedrooms, bathrooms, stories, parking],
        }
    )
    st.dataframe(snapshot, hide_index=True, use_container_width=True)

with summary_right:
    st.markdown("**Model estimate**")
    st.caption("Linear regression model trained from the supplied housing dataset.")

st.caption("For exploratory use only. Estimates are not a formal appraisal or offer.")
