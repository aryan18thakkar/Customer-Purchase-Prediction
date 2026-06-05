import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# =========================
# Load Trained Model
# =========================

model = joblib.load("purchase_model.pkl")

# =========================
# Page Settings
# =========================

st.set_page_config(
    page_title="Customer Purchase Prediction",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Customer Purchase Prediction System")
st.markdown("---")

st.subheader("Enter Customer Details")

# =========================
# User Inputs
# =========================

col1, col2 = st.columns(2)

with col1:

    total_amount = st.number_input(
        "Current Purchase Amount",
        min_value=0.0,
        value=500.0
    )

    previous_purchases = st.number_input(
        "Previous Purchases",
        min_value=0,
        value=5
    )

    lifetime_spend = st.number_input(
        "Lifetime Spend",
        min_value=0.0,
        value=3000.0
    )

    days_since_last_purchase = st.number_input(
        "Days Since Last Purchase",
        min_value=0,
        value=30
    )

with col2:

    customer_tenure = st.number_input(
        "Customer Tenure (Days)",
        min_value=1,
        value=365
    )

    country_target_enc = st.number_input(
        "Country Encoding",
        min_value=0.0,
        value=0.50
    )

    kmeans_cluster = st.selectbox(
        "Customer Cluster",
        [0, 1, 2, 3, 4]
    )

# =========================
# Date Features
# =========================

st.subheader("Purchase Date")

purchase_date = st.date_input(
    "Select Purchase Date",
    datetime.today()
)

year = purchase_date.year
month = purchase_date.month
day = purchase_date.day

hour = st.slider(
    "Purchase Hour",
    0,
    23,
    12
)

# =========================
# Feature Engineering
# =========================

avg_spend = lifetime_spend / (previous_purchases + 1)

purchase_frequency = (
    (previous_purchases + 1)
    / (customer_tenure + 1)
)

prev_order_amount = avg_spend

rolling_avg_spend = avg_spend

recency = days_since_last_purchase

frequency = previous_purchases + 1

monetary = lifetime_spend

# =========================
# Predict
# =========================

if st.button("Predict Purchase Probability"):

    input_df = pd.DataFrame([[
        total_amount,
        year,
        month,
        day,
        hour,
        previous_purchases,
        lifetime_spend,
        avg_spend,
        days_since_last_purchase,
        customer_tenure,
        purchase_frequency,
        prev_order_amount,
        rolling_avg_spend,
        country_target_enc,
        kmeans_cluster,
        recency,
        frequency,
        monetary
    ]],

    columns=[
        'total_amount',
        'Year',
        'Month',
        'Day',
        'Hour',
        'PreviousPurchases',
        'LifetimeSpend',
        'AvgSpend',
        'DaysSinceLastPurchase',
        'CustomerTenure',
        'PurchaseFrequency',
        'PrevOrderAmount',
        'RollingAvgSpend',
        'Country_Target_Enc',
        'KMeans_Cluster',
        'Recency',
        'Frequency',
        'Monetary'
    ])

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")

    st.metric(
        "Purchase Probability",
        f"{probability*100:.2f}%"
    )

    if prediction == 1:

        st.success(
            "✅ Customer is likely to purchase again."
        )

    else:

        st.error(
            "❌ Customer is unlikely to purchase again."
        )

    st.subheader("Generated Features")

    st.write({
        "AvgSpend": round(avg_spend, 2),
        "PurchaseFrequency": round(purchase_frequency, 4),
        "Recency": recency,
        "Frequency": frequency,
        "Monetary": monetary
    })