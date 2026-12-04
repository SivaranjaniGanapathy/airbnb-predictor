import pickle
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

@st.cache_resource
def load():
    with open("model_artifacts.pkl", "rb") as f:
        A = pickle.load(f)
    return A, shap.TreeExplainer(A['gbm'].named_steps['model'])

A, explainer = load()
gbm_pipe, lin_pipe = A['gbm'], A['lin']
COLUMNS, defaults = A['columns'], A['defaults']
ws_min, ws_max = A['ws_min'], A['ws_max']

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))

landmarks = {'bondi': (-33.8908, 151.2743), 'manly': (-33.7969, 151.2878),
             'coogee': (-33.9199, 151.2589), 'cbd': (-33.8688, 151.2093),
             'darling': (-33.8688, 151.2010)}
highways = [(-33.7167, 151.1167), (-33.7500, 151.0667), (-33.8500, 151.1000),
            (-33.9500, 151.0833), (-33.8000, 150.8500)]
LOCATIONS = {
    'Bondi Beach': (-33.8908, 151.2743), 'Manly': (-33.7969, 151.2878),
    'Coogee': (-33.9199, 151.2589), 'Sydney CBD': (-33.8688, 151.2093),
    'Surry Hills': (-33.8886, 151.2108), 'Newtown': (-33.8977, 151.1793),
    'Chatswood': (-33.7969, 151.1833), 'Parramatta': (-33.8150, 151.0011),
    'Cronulla': (-34.0545, 151.1520), 'Penrith': (-33.7507, 150.6942),
}

st.title("Sydney Airbnb Price Predictor")
st.caption("Replication of Milunovich & Nasrabadi (2026) using 2026 Inside Airbnb data. "
           "Estimates are approximate (test RMSE about AUD 496).")

c1, c2 = st.columns(2)
with c1:
    location = st.selectbox("Location", list(LOCATIONS))
    room_type = st.selectbox("Room type", ['Entire home/apt', 'Private room', 'Hotel room', 'Shared room'])
    accommodates = st.slider("Accommodates (guests)", 1, 16, 4)
    bedrooms = st.slider("Bedrooms", 1, 10, 2)
    bathrooms = st.slider("Bathrooms", 0.5, 7.0, 1.0, 0.5)
with c2:
    beds = st.slider("Beds", 1, 15, 2)
    min_nights = st.slider("Minimum nights", 1, 365, 2)
    has_pool = st.checkbox("Has pool")
    has_fireplace = st.checkbox("Has fireplace")
    superhost = st.checkbox("Superhost")

if st.button("Predict price"):
    lat, lon = LOCATIONS[location]
    x = defaults.copy()
    x['latitude'], x['longitude'] = lat, lon
    x['accommodates'], x['bedrooms'] = accommodates, bedrooms
    x['bathrooms'], x['beds'] = bathrooms, beds
    x['minimum_nights'] = min_nights
    for col, val in [('has_pool', has_pool), ('has_fireplace', has_fireplace),
                     ('host_is_superhost', superhost)]:
        if col in x.index:
            x[col] = int(val)
    for c in [c for c in x.index if c.startswith('room_')]:
        x[c] = 0
    if f'room_{room_type}' in x.index:
        x[f'room_{room_type}'] = 1
    x['dist'] = min(haversine(lat, lon, *p) for p in landmarks.values())
    x['hway_dist'] = min(haversine(lat, lon, *p) for p in highways)
    ws = 100 / (1 + haversine(lat, lon, *landmarks['cbd']))
    x['walkscore_proxy'] = 100 * (ws - ws_min) / (ws_max - ws_min)

    row = pd.DataFrame([x])[COLUMNS]
    m1, m2 = st.columns(2)
    m1.metric("FE Gradient Boosting (best model)", f"AUD {max(0, gbm_pipe.predict(row)[0]):,.0f} / night")
    m2.metric("Linear Regression (baseline)", f"AUD {max(0, lin_pipe.predict(row)[0]):,.0f} / night")

    sv = pd.Series(explainer.shap_values(row)[0], index=row.columns)
    top = sv.reindex(sv.abs().sort_values(ascending=False).index)[:8][::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top.index, top.values, color=['#2E7D32' if v > 0 else '#C62828' for v in top.values])
    ax.set_xlabel('Impact on predicted price (AUD)')
    ax.set_title('Top factors behind this prediction')
    plt.tight_layout()
    st.pyplot(fig)
