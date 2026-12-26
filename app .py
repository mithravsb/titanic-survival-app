from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_FILE = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


st.title("Titanic Survival Predictor")
st.write("Choose the passenger details. The estimate updates as you change them.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Upload model.joblib next to app.py.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the package versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 28)
fare = st.slider("Fare paid (pounds)", 0, 512, 15)

if fare == 0:
    st.warning("A fare of 0 is very unusual in this data, so treat the result with care.")

row = pd.DataFrame([[pclass, int(sex == "female"), age, fare]], columns=FEATURES)
chance = model.predict_proba(row)[0][1]

st.metric("Estimated chance of survival", f"{chance:.0%}")
st.progress(float(chance))
st.caption(
    "Decision tree (depth 4) trained on the Titanic passenger data, 77.7% test accuracy. "
    "An educational example, not advice."
)
