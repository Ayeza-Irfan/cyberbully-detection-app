import os
import re
import joblib
import nltk
import requests
import streamlit as st
import pandas as pd

from nltk.corpus import stopwords

# -----------------------------
# Page config (must be first Streamlit call)
# -----------------------------
st.set_page_config(
    page_title="Cyberbullying Detection",
    page_icon="🛡️",
    layout="centered"
)

# -----------------------------
# Download NLTK resources
# -----------------------------
@st.cache_resource
def load_stopwords():
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords")
    return set(stopwords.words("english"))

STOPWORDS = load_stopwords()

# -----------------------------
# Paths
# -----------------------------

ARTIFACTS_DIR = "artifacts"

MODEL_FILENAME = "best_model_random_forest.joblib"

MODEL_PATH = os.path.join(ARTIFACTS_DIR, MODEL_FILENAME)

# Direct download URL of the model file attached to a GitHub Release.
# Replace <username>/<repo> and the tag with your actual values.
MODEL_URL = (
    "https://github.com/Ayeza-Irfan/cyberbully-detection-app/releases/download/"
    "v1.0-model/best_model_random_forest.joblib"
)

# -----------------------------
# Download the model if it isn't already on disk
# -----------------------------

def download_model_if_missing():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        return

    with st.spinner("Downloading model (first run only)..."):
        response = requests.get(MODEL_URL, stream=True, timeout=60)
        response.raise_for_status()

        tmp_path = MODEL_PATH + ".part"
        with open(tmp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        os.rename(tmp_path, MODEL_PATH)

# -----------------------------
# Load artifacts (cached so this only runs once per session)
# -----------------------------

@st.cache_resource
def load_artifacts():

    download_model_if_missing()

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}' and download failed. "
            f"Check that MODEL_URL points to a valid GitHub Release asset."
        )

    model = joblib.load(MODEL_PATH)

    tfidf = joblib.load(
        os.path.join(ARTIFACTS_DIR, "tfidf_vectorizer.joblib")
    )

    label_encoder = joblib.load(
        os.path.join(ARTIFACTS_DIR, "label_encoder.joblib")
    )

    return model, tfidf, label_encoder


with st.spinner("Loading model..."):
    model, tfidf, label_encoder = load_artifacts()

CLASS_NAMES = list(label_encoder.classes_)

# -----------------------------
# Preprocessing
# -----------------------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\.\S+", " ", text)

    text = re.sub(r"@\w+", " ", text)

    text = re.sub(r"#", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = [
        w
        for w in text.split()
        if w not in STOPWORDS and len(w) > 2
    ]

    return " ".join(tokens)


# -----------------------------
# Prediction
# -----------------------------

def predict(text):

    if not text.strip():
        return {}

    cleaned = clean_text(text)

    vec = tfidf.transform([cleaned])

    if hasattr(model, "predict_proba"):

        probs = model.predict_proba(vec)[0]

        classes = model.classes_

        if not isinstance(classes[0], str):
            classes = label_encoder.inverse_transform(classes)

        return {
            str(c): float(p)
            for c, p in zip(classes, probs)
        }

    pred = model.predict(vec)[0]

    if not isinstance(pred, str):
        pred = label_encoder.inverse_transform([pred])[0]

    return {pred: 1.0}


EXAMPLES = [
    "You are such an idiot.",
    "I hate people like you.",
    "Have a wonderful day!",
    "Go back to your country."
]

# -----------------------------
# UI
# -----------------------------

st.title("🛡️ Cyberbullying Detection")
st.write("Detects Different cyberbullying categories.")

if "input_text" not in st.session_state:
    st.session_state.input_text = ""

st.subheader("Try an example")
example_cols = st.columns(len(EXAMPLES))
for col, example in zip(example_cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.input_text = example

text_input = st.text_area(
    "Input Text",
    value=st.session_state.input_text,
    height=120,
    key="input_text"
)

predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    if not text_input.strip():
        st.warning("Please enter some text to analyze.")
    else:
        results = predict(text_input)

        if results:
            df = (
                pd.DataFrame(
                    {"Category": list(results.keys()), "Probability": list(results.values())}
                )
                .sort_values("Probability", ascending=False)
                .reset_index(drop=True)
            )

            top_category = df.iloc[0]["Category"]
            top_prob = df.iloc[0]["Probability"]

            st.success(f"Predicted category: **{top_category}** ({top_prob:.1%} confidence)")

            st.bar_chart(df.set_index("Category")["Probability"])

            with st.expander("See full probability breakdown"):
                st.dataframe(
                    df.style.format({"Probability": "{:.2%}"}),
                    use_container_width=True,
                    hide_index=True
                )

st.divider()
st.caption(
    "This project is intended for educational purposes and is not designed to be used "
    "as a production content moderation system. Predictions should not be used for "
    "automated moderation decisions without additional evaluation and human oversight."
)