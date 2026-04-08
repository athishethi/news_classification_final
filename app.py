import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Title
st.title("📰 Fake vs Real News Classifier")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Fake_Real_Data.csv")
    return df

# Detect columns automatically
def detect_columns(df):
    text_col = None
    label_col = None

    for col in df.columns:
        if col.lower() in ["text", "content", "news", "article"]:
            text_col = col
        if col.lower() in ["label", "class", "target"]:
            label_col = col

    return text_col, label_col

# Train model
@st.cache_resource
def train_model(df, text_col, label_col):
    X = df[text_col]
    y = df[label_col]

    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    X_vectorized = vectorizer.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_vectorized, y)

    return model, vectorizer

# Load data
try:
    df = load_data()
except:
    st.error("❌ Dataset not found. Keep Fake_Real_Data.csv in same folder.")
    st.stop()

# Detect columns
text_col, label_col = detect_columns(df)

if text_col is None or label_col is None:
    st.error(f"""
    ❌ Could not detect required columns.

    Found columns: {list(df.columns)}

    👉 Make sure your dataset has:
    - Text column (text/content/news)
    - Label column (label/class/target)
    """)
    st.stop()

# Train model
model, vectorizer = train_model(df, text_col, label_col)

# Input
user_input = st.text_area("Enter news text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter text")
    else:
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]

        if prediction == 1:
            st.success("✅ REAL News")
        else:
            st.error("🚨 FAKE News")

# Batch prediction
st.subheader("📂 Batch Prediction")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df_test = pd.read_csv(uploaded_file)

    if text_col not in df_test.columns:
        st.error(f"CSV must contain '{text_col}' column")
    else:
        vectors = vectorizer.transform(df_test[text_col])
        preds = model.predict(vectors)

        df_test["Prediction"] = ["Real" if p == 1 else "Fake" for p in preds]

        st.write(df_test.head())
        st.download_button(
            "Download Results",
            df_test.to_csv(index=False),
            "predictions.csv"
        )
        st.write(df.columns)