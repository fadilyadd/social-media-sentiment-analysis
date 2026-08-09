"""Streamlit sentiment app."""
import streamlit as st, pickle

st.title("Social Media Sentiment Analyzer")

@st.cache_resource
def load_model():
    with open("models/sentiment_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

text = st.text_area("Enter text:", "This product is amazing!")
if st.button("Analyze"):
    pred = model.predict([text])[0]
    st.write("Sentiment:", "Positive" if pred == 1 else "Negative")
    st.write("Confidence:", f"{max(model.predict_proba([text])[0])*100:.1f}%")
