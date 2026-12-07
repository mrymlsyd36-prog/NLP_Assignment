import json
import os
import pickle
import re
import contractions
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="COVID-19 Sentiment Analysis", page_icon="💬")
st.title("COVID-19 Tweets Sentiment Analysis")

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(cleaned_tokens)


@st.cache_resource
def load_artifacts():
    with open("saved_models/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    with open("saved_models/keras_tokenizer.pkl", "rb") as f:
        keras_tok = pickle.load(f)
    with open("saved_models/sequence_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    rnn = load_model("saved_models/rnn_model.keras")
    lstm = load_model("saved_models/lstm_model.keras")

    bert_dir = "saved_models/bert_sentiment_model"
    bert_tok = AutoTokenizer.from_pretrained(bert_dir)
    bert_mod = AutoModelForSequenceClassification.from_pretrained(bert_dir)
    bert_mod.eval()
    return le, keras_tok, cfg["max_len"], rnn, lstm, bert_tok, bert_mod


if not os.path.exists("saved_models"):
    st.error("saved_models folder not found. Run the notebook first.")
    st.stop()

le, keras_tokenizer, max_len, rnn_model, lstm_model, bert_tokenizer, bert_model = load_artifacts()

model_choice = st.selectbox("Choose Model", ["DistilBERT", "LSTM", "SimpleRNN"])
tweet_text = st.text_area("Enter a tweet", "I love this new mask, stay safe everyone! #covid19")

if st.button("Predict"):
    if not tweet_text.strip():
        st.warning("Please enter some text.")
    else:
        if model_choice == "DistilBERT":
            inputs = bert_tokenizer(tweet_text, return_tensors="pt", truncation=True, padding=True, max_length=120)
            with torch.no_grad():
                outputs = bert_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1).numpy()[0]
        else:
            cleaned = clean_text(tweet_text)
            seq = pad_sequences(
                keras_tokenizer.texts_to_sequences([cleaned]),
                maxlen=max_len,
                padding="post",
                truncating="post",
            )
            model = lstm_model if model_choice == "LSTM" else rnn_model
            probs = model.predict(seq, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = le.inverse_transform([pred_idx])[0]
        st.success(f"Prediction: **{pred_label}** ({probs[pred_idx]*100:.1f}%)")
        st.write({cls: round(float(p) * 100, 1) for cls, p in zip(le.classes_, probs)})