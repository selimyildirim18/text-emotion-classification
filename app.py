import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import streamlit as st
import numpy as np
import pickle
import joblib
import re
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.preprocessing.sequence import pad_sequences
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Emotion Detector")
st.title("Text Emotion Detector")
st.write("Enter a text to detect the emotion behind it.")

REPO = "selimyildirim18/Text-Emotions-CF"

@st.cache_resource
def load_model():
    try:
        weights_path = hf_hub_download(repo_id=REPO, filename="emotion_model.weights.h5")
        tok_path = hf_hub_download(repo_id=REPO, filename="tokenizer.pkl")
        le_path = hf_hub_download(repo_id=REPO, filename="label_encoder.pkl")
        maxlen_path = hf_hub_download(repo_id=REPO, filename="max_len.pkl")
        vocab_path = hf_hub_download(repo_id=REPO, filename="vocab_size.pkl")

        with open(tok_path, "rb") as f:
            tok = pickle.load(f)

        le = joblib.load(le_path)
        MAX_LEN = joblib.load(maxlen_path)
        vocab_sz = joblib.load(vocab_path)
        n_cls = len(le.classes_)

        model = Sequential([
            Input(shape=(MAX_LEN,)),
            Embedding(input_dim=vocab_sz, output_dim=128),
            Bidirectional(LSTM(64)),
            Dropout(0.4),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(n_cls, activation="softmax")
        ])
        model.build((None, MAX_LEN))
        model.load_weights(weights_path)

        return model, tok, le, MAX_LEN

    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None, None, None

with st.spinner("Loading model..."):
    model, tok, le, MAX_LEN = load_model()

def clean_txt(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s

def pred_emo(text: str, top_k: int = 3):
    t = clean_txt(text)
    seq = tok.texts_to_sequences([t])
    x = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    probs = model.predict(x, verbose=0)[0]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return [(le.inverse_transform([i])[0], float(probs[i])) for i in top_idx]

if model is not None:
    txt_in = st.text_area("Enter your text", placeholder="e.g. I feel extremely happy today!", height=120)

    if st.button("Detect Emotion"):
        if not txt_in.strip():
            st.warning("Please enter some text.")
        else:
            res = pred_emo(txt_in.strip(), top_k=3)

            top_emo, top_conf = res[0]

            st.subheader(f"{top_emo.capitalize()}")
            st.progress(top_conf)
            st.metric("Confidence", f"{top_conf*100:.1f}%")

            st.divider()
            st.subheader("Top 3 Predictions")
            for emotion, conf in res:
                col1, col2 = st.columns([1, 3])
                col1.write(f"**{emotion.capitalize()}**")
                col2.progress(conf)

    st.divider()
    st.subheader("Example Texts")
    examples = [
        "I feel extremely happy and grateful today!",
        "I am so angry I can't believe what happened",
        "I'm scared about what's going to happen next",
        "I miss you so much, I love you deeply",
        "I can't believe this happened, I'm shocked!"
    ]
    for ex in examples:
        if st.button(ex):
            res = pred_emo(ex, top_k=3)
            top_emo, top_conf = res[0]
            st.success(f"**{top_emo.capitalize()}** — {top_conf*100:.1f}%")
