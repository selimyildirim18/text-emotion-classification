# Text Emotion Classification

This project detects the emotion in a short English text with a bidirectional LSTM network. A Streamlit app shows the three most likely emotions with confidence.

## Dataset

Emotion labeled sentences in `train.txt` (not included).

## Results

Accuracy 0.89 on 3,200 held-out samples.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Live demo: https://huggingface.co/spaces/selimyildirim18/Text-Emotion-Classifier
