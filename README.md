# PhishGuard

Checks a URL for phishing patterns from its text only. The site is never opened.

## Run

Use Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

From the terminal, without the web page: `python predict.py "https://example.com"`

## Limits

On the held-out test set the model had F1 0.765, recall 68.3% and a 3.8% false alarm rate.
It misses about 32% of phishing URLs, so "Likely legitimate" does not mean safe.
The score is not a calibrated probability.
