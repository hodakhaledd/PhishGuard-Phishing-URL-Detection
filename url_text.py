"""Offline normalization and URL-only text features."""

import re
from urllib.parse import urlsplit

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

PREFIX = re.compile(r"^https?://", re.I)
WWW = re.compile(r"^www\.", re.I)
WORDS = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
CHAR_RUNS = re.compile(r"[a-z]+|[0-9]+")


def normalize(url):
    return WWW.sub("", PREFIX.sub("", url.strip()))


def split_url(url):
    try:
        parsed = urlsplit("//" + url)
        return parsed.hostname or "", parsed.path, parsed.query
    except ValueError:
        return "", url, ""


def url_tokens(value):
    url = normalize(value)
    host, path, query = split_url(url)
    for prefix, part in (("h", host), ("s", path + ("?" + query if query else ""))):
        part = part.lower()
        if len(part) > 480:
            part = part[:240] + " " + part[-240:]
        bounded = "^" + part + "$"
        for piece in bounded.split(" "):
            for size in (3, 4, 5):
                for i in range(len(piece) - size + 1):
                    yield prefix + piece[i:i + size]
        for token in WORDS.findall(part):
            yield prefix + ":" + token
        if part:
            yield prefix + "shape:" + CHAR_RUNS.sub(
                lambda match: "D" if match[0][0].isdigit() else "A", part
            )
    if host:
        yield "suffix:" + host.rsplit(".", 1)[-1]
    if not path.strip("/") and not query:
        yield "root"


def text_model():
    return make_pipeline(
        TfidfVectorizer(analyzer=url_tokens, min_df=3, max_features=350_000,
                        sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=20, solver="liblinear", max_iter=150, random_state=42),
    )
