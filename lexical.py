"""URL-only numeric features. Never fetch a URL or use its dataset source."""

import math
import re
from collections import Counter

import numpy as np

from features import FEATURE_NAMES, extract_features, extractor
from url_text import normalize, split_url

EXTENSION = re.compile(r"\.([a-z0-9]{1,8})$", re.I)
VOWELS = frozenset("aeiou")


def entropy(value):
    size = len(value)
    return -sum((n / size) * math.log2(n / size) for n in Counter(value).values())


def base_row(url):
    features = extract_features(normalize(url))
    return [features[name] for name in FEATURE_NAMES]


def expanded_row(url):
    clean = normalize(url)
    host, path, query = split_url(clean)
    domain = extractor(host).domain.lower()
    sub = extractor(host).subdomain
    suffix = extractor(host).suffix
    parts = [segment for segment in path.split("/") if segment]
    tail = parts[-1] if parts else ""
    extension = EXTENSION.search(tail)
    extra = [
        len(domain), len(sub), len(suffix), entropy(domain), entropy(sub),
        entropy(path), entropy(query), entropy(tail), len(tail), len(parts),
        max(map(len, parts), default=0), sum(c.isdigit() for c in domain),
        sum(c.isdigit() for c in sub), sum(c.isdigit() for c in path),
        sum(c.isupper() for c in path), sum(c in VOWELS for c in domain),
        domain.count("-"), sub.count("-"), path.count("-"), path.count("."),
        path.count("_"), path.count("%"), query.count("="), query.count("&"),
        int(path in ("", "/")), int(bool(query)), int(":" in clean.split("/")[0]),
        int(domain.startswith("xn--")), int("@" in clean.split("/")[0]),
    ]
    extra.extend(int(suffix == item) for item in ("com", "org", "net", "edu", "gov", "io", "info", "ru", "uk", "br", "de", "in", "online", "top", "site", "xyz", "tk", "cf"))
    ending = extension[1].lower() if extension else ""
    extra.extend(int(ending == item) for item in ("html", "htm", "php", "asp", "aspx", "pdf", "jsp", "zip"))
    extra.extend(int(kw in clean.lower()) for kw in (
        "login", "secure", "verify", "account", "bank", "sign", "confirm",
        "auth", "update", "index", "checkout", "support", "access", "redirect", "wp-",
    ))
    return base_row(clean) + extra


def matrix(urls, expanded=False):
    row = expanded_row if expanded else base_row
    return np.asarray([row(url) for url in urls], dtype=np.float32)
