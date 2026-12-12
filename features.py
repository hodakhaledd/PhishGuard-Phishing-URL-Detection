
import re
import math
import ipaddress
import tldextract

from urllib.parse import urlsplit
from collections import Counter
from functools import lru_cache


FEATURE_NAMES = [
    "url_length",
    "domain_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "num_slashes",
    "num_at",
    "num_question",
    "num_equal",
    "num_percent",
    "num_ampersand",
    "num_underscore",
    "digit_ratio",
    "special_char_ratio",
    "has_ip",
    "num_subdomains",
    "suspicious_keywords",
    "entropy"
]


KEYWORDS = [
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "confirm",
    "password",
    "bank",
    "payment",
    "signin",
    "support",
    "wallet"
]


extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)


def clean_url(url):
    url = str(url).strip()

    url = re.sub(
        r"^https?://", "",
        url,
        flags=re.IGNORECASE
    )

    url = re.sub(
        r"^www\.", "",
        url,
        flags=re.IGNORECASE
    )

    return url


def calculate_entropy(text):

    if not text:
        return 0.0

    counts = Counter(text)
    length = len(text)

    return -sum(
        (count / length) *
        math.log2(count / length)
        for count in counts.values()
    )


def is_ip_address(host):

    try:
        ipaddress.ip_address(host)
        return 1

    except ValueError:
        return 0


@lru_cache(maxsize=200000)
def count_subdomains(host):

    if not host or is_ip_address(host):
        return 0

    result = extractor(host)

    if not result.subdomain:
        return 0

    return len(result.subdomain.split("."))


def extract_features(raw_url):

    url = clean_url(raw_url)

    try:
        parsed = urlsplit("//" + url)

        host = parsed.hostname or ""
        path = parsed.path
        query = parsed.query

    except ValueError:
        host = ""
        path = ""
        query = ""

    length = len(url)
    denominator = max(length, 1)

    num_digits = sum(
        c in "0123456789" for c in url
    )

    num_special = sum(
        not c.isalnum() for c in url
    )

    lower_url = url.lower()

    keyword_count = sum(
        keyword in lower_url
        for keyword in KEYWORDS
    )

    features = {
        "url_length": length,
        "domain_length": len(host),
        "path_length": len(path),
        "query_length": len(query),

        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": num_digits,
        "num_slashes": url.count("/"),
        "num_at": url.count("@"),
        "num_question": url.count("?"),
        "num_equal": url.count("="),
        "num_percent": url.count("%"),
        "num_ampersand": url.count("&"),
        "num_underscore": url.count("_"),

        "digit_ratio": num_digits / denominator,

        "special_char_ratio":
            num_special / denominator,

        "has_ip": is_ip_address(host),

        "num_subdomains":
            count_subdomains(host),

        "suspicious_keywords": keyword_count,

        "entropy": calculate_entropy(url)
    }

    return features
