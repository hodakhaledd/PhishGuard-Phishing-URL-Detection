"""Run with: streamlit run app.py"""

import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st


HERE = Path(__file__).resolve().parent
MANIFEST = Path(os.environ.get("PHISHGUARD_MANIFEST", HERE / "release" / "manifest.json"))
st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="centered")
st.title("PhishGuard")
st.write("Check a URL for phishing patterns. PhishGuard analyzes the text without opening the site.")


@st.cache_resource
def load_release(path, version):
    from serving import Ensemble, NEURAL, Predictor

    manifest = json.loads(path.read_text(encoding="utf-8"))
    if any(c["name"] in NEURAL for c in manifest["components"]):
        import torch

        torch.set_num_threads(1)
    components = [Predictor(c["name"], path.parent / c["file"]) for c in manifest["components"]]
    model = Ensemble(components, [c["weight"] for c in manifest["components"]])
    return model, manifest


if not MANIFEST.is_file():
    st.error("The PhishGuard model release is missing. Restore the release directory next to app.py.")
    st.stop()

with st.form("url_check"):
    raw = st.text_input("URL", value="", placeholder="https://example.com", max_chars=4096)
    submitted = st.form_submit_button("Analyze URL", type="primary")

if submitted:
    candidate = raw.strip()
    try:
        has_http_scheme = candidate.lower().startswith(("http://", "https://"))
        parsed = urlsplit(candidate if has_http_scheme else "//" + candidate)
        host = parsed.hostname
        valid = bool(host and len(candidate) <= 4096 and
                     not any(ch.isspace() or ord(ch) < 32 for ch in candidate) and
                     (has_http_scheme or not re.match(r"^[a-z][a-z0-9+.-]*://", candidate, re.I)))
    except ValueError:
        valid = False
    if not valid:
        st.warning("Enter a hostname or an HTTP(S) URL.")
    else:
        from serving import score_url

        model, manifest = load_release(MANIFEST, MANIFEST.stat().st_mtime_ns)
        score = score_url(model, candidate)
        threshold = manifest["threshold"]
        if score >= threshold:
            st.error("Likely phishing")
        else:
            st.success("Likely legitimate")
        st.metric("Phishing confidence score", f"{score:.1%}")
        st.caption(f"Decision threshold {threshold:.1%}. The model score is uncalibrated.")
