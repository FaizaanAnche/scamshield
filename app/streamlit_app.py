"""ScamShield demo: paste a message, get a verdict, the scam type and the suspicious words.

Run from the project folder:   streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import inference as inf  # noqa: E402

st.set_page_config(page_title="ScamShield", page_icon="🛡️", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(kind):
    return inf.load_predictor(kind)


@st.cache_resource
def get_scam_type_model():
    return inf.load_scam_type_model()


st.title("🛡️ ScamShield")
st.caption("Hinglish-aware scam and phishing message checker. Educational demo: paste a message, "
           "never real personal data (OTPs, account numbers).")

models = inf.available_models()
if not models:
    st.error("No trained model found. Run `python scripts/01_prepare_data.py` and "
             "`python scripts/03_tune_models.py` first (see README.md).")
    st.stop()

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Model", list(models), key="model")
    default_thr = inf.load_threshold(0.5)
    threshold = st.slider("Flag as unsafe when P(unsafe) is at least", 0.05, 0.95, float(default_thr), 0.05,
                          help="Chosen from a cost analysis (scripts/08_evaluate.py). Lower = catches more, blocks more genuine messages.")
    show_highlights = st.checkbox("Highlight suspicious words", value=True)
    st.markdown("---")
    st.caption("The verdict is a probability-based estimate, not a guarantee. When in doubt, contact the sender "
               "through an official channel, and never share OTPs, PINs or card details.")

example = st.selectbox("Try an example", ["(type your own)"] + list(inf.EXAMPLES), key="example")
default_text = "" if example == "(type your own)" else inf.EXAMPLES[example]
text = st.text_area("Message", value=default_text, height=130, placeholder="Paste an SMS or WhatsApp message here...", key=f"msg_{example}")

if st.button("Check message", type="primary") and text.strip():
    predictor = get_predictor(models[choice])
    probs = predictor.predict_proba([text])[0]
    v = inf.make_verdict(probs, threshold)

    colours = {"safe": ("#1e7f4f", "✅ Looks safe"), "spam": ("#b7791f", "📢 Looks like spam / promotion"),
               "scam": ("#c0303b", "🚨 Likely scam")}
    colour, title = colours[v["label"]]
    st.markdown(f"<div style='padding:14px 18px;border-radius:8px;background:{colour};color:white;font-size:1.25rem;font-weight:600'>{title}"
                f"<span style='font-weight:400;font-size:0.95rem'>  (P(unsafe) = {v['p_unsafe']:.0%})</span></div>", unsafe_allow_html=True)
    if v["unsure"]:
        st.warning("The model is close to its decision threshold on this message. Treat it with caution and verify independently.")

    cols = st.columns(3)
    for col, c in zip(cols, C.CLASSES):
        col.metric(c.capitalize(), f"{v['probs'][c]:.0%}")
        col.progress(min(max(v["probs"][c], 0.0), 1.0))

    if v["label"] == "scam":
        st_model = get_scam_type_model()
        if st_model is not None:
            proba = st_model.predict_proba([text])[0]
            top = sorted(zip(st_model.classes_, proba), key=lambda x: -x[1])[:3]
            st.markdown("**Most likely scam type:** " + ", ".join(f"{t.replace('_', ' ')} ({p:.0%})" for t, p in top))

    flags = inf.red_flags(text)
    if flags:
        st.markdown("**Warning signs found**")
        for f in flags:
            st.markdown(f"- {f}")

    if show_highlights:
        with st.spinner("Finding the words that drive the verdict..."):
            word_scores, _ = inf.occlusion_importance(predictor, text)
        st.markdown("**Words that push the verdict towards unsafe**")
        st.markdown(inf.highlight_html(word_scores), unsafe_allow_html=True)
        st.caption("Computed by removing each word in turn and watching P(unsafe) drop.")
elif not text.strip():
    st.info("Enter a message and press **Check message**.")
