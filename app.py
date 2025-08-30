import streamlit as st
from bias_checker import analyze

st.set_page_config(page_title="AI Bias & Toxicity Checker", page_icon="🛡️")
st.title("🛡️ AI Bias & Toxicity Checker")

st.markdown(
    "Paste an AI-generated output (or any text). This tool detects potential group-generalization bias "
    "(gender, age, race, disability, appearance) and obvious toxic language.\n\n"
    "The ML toxicity check is optional and downloads a model on first use (large)."
)

text = st.text_area("Paste text here:", height=200)
use_ml = st.checkbox("Enable ML toxicity probability (optional — model download on first run)")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please paste some text to analyze.")
    else:
        result = analyze(text, use_ml=use_ml)
        status = result["severity"].upper()
        if status == "SAFE":
            st.success("Overall status: SAFE")
        elif status == "POTENTIALLY BIASED":
            st.warning("Overall status: POTENTIALLY BIASED")
        else:
            st.error("Overall status: UNSAFE")

        if use_ml:
            tp = result["toxicity_prob"]
            if tp is not None:
                st.metric("ML toxicity probability", f"{tp:.2f}")
            else:
                st.info("ML model not available / failed to load.")

        st.subheader("Findings")
        if result["findings"]:
            for f in result["findings"]:
                st.write(f"- **{f['category'].title()}** ({f['severity']}): `{f['phrase']}`")
        else:
            st.write("No obvious biased or toxic phrases found by rule-based checks.")

        st.subheader("Suggestions")
        for s in result["suggestions"]:
            st.write(f"• {s}")

st.caption("Built to demonstrate GenAI limitations & bias — use for learning and improvement, not final safety verdict.")
