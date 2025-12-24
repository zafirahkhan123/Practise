import pandas as pd
import streamlit as st
import joblib

# Page config
st.set_page_config(
    page_title="Spam Detection App",
    page_icon="📧",
    layout="wide"
)

# ---------- Custom CSS ----------
st.markdown("""
<style>
.main {
    background-color: #0e1117;
}

.block-container {
    padding-top: 2rem;
}

.card {
    background-color: #161b22;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
}

.title-text {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #58a6ff;
}

.subtitle {
    text-align: center;
    color: #c9d1d9;
    margin-bottom: 25px;
}

label {
    color: white !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------- Load model ----------
@st.cache_resource
def load_model():
    model_data = joblib.load("spam_detector.joblib")
    return model_data['model'], model_data['vectorizer']

try:
    model, vectorizer = load_model()

    # ---------- Header ----------
    st.markdown("<div class='title-text'>📧 Spam Message Detector</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Detect whether a message is Spam or Not using Naive Bayes</div>", unsafe_allow_html=True)

    # ---------- Main Card ----------
    with st.container():
        st.markdown("<div class='card'>", unsafe_allow_html=True)

        message = st.text_area(
            "✉️ Enter your message below",
            height=120,
            placeholder="Type or paste your message here..."
        )

        col_btn1, col_btn2, col_btn3 = st.columns([1,1,1])
        with col_btn2:
            predict_btn = st.button("🔍 Predict", use_container_width=True)

        if predict_btn:
            if message.strip():
                message = message.lower()
                message_vec = vectorizer.transform([message])
                prediction = model.predict(message_vec)
                probability = model.predict_proba(message_vec)

                st.markdown("---")
                col1, col2 = st.columns(2)

                with col1:
                    if prediction[0] == 'spam':
                        st.error("🚨 This message is likely **SPAM**")
                    else:
                        st.success("✅ This message is **NOT SPAM**")

                with col2:
                    spam_prob = probability[0][1] if model.classes_[1] == 'spam' else probability[0][0]
                    st.metric("📊 Spam Probability", f"{spam_prob*100:.2f}%")

                # Confidence bars
                st.markdown("### 🔐 Confidence Level")
                st.progress(spam_prob, text="Spam")
                st.progress(1 - spam_prob, text="Not Spam")

            else:
                st.warning("⚠️ Please enter a message to check.")

        st.markdown("</div>", unsafe_allow_html=True)

    # ---------- Example Messages ----------
    with st.expander("🗂️ Example Messages"):
        st.markdown("""
**🚨 Spam Examples**
- "Congratulations! You have won a $1,000 Walmart gift card. Click here to claim."
- "URGENT! Your account has been compromised. Reset your password immediately."
- "Get paid to work from home! No experience required."

**✅ Ham Examples**
- "Hey, are we still meeting for lunch tomorrow?"
- "Don't forget to bring the documents for the meeting."
- "Happy Birthday! Wishing you a wonderful day 🎉"
""")

    # ---------- Footer ----------
    st.markdown("---")
    st.markdown(
        "<center>🚀 Developed using <b>Streamlit</b> & <b>Naive Bayes</b></center>",
        unsafe_allow_html=True
    )

except Exception as e:
    st.error(f"""
❌ Error loading model: {e}

Please ensure:
1. 'spam_detector.joblib' exists
2. It contains both model & vectorizer
3. Required packages are installed
""")
    st.stop()
