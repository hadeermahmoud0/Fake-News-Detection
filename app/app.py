import streamlit as st
from PIL import Image
from predict import predict

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detection")
st.caption("Multimodal analysis using text + image")

text = st.text_area("News text", height=150)
uploaded = st.file_uploader("News image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, use_container_width=True)

if st.button("Analyze", type="primary"):
    if not text.strip() or not uploaded:
        st.warning("Please enter text and upload an image.")
    else:
        with st.spinner("Analyzing..."):
            result = predict(text, image)
        conf = result["confidence"]
        if result["label"] == "Fake":
            st.error(f"🚨 Fake News ({conf:.0%} confidence)")
        else:
            st.success(f"✅ Real News ({conf:.0%} confidence)")
        st.progress(conf)