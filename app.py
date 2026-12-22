import streamlit as st
from PIL import Image, UnidentifiedImageError

from classifier import NEIGHBOURS, classify, load_knn

st.set_page_config(page_title="Animal Classifier", page_icon="🐾")
st.title("🐾 Animal Classifier")
st.write("Upload a photo of an animal to find out which of 90 species it looks like.")

with st.expander("Animals it can recognise"):
    st.write(", ".join(sorted(load_knn()[1])))

uploaded = st.file_uploader("Animal photo", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("This file could not be read as an image.")
    st.stop()

st.image(image, caption="Uploaded photo")
with st.spinner("Classifying..."):
    results = classify(image)

best, share = results[0]
st.success(f"Prediction: **{best}**")
if share < 0.6:
    st.warning("The closest matches disagree, so treat this prediction with caution.")
st.write(f"Closest {NEIGHBOURS} matches:")
for name, value in results:
    st.progress(value, text=f"{name}: {round(value * NEIGHBOURS)} of {NEIGHBOURS}")
