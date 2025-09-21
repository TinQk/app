
import tensorflow as tf
import streamlit as st
from transformers import TFSegformerForSemanticSegmentation
from data_processing import make_pred, pred_to_softmax, pred_to_argmax

MODEL_PATH = 'segf'

# Load the model
@st.cache_resource # Cache the model to avoid reloading every time the app updates
def load_segformer_model(model_path):
    model = TFSegformerForSemanticSegmentation.from_pretrained(model_path)
    return model

model = load_segformer_model(MODEL_PATH)

# Interface Streamlit
st.title("AHAP Detection Demo")
st.write("Transformer model trained to detect areas of high anchoring potential (AHAPs) in map images, as explained in the third part of my thesis: 'Exploring the potential of landmarks detection to reduce disorientation in pan-scalar maps' (soon to be published).")

uploaded_file = st.file_uploader("Provide a map image to run the model on:", type=["png", "jpg", "jpeg"])


if uploaded_file:
    col1, col2 = st.columns(2)
    with col1:
        st.image(uploaded_file, caption="Original image", width='stretch')
    with col2:
          pred = make_pred(model, uploaded_file)
          softmax = pred_to_softmax(pred)
          argmax = pred_to_argmax(pred)
          st.image(softmax.numpy(), caption="Softmax prediction", width='stretch')



