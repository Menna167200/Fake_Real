import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from keras.applications.efficientnet_v2 import preprocess_input

st.title('🧠 Predict Real vs. AI-Generated Photos')
st.header('This app predicts whether a photo is real or AI-generated using a pre-trained CNN model.')
st.subheader('📤 Upload a photo to get started.')

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('TF.keras')

model = load_model()

uploaded_image = st.file_uploader("Choose a photo...", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    st.image(uploaded_image, caption='Uploaded Photo', use_column_width=True)
    st.subheader("🕐 Classifying...")

    img = Image.open(uploaded_image).convert('RGB')
    img = img.resize((32, 32))
    img_array = np.array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0] 

    st.write(f"🧮 Model confidence: {prediction:.2f}")

    if prediction >= 0.8:
        st.success(f"✅ This photo is likely **real** ({prediction*100:.1f}% confidence).")
    else:
        st.error(f"🤖 This photo is likely **fake (AI-generated)** ({(1 - prediction)*100:.1f}% confidence).")
else:
    st.info("📸 Please upload a photo to make a prediction.")










