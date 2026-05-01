import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

@st.cache_resource
def load_model(name):
    if name == "CNN":
        model = tf.keras.models.load_model("cnn_model.h5")
    else:
        model = tf.keras.models.load_model("vgg16_model.h5")
    return model


def preprocess(image, model_type):
    if model_type == "CNN":
        image = image.convert("L")
        image = image.resize((28, 28))
        image = np.array(image) / 255.0
        image = np.expand_dims(image, axis=-1)
    else:
        image = image.convert("RGB")
        image = image.resize((224, 224))
        image = tf.keras.applications.vgg16.preprocess_input(np.array(image))
    return np.expand_dims(image, axis=0)


st.title("👕 Fashion MNIST Класифікатор")

model_choice = st.selectbox("Оберіть модель:", ["CNN", "VGG16"])
model = load_model(model_choice)

uploaded_file = st.file_uploader("Завантажте зображення", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Вхідне зображення", use_column_width=True)

    processed = preprocess(image, model_choice)
    prediction = model.predict(processed)[0]

    predicted_class = np.argmax(prediction)

    st.subheader("Результат")
    st.write(class_names[predicted_class])

    probs = {class_names[i]: float(prediction[i]) for i in range(10)}
    st.subheader("Ймовірності")
    st.bar_chart(probs)

st.subheader("Графіки навчання")

try:
    history = tf.keras.models.load_model("cnn_model.h5").history

    if history is not None:
        st.line_chart(history.history["accuracy"])
        st.line_chart(history.history["val_accuracy"])
        st.line_chart(history.history["loss"])
        st.line_chart(history.history["val_loss"])

except:
    st.info("Графіки недоступні")