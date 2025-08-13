import streamlit as st
from streamlit_lottie import st_lottie
import json
import cv2 as cv
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

name = ['natrix', 'coronella', 'vipera']

venomous_info = {
    'natrix': 'Non-Venomous',
    'coronella': 'Non-Venomous',
    'vipera': 'Venomous'
}

model = tf.keras.models.load_model('Models/YoloV8.h5')

def load_lottifiel(filepath:str):
    with open(filepath,'r') as f:return json.load(f)

st_lottie( load_lottifiel("snake.json"),height=440)

uploaded_file = st.file_uploader("Upload an image")
if uploaded_file is not None:
    image_bytes = uploaded_file.read()
    img = cv.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv.IMREAD_COLOR)
    normalized_image = np.expand_dims(cv.resize(cv.cvtColor(img, cv.COLOR_BGR2RGB), (224, 224)), axis=0)
    predictions = model.predict(normalized_image)

    plt.bar([name[0],name[1],name[2]], [predictions[0][0]*100, predictions[0][1]*100, predictions[0][2]*100] )

    predicted_class = name[np.argmax(predictions)]
    plt.title(f"Result is : {predicted_class} - {venomous_info[predicted_class]}")

    plt.savefig("chart.png")
    
    st.image(image_bytes)
    st.image('chart.png')
    
    predicted_class = name[np.argmax(predictions)]
    st.write(f"**Venomous Status**: {venomous_info[predicted_class]}")