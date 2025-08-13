import streamlit as st
import tensorflow as tf
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import io

st.set_page_config(page_title="Snake Species Classifier", layout="wide")

st.title("Snake Species Classifier")
st.markdown("Upload an image of a snake to classify it as natrix, coronella, or vipera.")

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('Models/YoloV8.h5')
        return model, None
    except Exception as e:
        return None, str(e)

snake_classes = ['natrix', 'coronella', 'vipera']

venomous_info = {
    'natrix': 'Non-Venomous',
    'coronella': 'Non-Venomous',
    'vipera': 'Venomous'
}

model, error = load_model()

if error:
    st.error(f"Error loading model: {error}")
    st.stop()

uploaded_file = st.file_uploader("Choose a snake image...", type=["jpg", "jpeg", "png"])

st.markdown("### Or try a sample image:")

col1, col2, col3 = st.columns(3)

def get_sample_images():
    samples = {
        "natrix": None,
        "coronella": None,
        "vipera": None
    }
    
    base_path = "snakes_dataset"
    
    natrix_dir = os.path.join(base_path, "natrix_images")
    if os.path.exists(natrix_dir):
        files = os.listdir(natrix_dir)
        if files:
            samples["natrix"] = os.path.join(natrix_dir, files[0])
    
    coronella_dir = os.path.join(base_path, "coronella_images")
    if os.path.exists(coronella_dir):
        files = os.listdir(coronella_dir)
        if files:
            samples["coronella"] = os.path.join(coronella_dir, files[0])
    
    vipera_dir = os.path.join(base_path, "vipera_images")
    if os.path.exists(vipera_dir):
        files = os.listdir(vipera_dir)
        if files:
            samples["vipera"] = os.path.join(vipera_dir, files[0])
    
    return samples

sample_images = get_sample_images()

selected_sample = None

if sample_images["natrix"]:
    with col1:
        st.image(sample_images["natrix"], caption="Natrix Sample", width=150)
        if st.button("Use Natrix Sample"):
            selected_sample = sample_images["natrix"]

if sample_images["coronella"]:
    with col2:
        st.image(sample_images["coronella"], caption="Coronella Sample", width=150)
        if st.button("Use Coronella Sample"):
            selected_sample = sample_images["coronella"]

if sample_images["vipera"]:
    with col3:
        st.image(sample_images["vipera"], caption="Vipera Sample", width=150)
        if st.button("Use Vipera Sample"):
            selected_sample = sample_images["vipera"]

image_to_process = None

if uploaded_file is not None:
    image_bytes = uploaded_file.read()
    image_to_process = cv.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv.IMREAD_COLOR)
    st.image(image_bytes, caption="Uploaded Image", use_column_width=True)

elif selected_sample is not None:
    image_to_process = cv.imread(selected_sample)
    st.image(selected_sample, caption="Selected Sample Image", use_column_width=True)

if image_to_process is not None:
    st.markdown("## Prediction Results")
    
    normalized_image = np.expand_dims(cv.resize(cv.cvtColor(image_to_process, cv.COLOR_BGR2RGB), (224, 224)), axis=0)
    
    with st.spinner("Classifying..."): 
        predictions = model.predict(normalized_image)
    
    predicted_class_index = np.argmax(predictions[0])
    predicted_class = snake_classes[predicted_class_index]
    confidence = predictions[0][predicted_class_index] * 100
    
    st.success(f"Predicted Snake: **{predicted_class.upper()}** ({venomous_info[predicted_class]}) with {confidence:.2f}% confidence")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Class Probabilities")
        for i, class_name in enumerate(snake_classes):
            st.write(f"{class_name} ({venomous_info[class_name]}): {predictions[0][i] * 100:.2f}%")
        
        st.markdown("### Venomous Status")
        st.write(f"**{predicted_class.upper()}**: {venomous_info[predicted_class]}")
    
    with col2:
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.bar(snake_classes, [predictions[0][i] * 100 for i in range(len(snake_classes))])
        
        for i, bar in enumerate(bars):
            if i == predicted_class_index:
                bar.set_color('green')
            else:
                bar.set_color('lightgray')
                
        ax.set_title(f"Snake Classification Results: {predicted_class} - {venomous_info[predicted_class]}")
        ax.set_xlabel('Snake Species')
        ax.set_ylabel('Probability (%)')
        ax.set_ylim(0, 100)
        
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{height:.1f}%', ha='center', va='bottom')
        
        st.pyplot(fig)

st.markdown("---")
st.markdown("### About the Model")
st.markdown("""\n- This model classifies snakes into three species: Natrix, Coronella, and Vipera\n- Provides venomous status information for each species\n- The model is a YOLOv8 model trained on snake images\n- Images are resized to 224x224 pixels before classification\n""")

st.markdown("---")
st.markdown("Snake Species Classifier | Created with TensorFlow and Streamlit")