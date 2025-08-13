import tensorflow as tf
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def predict_snake(image_path):
    if not os.path.exists(image_path):
        print(f"Error: The image file {image_path} does not exist.")
        return
    
    try:
        model = tf.keras.models.load_model('Models/YoloV8.h5')
        print("YOLOv8 model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    snake_classes = ['natrix', 'coronella', 'vipera']
    venomous_info = {
        'natrix': 'Non-Venomous',
        'coronella': 'Non-Venomous',
        'vipera': 'Venomous'
    }
    
    try:
        img = cv.imread(image_path)
        if img is None:
            print(f"Error: Could not read the image file {image_path}")
            return
            
        normalized_image = np.expand_dims(cv.resize(cv.cvtColor(img, cv.COLOR_BGR2RGB), (224, 224)), axis=0)
        
        predictions = model.predict(normalized_image)
        
        predicted_class_index = np.argmax(predictions[0])
        predicted_class = snake_classes[predicted_class_index]
        confidence = predictions[0][predicted_class_index] * 100
        
        print(f"\nPrediction Results:")
        print(f"====================")
        print(f"Predicted Snake: {predicted_class}")
        print(f"Venomous Status: {venomous_info[predicted_class]}")
        print(f"Confidence: {confidence:.2f}%\n")
        
        print("Class Probabilities:")
        for i, class_name in enumerate(snake_classes):
            print(f"{class_name}: {predictions[0][i] * 100:.2f}%")
        
        plt.figure(figsize=(10, 6))
        plt.bar(snake_classes, [predictions[0][i] * 100 for i in range(len(snake_classes))])
        plt.title(f"Snake Classification: {predicted_class} - {venomous_info[predicted_class]} ({confidence:.2f}%)")
        plt.xlabel('Snake Species')
        plt.ylabel('Probability (%)')
        plt.ylim(0, 100)
        
        chart_path = 'prediction_chart.png'
        plt.savefig(chart_path)
        print(f"\nChart saved as {chart_path}")
        
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        plt.title('Input Image')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.bar(snake_classes, [predictions[0][i] * 100 for i in range(len(snake_classes))])
        plt.title(f"Prediction: {predicted_class} - {venomous_info[predicted_class]} ({confidence:.2f}%)")
        plt.xlabel('Snake Species')
        plt.ylabel('Probability (%)')
        plt.ylim(0, 100)
        
        plt.tight_layout()
        plt.savefig('prediction_result.png')
        plt.show()
        
    except Exception as e:
        print(f"Error during prediction: {e}")

def main():
    parser = argparse.ArgumentParser(description='Predict snake species from an image.')
    parser.add_argument('image_path', type=str, help='Path to the snake image for classification')
    args = parser.parse_args()
    
    predict_snake(args.image_path)

if __name__ == "__main__":
    main()