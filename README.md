# Snake Classification

This project uses a YOLOv8 model (YoloV8.h5) to classify snake images into three species:
- Natrix
- Coronella
- Vipera

## Project Structure

- `Models/YoloV8.h5`: The trained YOLOv8 model for snake classification
- `snakes_dataset/`: Directory containing snake images for each species
- `main.py`: Original Streamlit application for snake classification
- `predict_snake.py`: Command-line script for snake classification
- `predict_snake_gui.py`: Enhanced Streamlit GUI for snake classification

## Requirements

Install the required dependencies:

```
pip install -r requirements.txt
```

## How to Use

### Option 1: Command Line Interface

Use the command-line script to classify a single snake image:

```
python predict_snake.py path/to/your/snake_image.jpg
```

This will:
1. Load the YOLOv8 model
2. Process the image
3. Display the classification results
4. Show a visualization of the results
5. Save the prediction chart as `prediction_chart.png` and `prediction_result.png`

### Option 2: Streamlit GUI

Run the Streamlit application for a user-friendly interface:

```
streamlit run predict_snake_gui.py
```

With the GUI, you can:
1. Upload your own snake image
2. Select from sample images
3. View the classification results with probabilities
4. See a visual representation of the prediction

### Original Application

The original Streamlit application can also be run:

```
streamlit run main.py
```

## Model Information

The model (`YoloV8.h5`) is a YOLOv8 model that:
- Takes images of size 224x224 pixels as input
- Outputs probabilities for three snake species
- Was trained on the snake images in the `snakes_dataset` directory

## Dataset

The dataset is organized into three directories:
- `snakes_dataset/natrix_images/`: Contains images of Natrix snakes
- `snakes_dataset/coronella_images/`: Contains images of Coronella snakes
- `snakes_dataset/vipera_images/`: Contains images of Vipera snakes
