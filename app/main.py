from fastapi import FastAPI, File, UploadFile
from fastapi.responses import RedirectResponse
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input 
import numpy as np
import tensorflow as tf
from PIL import Image
from io import BytesIO
import json
import os
import uvicorn
import pandas as pd
import logging

# Interface service
import gradio as gr

# Configure logging
logging.basicConfig(filename='app.log', filemode='w', level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Use CPU only

# Load the initial model
model_path = '/home/spr/SDv4/GSC_mod'
model_bi_path = '/home/spr/SDv3/SI_mod'
model_bi = tf.keras.models.load_model(model_bi_path)
model = tf.keras.models.load_model(model_path)

# Load initial class names
label_path = '/home/spr/SDv4/GSC_label.json'
with open(label_path) as f:
    class_names = json.load(f)

IMG_SIZE = 384  # Image size to adjust

# Preload species models and labels
species_models = {}
species_labels = {}
base_path = '/home/spr/SDv4/species/'
for genus in class_names:
    model_path = f'{base_path}models/{genus}_model'
    label_path = f'{base_path}labels/{genus}_label.json'
    if os.path.exists(model_path) and os.path.exists(label_path):
        species_models[genus] = tf.keras.models.load_model(model_path)
        with open(label_path) as f:
            species_labels[genus] = json.load(f)

# Assuming exclude_genus_species is defined as provided before
exclude_genus_species = ['Carcharodon carcharias', 'Galeocerdo cuvier', 'Rhincodon typus', 'Prionace glauca', 'Carcharias taurus', 'Triaenodon obesus', 'Isurus oxyrinchus']

# Split the exclude_genus_species to just keep the genus part for easier comparison
# exclude_genus = {entry.split()[0] for entry in exclude_genus_species}
# Convert exclude_genus_species to a dict for faster lookup
exclude_genus_species_dict = {genus.split()[0]: genus for genus in exclude_genus_species}

app = FastAPI()  # Define FastAPI application

def classify_image(img_path):
    img = tf.keras.utils.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.utils.img_to_array(img) / 255.0
    predictions = model.predict(np.array([img_array]))[0]
    
    # Get indices of the top 3 predictions
    top_indices = np.argsort(predictions)[-5:][::-1]
    
    # Extract the top genus and its confidence
    top_genus = class_names[top_indices[0]]
    top_genus_confidence = float(predictions[top_indices[0]])
    
    # Prepare for the next 2 likely genera
    next_likely_genera = [(class_names[i], float(predictions[i])) for i in top_indices[0:]]
    
    additional_species_predictions = []
    
    if top_genus not in exclude_genus_species_dict:
        species_model_path = f'/home/spr/SDv4/species/models/{top_genus}_model'
        species_label_path = f'/home/spr/SDv4/species/labels/{top_genus}_label.json'
        if os.path.exists(species_model_path) and os.path.exists(species_label_path):
            species_model = tf.keras.models.load_model(species_model_path)
            with open(species_label_path) as f:
                species_class_names = json.load(f)
            
            index_to_species = {v: k for k, v in species_class_names.items()}
            species_predictions = species_model.predict(np.array([img_array]))[0]
            
            # Process the top species prediction
            sorted_species_indices = np.argsort(species_predictions)[::-1]
            top_species_index = sorted_species_indices[0]
            predicted_species = index_to_species[top_species_index].replace('_', ' ')
            species_confidence = float(species_predictions[top_species_index])
            
            # Generate formatted string for additional species predictions
            for idx in sorted_species_indices[1:]:  # Start from the second most likely prediction
                species_name = index_to_species[idx].replace('_', ' ')
                confidence = float(species_predictions[idx])
                additional_species_predictions.append(f"{species_name}: {confidence:.2%}")
            
            formatted_additional_predictions = "\n".join(additional_species_predictions)
        else:
            predicted_species = f"{top_genus} species"
            species_confidence = top_genus_confidence
            formatted_additional_predictions = "No additional species predictions available."
    else:
        predicted_species = exclude_genus_species_dict[top_genus].replace('_', ' ')
        # predicted_species = top_genus.replace('_', ' ')
        species_confidence = top_genus_confidence
        formatted_additional_predictions = ""
    
    # Format the next 2 likely genera predictions
    formatted_next_genera = "\n".join([f"{genus}: {confidence:.2%}" for genus, confidence in next_likely_genera])
    
    return predicted_species, species_confidence, formatted_additional_predictions, formatted_next_genera


def format_predictions(additional_species_predictions):
    """Format the list of additional species predictions for display."""
    formatted_predictions = "\n".join([
        f"{pred['species']}: {pred['confidence']:.2%}" for pred in additional_species_predictions
    ])
    return formatted_predictions

#    return top_genus, predictions[top_prediction_index]

# @app.get('/')
# def redirect_to_predict_interface():
#     """Redirect to the prediction UI."""
#     return RedirectResponse('/ui/predict')

@app.post('/api/predict')
async def predict_service(file: bytes = File()):
    img_bytes = BytesIO(file)
    img = Image.open(img_bytes)

    # Convert image to RGB if it has an alpha channel
    if img.mode == 'RGBA':
        img = img.convert('RGB')

    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0  # Normalize
    img_array = np.array(img) / 255.0  # Normalize
    img_array_preprocessed = np.expand_dims(img_array, axis=0)  # Add batch dimension
    predictions = model.predict(img_array_preprocessed)
    # Get indices of the top predictions
    top_indices = np.argsort(predictions[0])[-3:][::-1]  # Change to get the top 3 predictions

    # Extract the top genus and its confidence
    top_genus = class_names[top_indices[0]]
    print(top_genus)
    top_genus_confidence = float(predictions[0][top_indices[0]])

    # Prepare for additional likely genera
    next_likely_genera = [(class_names[i], float(predictions[0][i])) for i in top_indices[1:]]

    additional_species_predictions = []

    if top_genus not in exclude_genus_species_dict:
        species_model_path = f'/home/spr/SDv4/species/models/{top_genus}_model'
        species_label_path = f'/home/spr/SDv4/species/labels/{top_genus}_label.json'
        if os.path.exists(species_model_path) and os.path.exists(species_label_path):
            species_model = tf.keras.models.load_model(species_model_path)
            with open(species_label_path) as f:
                species_class_names = json.load(f)
                species_class_names = {v: k for k, v in species_class_names.items()}

            species_predictions = species_model.predict(img_array_preprocessed)
            top_species_index = np.argmax(species_predictions)
            predicted_species = species_class_names[top_species_index].replace('_', ' ')
            species_confidence = float(species_predictions[0][top_species_index])

            # Generate formatted string for additional species predictions
            sorted_species_indices = np.argsort(species_predictions[0])[-3:][::-1]  # Get the top 3 predictions
            for idx in sorted_species_indices[1:]:
                species_name = species_class_names[idx].replace('_', ' ')
                confidence = float(species_predictions[0][idx])
                additional_species_predictions.append(f"{species_name}: {confidence:.2%}<br>")
            
            formatted_additional_predictions = "\n".join(additional_species_predictions)
        else:
            predicted_species = f"{top_genus} species"
            species_confidence = top_genus_confidence
            formatted_additional_predictions = "No additional species predictions available."
    else:
        predicted_species = exclude_genus_species_dict[top_genus].replace('_', ' ')
        species_confidence = top_genus_confidence
        formatted_additional_predictions = ""
    
    # Format the next likely genera predictions
    formatted_next_genera = "\n".join([f"{genus}: {confidence:.2%}<br>" for genus, confidence in next_likely_genera])
    
    return {
        'prediction': predicted_species,
        'confidence': species_confidence,
        'additionalSpeciesPredictions': formatted_additional_predictions,
        'additionalGenusPredictions': formatted_next_genera
    }

@app.post('/api/sharkdetectorR')
async def predict_service(file: bytes = File()):
    img_bytes = BytesIO(file)
    img = Image.open(img_bytes).resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0  # Normalize
    img_array_expanded = np.expand_dims(img_array, axis=0)
    bi_prediction = model_bi.predict(np.array([img_array]))[0]
    is_shark_confidence = bi_prediction[1]  # Confidence that it is a shark
    not_shark_confidence = bi_prediction[0]  # Confidence that it is not a shark

    # Apply threshold to the 'not a shark' prediction
    if is_shark_confidence < 0.989:
        # If the model predicts 'not a shark'
        return {
            'shark': False, 
            'genus_name': "none",
            'species_name': "none", 
            'shark_confidence': float(is_shark_confidence),
            'genus_confidence': float(0),
            'species_confidence': float(0)
        }

    predictions = model.predict(np.array([img_array]))[0]
    top_index = np.argmax(predictions)
    top_genus = class_names[top_index]
    top_genus_confidence = float(predictions[top_index])
    print(top_genus)
    if top_genus in species_models:
        species_model = species_models[top_genus]
        species_class_names = species_labels[top_genus]
        if top_genus=="Carcharhinus":
            img_array_expanded = np.expand_dims(img_array, axis=0)
            processed_image = preprocess_input(img_array_expanded)
            species_predictions = species_model.predict(processed_image)[0]
        else:
            species_predictions = species_model.predict(np.array([img_array]))[0]
            # Process the top species prediction
        index_to_species = {v: k for k, v in species_class_names.items()}
        sorted_species_indices = np.argsort(species_predictions)[::-1]
        top_species_index = sorted_species_indices[0]
        print(top_species_index)
        predicted_species = index_to_species[top_species_index].replace('_', ' ')
        species_confidence = float(species_predictions[top_species_index])
    elif top_genus in exclude_genus_species_dict:
        # Use the full species name from the exclude_genus_species_dict
        predicted_species = exclude_genus_species_dict[top_genus].replace('_', ' ')
        species_confidence = top_genus_confidence
    else:
        predicted_species = f"{top_genus} species"
        species_confidence = top_genus_confidence
    return {
        'shark': True, 
        'genus_name': top_genus,
        'species_name': predicted_species, 
        'shark_confidence': float(is_shark_confidence),  # Convert to Python float
        'genus_confidence': float(top_genus_confidence),  # Convert to Python float
        'species_confidence': float(species_confidence)  # Convert to Python float
    }


# Modify the Gradio function output to accommodate the additional predictions
io = gr.Interface(
    fn=classify_image, 
    inputs=gr.Image(type="filepath"), 
    outputs=[
        gr.Textbox(label="Top Species"), 
        gr.Textbox(label="Top Confidence"), 
        gr.Textbox(label="Additional Species Predictions Within Genus"),
        gr.Textbox(label="Additional Genus Predictions")
    ],
    allow_flagging="never"
)

# Mount Gradio app to FastAPI
app = gr.mount_gradio_app(app, io, path="/ui/predict")

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
