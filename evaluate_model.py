import tensorflow as tf
import streamlit as st
from PIL import Image
import numpy as np
import re

model = tf.keras.models.load_model('traffic_classifier.h5')

import json
classes_binding = json.load(open("translator.json"))
classes_descriptions = {}
#print(classes_binding)

file = open("translator_znaki.csv", encoding='utf-8')
 
for i in file:
    parts = i.split(",")
    code = parts[0]
    description = ""
    for i in range(1, len(parts)):
        description = description + parts[i] + ","
    description = description[:-1].strip()
    #print(description)
    classes_descriptions[code] = code + " - " + description.replace("\"", "")

def analyze_image(image):
    image = Image.open(uploaded_file)
    image = image.resize((30,30)) 
    image = np.expand_dims(image, axis=0)
    image = np.array(image) 
    pred=model.predict(image) 
    classes_x=str(np.argmax(pred,axis=1)[0])

    code = classes_binding[classes_x]

    print("Got", code)
    #prepare code
    code = re.sub(r'-B-', '/', code)
    print("Prepared", code)

    resolved_class = classes_descriptions[code]
    return resolved_class

st.title("Analiza zdjęć za pomocą TensorFlow")

uploaded_file = st.file_uploader("Prześlij zdjęcie", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Przesłane zdjęcie', use_column_width=True)

if st.button('Analizuj zdjęcie'):
    if uploaded_file is not None:
        result = analyze_image(uploaded_file)
        st.write(result)
    else:
        st.write("Nie wykryto przesłanego zdjęcia!")