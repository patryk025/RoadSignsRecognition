import glob
import os
from datetime import datetime
from io import *

import pandas as pd
import streamlit as st
import torch
from PIL import Image

# Inicjalizacja zmiennej do przechowywania logów.
if 'debug_text' not in st.session_state:
    st.session_state.debug_text = ''

debug_log = st.empty()
table_log = st.empty()
debug2_log = st.empty()
datatables = []

detection_model_path = 'yolov5/runs/train/yolo_road_det/weights/best.pt'

def writeDebug():
    parts = st.session_state.debug_text.split("[datatable]")
    for i, part in enumerate(parts):
        if i == 0:
            debug_log.write(part)
        else:
            debug2_log.write(part)
        if i < len(parts) - 1 and len(datatables) > 0:
            table_log.write(datatables[i])


def redirectModel(model, device):
    if torch.cuda.is_available():
        if device != 'cuda':
            model.cpu()
            st.session_state.debug_text += f'CUDA cores are available but CPU is selected. Performance will be degraded.  \n  '
            writeDebug()
        else:
            model.cuda()
            st.session_state.debug_text += f'Selected CUDA version and GPU calculations.  \n  '
            writeDebug()
    else:
        if device != 'cuda':
            model.cpu()
            st.session_state.debug_text += f'CPU is selected and no CUDA cores available. Calculations will be slower.  \n  '
            writeDebug()
        else:
            model.cpu()
            st.session_state.debug_text += f'ERROR: CUDA is selected but no CUDA cores available. Switched do CPU.  \n  '
            writeDebug()

def imageInput(device, src):
    datatables.clear()
    st.session_state.debug_text = '------Debug log------  \n  '
    st.session_state.debug_text += 'Entering imageInput function.  \n  '
    writeDebug()

    if src == 'Wrzuć swoje dane':
        image_file = st.file_uploader("Wrzuć obraz", type=['png', 'jpeg', 'jpg'])
        col1, col2 = st.columns(2)
        if image_file is not None:
            st.session_state.debug_text += f'Image file loaded: {image_file.name}  \n  '
            writeDebug()
            img = Image.open(image_file)
            with col1:
                st.image(img, caption='Wrzucony obraz', use_column_width='always')
            ts = datetime.timestamp(datetime.now())
            imgpath = os.path.join('data/uploads', str(ts) + image_file.name)
            outputpath = os.path.join('data/outputs', os.path.basename(imgpath))
            with open(imgpath, mode="wb") as f:
                f.write(image_file.getbuffer())
            st.session_state.debug_text += f'Image saved at: {imgpath}  \n  '
            writeDebug()

            # call Model prediction--
            model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')
            st.session_state.debug_text += f'YOLO model loaded from {detection_model_path}  \n  '
            writeDebug()
            redirectModel(model, device)
            pred = model(imgpath)
            pred.render()  # render bbox in image
            detection_debug = pd.DataFrame(pred.pandas().xyxy[0])
            datatables.append(detection_debug)
            st.session_state.debug_text += f'Model prediction:  \n  [datatable]'
            writeDebug()
            for im in pred.ims:
                im_base64 = Image.fromarray(im)
                im_base64.save(outputpath)
            st.session_state.debug_text += f'Image with prediction saved at: {outputpath}  \n  '
            writeDebug()

            # --Display prediction
            img_ = Image.open(outputpath)
            with col2:
                st.image(img_, caption='Wynik z YOLO', use_column_width='always')

    elif src == 'Dane testowe':
        # Image selector slider
        imgpath = glob.glob('images/test/*')
        imgsel = st.slider('Wybierz obraz z danych testowych', min_value=1, max_value=len(imgpath), step=1)
        image_file = imgpath[imgsel - 1]
        submit = st.button("Przelicz!")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.debug_text += f'Selected image file: {image_file}  \n  '
            writeDebug()
            img = Image.open(image_file)
            st.image(img, caption='Wybrany obraz', use_column_width='always')
        with col2:
            if image_file is not None and submit:
                # call Model prediction--
                model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')
                st.session_state.debug_text += f'YOLO model loaded from {detection_model_path}  \n  '
                writeDebug()
                redirectModel(model, device)
                pred = model(image_file)
                pred.render()  # render bbox in image
                detection_debug = pd.DataFrame(pred.pandas().xyxy[0])
                datatables.append(detection_debug)
                st.session_state.debug_text += f'Model prediction:  \n  [datatable]'
                writeDebug()
                for im in pred.ims:
                    im_base64 = Image.fromarray(im)
                    im_base64.save(os.path.join('data/outputs', os.path.basename(image_file)))
                    st.session_state.debug_text += f'Image with prediction saved at: {os.path.join("data/outputs", os.path.basename(image_file))}  \n  '
                    writeDebug()
                # --Display prediction
                img_ = Image.open(os.path.join('data/outputs', os.path.basename(image_file)))
                st.image(img_, caption='Wynik z YOLO')


def videoInput(device, src):
    st.write("Not supported yet")


def main():
    st.sidebar.title('Opcje')
    datasrc = st.sidebar.radio("Wybierz źródło", ['Dane testowe', 'Wrzuć swoje dane'])
    option = st.sidebar.radio("Rodzaj danych wejściowych", ['Obraz', 'Film'], disabled=True)
    if torch.cuda.is_available():
        deviceoption = st.sidebar.radio("Uruchom modele na:", ['cpu', 'cuda'], disabled=False, index=1)
    else:
        deviceoption = st.sidebar.radio("Uruchom modele na:", ['cpu', 'cuda'], disabled=True, index=0)

    st.header('Polish Signs Detection Model Demo')
    st.subheader('Testowe GUI dla modelu rozpoznawania znaków')
    if option == "Obraz":
        imageInput(deviceoption, datasrc)
    elif option == "Film":
        videoInput(deviceoption, datasrc)

if __name__ == '__main__':
    main()
