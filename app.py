import glob
import os
from datetime import datetime
from io import *

import pandas as pd
import streamlit as st
import torch
from PIL import Image
import cv2
import time
import numpy as np
import json
import re
import tensorflow as tf
from classificator import Classificator

# Inicjalizacja zmiennej do przechowywania logów.
if 'debug_text' not in st.session_state:
    st.session_state.debug_text = ''

debug_log = st.empty()
table_log = st.empty()
debug2_log = st.empty()
datatables = []

detection_model_path = 'yolov5/runs/train/yolo_road_det/weights/best.pt'
classification_model_path = 'saved_models/best_model.pt'

def kerasClassify(model_keras, classes_binding, classes_descriptions, image):
    image = image.resize((30,30))
    image = np.expand_dims(image, axis=0)
    image = np.array(image)
    pred = model_keras.predict(image)
    classes_x = str(np.argmax(pred, axis=1)[0])
    code = classes_binding[classes_x]
    code = re.sub(r'-B-', '/', code)
    try:
        resolved_class = classes_descriptions[code]
    except KeyError:
        resolved_class = code
    return resolved_class

def writeDebug():
    parts = st.session_state.debug_text.split("[datatable]")
    for i, part in enumerate(parts):
        if i == 0:
            debug_log.write(part)
        else:
            debug2_log.write(part)
        if i < len(parts) - 1 and len(datatables) > 0:
            table_log.write(datatables[i])

def print_video_statistics(
    statistics, 
    video_fps, 
    frame_no, 
    frame_count, 
    skipped_frames,
    mean_frame_time, 
    max_frame_time, 
    min_frame_time, 
    current_fps, 
    average_fps,
    one_percent_low, 
    point_one_percent_low
):
    print_text = f"""Video statistics:
Using {"CPU" if not torch.cuda.is_available() else "GPU"}
Video FPS: {round(video_fps,2)}
Frame: {frame_no}/{frame_count} ({round(frame_no/frame_count*100,2)}%)
Skipped frames: {skipped_frames} ({round(skipped_frames/frame_count*100,2)}%)
Mean frame processing time: {round(mean_frame_time*1000,2)} ms
Max frame processing time: {round(max_frame_time*1000,2)} ms
Min frame processing time: {round(min_frame_time*1000,2)} ms
Current processing FPS: {round(current_fps,2)}
Average FPS: {round(average_fps,2)}
1% low: {round(one_percent_low,2)} FPS
0.1% low: {round(point_one_percent_low,2)} FPS
{round(average_fps/video_fps,2)}x real time
"""
    statistics.text(print_text)

frame_times = []

def calculate_stats(frame_time):
    global frame_times
    frame_times.append(frame_time)
    
    max_frames = 5000;

    if len(frame_times) > max_frames:
        frame_times = frame_times[-max_frames:]

    mean_frame_time = sum(frame_times) / len(frame_times)
    max_frame_time = max(frame_times)
    min_frame_time = min(frame_times)
    try:
        current_fps = 1 / frame_time
        average_fps = 1 / mean_frame_time
    except ZeroDivisionError:
        current_fps = 0
        average_fps = 0

    sorted_frame_times = sorted(frame_times)
    one_percent_probes = sorted_frame_times[-int(len(sorted_frame_times) * 0.01):]
    point_one_percent_probes = sorted_frame_times[-int(len(sorted_frame_times) * 0.001):]

    #print("Sorted frame times:", sorted_frame_times)
    #print("One percent probes:", one_percent_probes)
    #print("Point one percent probes:", point_one_percent_probes)

    try:
        one_percent_low = 1 / (sum(one_percent_probes) / len(one_percent_probes))
    except ZeroDivisionError:
        one_percent_low = 0

    try:
        point_one_percent_low = 1 / (sum(point_one_percent_probes) / len(point_one_percent_probes))
    except ZeroDivisionError:
        point_one_percent_low = 0

    return mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low
    
def detect_signs(image_path=None, frame=None, model=None):
    if model is None:
        return None
    
    if image_path is not None:
        image = Image.open(image_path)
    else:
        image = frame
    pred = model(image)
    return pd.DataFrame(pred.pandas().xyxy[0])
    
def filter_detected_signs(signs, min_confidence=0.5, size=(32, 32)):
    if signs is None:
        return None
    
    signs = signs[signs.confidence > min_confidence] # filter by confidence
    signs = signs[(signs.xmax - signs.xmin) > size[0]] # filter by width
    signs = signs[(signs.ymax - signs.ymin) > size[1]] # filter by height

    return signs
    
def draw_boxes(image, boxes):
    if boxes is None:
        return image
    
    # boxes is dataframe
    # check if is non-empty
    if not boxes.empty:
        for _, row in boxes.iterrows():
            xmin = int(row['xmin'])
            ymin = int(row['ymin'])
            xmax = int(row['xmax'])
            ymax = int(row['ymax'])
            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
    
    return image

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

    classificator = Classificator(image_size=32)
    classificator.load_model(model_path=classification_model_path, labels_path="labels.csv")

    model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')
    st.session_state.debug_text += f'YOLO model loaded from {detection_model_path}  \n  '
    writeDebug()
    redirectModel(model, device)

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

            image_np = np.array(img.convert('RGB'))
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

            st.session_state.debug_text += f'YOLO model loaded from {detection_model_path}  \n  '
            writeDebug()
            redirectModel(model, device)
            detections = detect_signs(model=model, image_path=imgpath)
            detections = filter_detected_signs(detections)
            frame = draw_boxes(image_np, detections)
            frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            images_to_analyze = []

            for _, row in detections.iterrows():
                    xmin = int(row['xmin'])
                    ymin = int(row['ymin'])
                    xmax = int(row['xmax'])
                    ymax = int(row['ymax'])
                    
                    cropped_img = frame.crop((xmin, ymin, xmax, ymax))

                    images_to_analyze.append(cropped_img)
                    
                    # detections.at[_, 'class_label'] = class_label

            class_label = classificator.classify(images_to_analyze)

            detections['class_label'] = class_label

            datatables.append(detections)
            st.session_state.debug_text += f'Model prediction:  \n  [datatable]'
            writeDebug()
            frame.save(outputpath)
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
                image_np = np.array(img.convert('RGB'))
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

                detections = detect_signs(model=model, image_path=image_file)
                detections = filter_detected_signs(detections)
                frame = draw_boxes(image_np, detections)
                frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                images_to_analyze = []
                
                for _, row in detections.iterrows():
                    xmin = int(row['xmin'])
                    ymin = int(row['ymin'])
                    xmax = int(row['xmax'])
                    ymax = int(row['ymax'])
                    
                    cropped_img = frame.crop((xmin, ymin, xmax, ymax))
                    
                    images_to_analyze.append(cropped_img)
                    
                    # detections.at[_, 'class_label'] = class_label
                
                class_label = classificator.classify(images_to_analyze)

                detections['class_label'] = class_label

                datatables.append(detections)
                st.session_state.debug_text += f'Model prediction:  \n  [datatable]'
                writeDebug()
                frame.save(os.path.join('data/outputs', os.path.basename(image_file)))
                st.session_state.debug_text += f'Image with prediction saved at: {os.path.join("data/outputs", os.path.basename(image_file))}  \n  '
                writeDebug()
                # --Display prediction
                img_ = Image.open(os.path.join('data/outputs', os.path.basename(image_file)))
                st.image(img_, caption='Wynik z YOLO')



def videoInput(device, src):
    datatables.clear()
    st.session_state.debug_text = '------Debug log------  \n  '
    st.session_state.debug_text += 'Entering videoInput function.  \n  '
    writeDebug()

    classificator = Classificator(image_size=32)
    classificator.load_model(model_path=classification_model_path, labels_path="labels.csv")
    
    model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')
    st.session_state.debug_text += f'YOLO model loaded from {detection_model_path}  \n  '
    writeDebug()
    redirectModel(model, device)

    if src == 'Wrzuć swoje dane':
        video_file = st.file_uploader("Wrzuć film", type=['mp4', 'avi', 'mov', 'mpeg'])
        col1 = st.columns(1)
        if video_file is not None:
            st.session_state.debug_text += f'Video file loaded: {video_file.name}  \n  '
            writeDebug()

            ts = datetime.timestamp(datetime.now())
            videopath = os.path.join('data/uploads', str(ts) + video_file.name)
            with open(videopath, mode="wb") as f:
                f.write(video_file.getbuffer())
            st.session_state.debug_text += f'Video saved at: {videopath}  \n  '
            writeDebug()

            classes_binding = json.load(open("translator.json"))
            classes_descriptions = {}

            file = open("translator_znaki.csv", encoding='utf-8')
            for i in file:
                parts = i.split(",")
                code = parts[0]
                description = "".join(parts[1:])
                classes_descriptions[code] = code + " - " + description.replace("\"", "")

            statistics = st.empty()
            frame_holder = st.empty()
            datatable_holder = st.empty()
            
            video_stream = cv2.VideoCapture(videopath)
            fps = video_stream.get(cv2.CAP_PROP_FPS)
            frame_count = int(video_stream.get(cv2.CAP_PROP_FRAME_COUNT))

            if device != 'cuda':
                frame_skip_rate = 6
            else:
                frame_skip_rate = 0
            skipped_frames = 0

            frame_no = 0
            frame_time_limit = 1 / fps
            while video_stream.isOpened():
                start_frame_processing_time = time.time()
                ret, frame = video_stream.read()
                if ret:
                    try:
                        if frame_no % frame_skip_rate != 0:
                            frame_no += 1
                            skipped_frames += 1
                            stop_frame_processing_time = time.time()

                            time.sleep(frame_time_limit - (stop_frame_processing_time - start_frame_processing_time))
                            continue
                    except Exception as e:
                        pass # ignore it because frame_skip_rate is 0
                    start_time = time.time()
                    detections = detect_signs(model=model, frame=frame)
                    detections = filter_detected_signs(detections)
                    frame_backup = frame
                    frame = draw_boxes(frame, detections)

                    images_to_analyze = []

                    for _, row in detections.iterrows():
                        xmin = int(row['xmin'])
                        ymin = int(row['ymin'])
                        xmax = int(row['xmax'])
                        ymax = int(row['ymax'])

                        if isinstance(frame_backup, np.ndarray):
                            frame_backup = Image.fromarray(cv2.cvtColor(frame_backup, cv2.COLOR_BGR2RGB))
                        
                        cropped_img = frame_backup.crop((xmin, ymin, xmax, ymax))
                        
                        images_to_analyze.append(cropped_img)
                        
                        # detections.at[_, 'class_label'] = class_label

                    class_label = classificator.classify(images_to_analyze)

                    detections['class_label'] = class_label
                    
                    #datatables.append(detections)
                    #st.session_state.debug_text += f'Model prediction:  \n  [datatable]'
                    #writeDebug()

                    stop_time = time.time()
                    frame = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
                    frame_holder.image(frame)
                    frame_no += 1

                    # print detections
                    datatable_holder.dataframe(detections)
                    
                    mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low = calculate_stats(stop_time - start_time)
                    print_video_statistics(statistics, fps, frame_no, frame_count, skipped_frames, mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low)
                else:
                    break

                stop_frame_processing_time = time.time()

                # if processing is faster than real video frame time wait for a while
                if stop_frame_processing_time - start_frame_processing_time < frame_time_limit:
                    time.sleep(frame_time_limit - (stop_frame_processing_time - start_frame_processing_time))
                
                


    elif src == 'Dane testowe':
        st.write('Not implemented yet.')


def main():
    st.sidebar.title('Opcje')
    datasrc = st.sidebar.radio("Wybierz źródło", ['Dane testowe', 'Wrzuć swoje dane'])
    option = st.sidebar.radio("Rodzaj danych wejściowych", ['Obraz', 'Film'], disabled=False)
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
