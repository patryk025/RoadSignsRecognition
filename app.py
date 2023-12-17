import glob
import os
from datetime import datetime
from io import *

import streamlit as st
import torch
from PIL import Image
from road_sign_recognizer import RoadSignRecognizer
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import time


debug_log = st.markdown("")

detection_model_path = 'models/detection/{version}/best.pt'
classification_model_path = 'models/classificator/{version}/best_model.pt'
labels_path = 'models/classificator/{version}/labels.csv'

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
    point_one_percent_low,
    capped_fps,
    frame_skip_rate
):
    print_text = f"""Video statistics:
Using {"CPU" if not torch.cuda.is_available() else "GPU"}
Video FPS: {round(video_fps,2)}
Frame: {frame_no}/{frame_count} ({round(frame_no/frame_count*100,2)}%)
Skipped frames: {skipped_frames} ({round(skipped_frames/frame_count*100,2)}%)
Mean frame processing time: {round(mean_frame_time*1000,2)} ms
Max frame processing time: {round(max_frame_time*1000,2)} ms
Min frame processing time: {round(min_frame_time*1000,2)} ms
Is FPS capped: {capped_fps}
Frame skip rate: {frame_skip_rate}
Current processing FPS: {round(current_fps,2)}
Average FPS: {round(average_fps,2)}
1% low: {round(one_percent_low,2)} FPS
0.1% low: {round(point_one_percent_low,2)} FPS
{round(average_fps/video_fps,2)}x real time
"""
    statistics.text(print_text)

frame_times = []

def calculate_stats(frame_time, video_fps):
    global frame_times

    if frame_time > 1/video_fps: # cap frame time
        frame_time = 1/video_fps

    frame_times.append(frame_time)
    
    max_frames = 5000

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


def imageInput(device, src, engine, model_version, detection_confidence, classification_confidence):
    if src == 'Wrzuć swoje dane':
        image_file = st.file_uploader("Wrzuć obraz", type=['png', 'jpeg', 'jpg'])
        col1, col2 = st.columns(2)
        if image_file is not None:
            road_sign_recognizer = RoadSignRecognizer(yolo_model_path=detection_model_path.format(version=model_version), classificator_model_path=classification_model_path.format(version=model_version), class_bindings_path=labels_path.format(version=model_version), sign_translation_path="translator_znaki.csv", debug_info_element=debug_log, device=device, runtime_engine=engine, detection_confidence=detection_confidence, classification_confidence=classification_confidence)
            
            road_sign_recognizer.log_holder.clear()
            road_sign_recognizer.writeDebug('------Debug log------\n')

            road_sign_recognizer.writeDebug(f'Image file loaded: {image_file.name}\n')
            img = Image.open(image_file)
            with col1:
                st.image(img, caption='Wrzucony obraz', use_column_width='always')
            ts = datetime.timestamp(datetime.now())
            imgpath = os.path.join('data/uploads', str(ts) + image_file.name)
            outputpath = os.path.join('data/outputs', os.path.basename(imgpath))
            with open(imgpath, mode="wb") as f:
                f.write(image_file.getbuffer())
            road_sign_recognizer.writeDebug(f'Image saved at: {imgpath}\n')

            detections, frame = road_sign_recognizer.recognize(image_path=imgpath)

            road_sign_recognizer.writeDebug(f'Model prediction:\n')
            road_sign_recognizer.writeDebug(detections)
            frame.save(outputpath)
            road_sign_recognizer.writeDebug(f'Image with prediction saved at: {outputpath}\n')

            # --Display prediction
            img_ = Image.open(outputpath)
            with col2:
                st.image(img_, caption='Wynik z YOLO', use_column_width='always')

    elif src == 'Dane testowe':
        # Image selector slider
        imgpath = glob.glob('images/test/*')
        if len(imgpath) == 0:
            st.write("Test folder is empty or doesn't exists")
        else:
            imgsel = st.slider('Wybierz obraz z danych testowych', min_value=1, max_value=len(imgpath), step=1)
            image_file = imgpath[imgsel - 1]
            submit = st.button("Przelicz!")
            col1, col2 = st.columns(2)
            with col1:
                img = Image.open(image_file)
                st.image(img, caption='Wybrany obraz', use_column_width='always')
            with col2:
                if image_file is not None and submit:
                    road_sign_recognizer = RoadSignRecognizer(yolo_model_path=detection_model_path.format(version=model_version), classificator_model_path=classification_model_path.format(version=model_version), class_bindings_path=labels_path.format(version=model_version), sign_translation_path="translator_znaki.csv", debug_info_element=debug_log, device=device, runtime_engine=engine, detection_confidence=detection_confidence, classification_confidence=classification_confidence)
                    
                    road_sign_recognizer.log_holder.clear()
                    road_sign_recognizer.writeDebug('------Debug log------\n')

                    road_sign_recognizer.writeDebug(f'Selected image file: {image_file}\n')

                    detections, frame = road_sign_recognizer.recognize(image_path=image_file)

                    outputpath = os.path.join('data/outputs', os.path.basename(image_file))

                    road_sign_recognizer.writeDebug(f'Model prediction:\n')
                    road_sign_recognizer.writeDebug(detections)
                    frame.save(outputpath)
                    road_sign_recognizer.writeDebug(f'Image with prediction saved at: {outputpath}\n')

                    img_ = Image.open(outputpath)
                    st.image(img_, caption='Wynik z YOLO')

def videoInput(device, src, engine, model_version, frameskip, playaudio, detection_confidence, classification_confidence):
    global stop_observer
    stop_observer = False
    if src == 'Wrzuć swoje dane':
        video_file = st.file_uploader("Wrzuć film", type=['mp4', 'avi', 'mov', 'mpeg'])
        col1 = st.columns(1)
        if video_file is not None:
            road_sign_recognizer = RoadSignRecognizer(yolo_model_path=detection_model_path.format(version=model_version), classificator_model_path=classification_model_path.format(version=model_version), class_bindings_path=labels_path.format(version=model_version), sign_translation_path="translator_znaki.csv", debug_info_element=debug_log, device=device, runtime_engine=engine, detection_confidence=detection_confidence, classification_confidence=classification_confidence)
    
            road_sign_recognizer.log_holder.clear()
            road_sign_recognizer.writeDebug('------Debug log------\n')
        
            road_sign_recognizer.writeDebug(f'Video file loaded: {video_file.name}\n')
            
            ts = datetime.timestamp(datetime.now())
            videopath = os.path.join('data/uploads', str(ts) + video_file.name)
            with open(videopath, mode="wb") as f:
                f.write(video_file.getbuffer())
            road_sign_recognizer.writeDebug(f'Video saved at: {videopath}\n')

            statistics = st.empty()
            if playaudio:
                audio_component = st.markdown("")
                road_sign_recognizer.audio_component = audio_component
            else:
                road_sign_recognizer.audio_component = None
                audio_component = None
            frame_holder = st.empty()
            debug_datatable = st.markdown("")

            road_sign_recognizer.debug_info_element = debug_datatable
            road_sign_recognizer.frame_holder = frame_holder
            road_sign_recognizer.statistics = statistics

            road_sign_recognizer.recognize_video(videopath, frameskip, audio_component)

    elif src == 'Dane testowe':
        st.write('Not implemented yet.')

def cameraInput(device, src, engine, model_version, detection_confidence, classification_confidence):
    if src == 'Wrzuć swoje dane':
        road_sign_recognizer = RoadSignRecognizer(yolo_model_path=detection_model_path.format(version=model_version), classificator_model_path=classification_model_path.format(version=model_version), class_bindings_path=labels_path.format(version=model_version), sign_translation_path="translator_znaki.csv", debug_info_element=debug_log, device=device, runtime_engine=engine, detection_confidence=detection_confidence, classification_confidence=classification_confidence)

        road_sign_recognizer.stack.unsubscribe_all()

        road_sign_recognizer.log_holder.clear()
        road_sign_recognizer.writeDebug('------Debug log------\n')
    
        road_sign_recognizer.writeDebug(f'Camera input\n')

        webrtc_ctx = webrtc_streamer(
            key="road-sign-detection",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=road_sign_recognizer.camera_input_video,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        debug_datatable = st.markdown("")

        road_sign_recognizer.debug_info_element = debug_datatable

        last_last_stack_element = road_sign_recognizer.stack.peek()

        while webrtc_ctx.state.playing:
            last_stack_element = road_sign_recognizer.stack.peek()
            if last_stack_element != last_last_stack_element:
                road_sign_recognizer.writeDebug(road_sign_recognizer.stack.print())
                last_last_stack_element = last_stack_element
                time.sleep(0.1)

    elif src == 'Dane testowe':
        st.write('Not implemented, because... well, it\'s camera')


def main():
    st.sidebar.title('Opcje')
    datasrc = st.sidebar.radio("Wybierz źródło", ['Dane testowe', 'Wrzuć swoje dane'])
    #option = st.sidebar.radio("Rodzaj danych wejściowych", ['Obraz', 'Film', 'Kamera'], disabled=False)
    option = st.sidebar.radio("Rodzaj danych wejściowych", ['Obraz', 'Film'], disabled=False)
    if torch.cuda.is_available():
        deviceoption = st.sidebar.radio("Uruchom modele na:", ['cpu', 'cuda'], disabled=False, index=1)
    else:
        deviceoption = st.sidebar.radio("Uruchom modele na:", ['cpu', 'cuda'], disabled=True, index=0)
    engineoption = st.sidebar.radio("Środowisko wykonawcze:", ['pytorch', 'onnx'], index=0)
    modelversion = st.sidebar.radio("Wersja modeli:", ['v1', 'v2'], index=1)
    frameskip = st.sidebar.slider("Krok przesuwania wideo (0 włącza dynamiczne pomijanie klatek):", min_value=0, max_value=30, value=0)
    detconfidence = st.sidebar.slider("Prawdopodobieństwo detekcji:", min_value=0.0, max_value=1.0, value=0.5)
    classconfidence = st.sidebar.slider("Prawdopodobieństwo klasyfikacji:", min_value=0.0, max_value=1.0, value=0.5)
    playaudio = st.sidebar.checkbox("Odtwarzaj audio", value=False)

    st.header('Polish Signs Detection Model Demo')
    st.subheader('Testowe GUI dla modelu rozpoznawania znaków')
    if option == "Obraz":
        imageInput(deviceoption, datasrc, engineoption, modelversion, detconfidence, classconfidence)
    elif option == "Film":
        videoInput(deviceoption, datasrc, engineoption, modelversion, frameskip, playaudio, detconfidence, classconfidence)
    elif option == "Kamera":
        cameraInput(deviceoption, datasrc, engineoption, modelversion, detconfidence, classconfidence)

if __name__ == '__main__':
    main()
