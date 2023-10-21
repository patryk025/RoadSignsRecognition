import torch
from PIL import Image
import os
import cv2
from tqdm import tqdm

detection_model_path = 'yolov5/runs/train/yolo_road_det/weights/best.pt'
classification_model_path = '../traffic_classifier.h5'

video_path = "trasa_do_obrobienia/01.mp4"

cap = cv2.VideoCapture(video_path)  # says we capture an image from a webcam

print("Loading model...")
model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')

print("Analyzing video...")

pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

while cap.isOpened():
    ret, cv2_im = cap.read()

    pbar.update(1)

    converted = cv2.cvtColor(cv2_im, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(converted)
cap.release()

"""
model = torch.hub.load('./yolov5', 'custom', path=detection_model_path, source='local')
pred = model(image_file)
pred.render()  # render bbox in image

for im in pred.ims:
    im_base64 = Image.fromarray(im)
    im_base64.save(os.path.join('data/outputs', os.path.basename(image_file)))
#--Display predicton
    img_ = Image.open(os.path.join('data/outputs', os.path.basename(image_file)))
    st.image(img_, caption='Wynik z YOLO')
"""