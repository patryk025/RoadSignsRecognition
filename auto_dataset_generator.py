from road_sign_recognizer import RoadSignRecognizer
from tqdm import tqdm
from glob import glob
import cv2
import os
from PIL import Image
import io
import base64

input_directory = "../Nagrania rejestrator"

output_directory = "../generated_dataset"
detection_directory = os.path.join(output_directory, "detection")
classification_directory = os.path.join(output_directory, "classification")

sign_detector = RoadSignRecognizer(
    yolo_model_path="yolov5/runs/train/yolo_road_det/weights/best.pt",
    classificator_model_path="saved_models/best_model.pt",
    class_bindings_path="labels.csv",
    sign_translation_path="translator_znaki.csv",
    device="cuda"
)

if not os.path.exists(output_directory):
    os.makedirs(output_directory)

if not os.path.exists(detection_directory):
    os.makedirs(detection_directory)

if not os.path.exists(classification_directory):
    os.makedirs(classification_directory)

def convert_to_yolo_format(xmin, ymin, xmax, ymax, width, height):
    dw = 1. / width
    dh = 1. / height
    x = (xmin + xmax) / 2.0 - 1
    y = (ymin + ymax) / 2.0 - 1
    w = xmax - xmin
    h = ymax - ymin
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

files = glob(f"{input_directory}/*")
for file in tqdm(files, desc="Przetwarzanie plików"):
    video_stream = cv2.VideoCapture(file)
    frame_count = int(video_stream.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_no = 0

    for _ in tqdm(range(frame_count), desc="Przetwarzanie klatek", leave=False):
        ret, frame = video_stream.read()
        if not ret:
            break

        detections, _ = sign_detector.recognize(frame)
        frame_no += 1

        if len(detections) > 0:
            frame_filename = os.path.basename(file).replace(".mp4", f"_{frame_no}.jpg")
            cv2.imwrite(os.path.join(detection_directory, frame_filename), frame)

            with open(os.path.join(classification_directory, frame_filename.replace(".jpg", ".txt")), "w") as f, open(os.path.join(classification_directory, frame_filename.replace(".jpg", "_confidence.txt")), "w") as f2:
                height, width, _ = frame.shape
                for _, row in detections.iterrows():
                    xmin, ymin, xmax, ymax = row['xmin'], row['ymin'], row['xmax'], row['ymax']
                    yolo_format = convert_to_yolo_format(xmin, ymin, xmax, ymax, width, height)
                    f.write(f"{row['class']} {' '.join(map(str, yolo_format))}\n")
                    f2.write(f"{row['class']} {' '.join(map(str, yolo_format))} {row['confidence']}\n")

                    class_label_dir = os.path.join(classification_directory, row['class_label'])
                    if not os.path.exists(class_label_dir):
                        os.makedirs(class_label_dir)
                    # Save cropped images
                    cropped_img = Image.open(io.BytesIO(base64.b64decode(row['image'])))
                    cropped_img.save(os.path.join(class_label_dir, frame_filename))
