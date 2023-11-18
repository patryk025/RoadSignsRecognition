import torch
from classificator import Classificator
import pandas as pd
from PIL import Image
import cv2
from log_holder import LogHolder
import numpy as np

class RoadSignRecognizer:
    def __init__(self, yolo_model_path, classificator_model_path, class_bindings_path=None, sign_translation_path=None, debug_info_element=None, device='cuda'):
        self.debug_info_element = debug_info_element

        self.log_holder = LogHolder()
        
        self.yolo_model = torch.hub.load('./yolov5', 'custom', path=yolo_model_path, source='local')
        self.redirectModel(self.yolo_model, device)
        self.writeDebug(f'YOLO model loaded from {yolo_model_path} to {device} device.\n')

        self.classificator_model = Classificator(image_size=32)
        self.classificator_model.load_model(model_path=classificator_model_path, labels_path=class_bindings_path)
        self.writeDebug(f'Classificator model loaded from {classificator_model_path}.\n')

        self.sign_translation = {}

        with open(sign_translation_path, 'r', encoding='utf-8') as f:
            for line in f:
                code, sign = line.strip().split(',', 1)
                self.sign_translation[code] = sign

    def writeDebug(self, message):
        if self.debug_info_element is not None:
            if isinstance(message, pd.DataFrame):
                message = self.dataframeToMarkdown(message) + '\n'
            self.log_holder.add_log(message)
            self.debug_info_element.write(str(self.log_holder))

    def dataframeToMarkdown(self, df):
        return df.to_markdown()

    def redirectModel(self, model, device):
        if torch.cuda.is_available():
            if device != 'cuda':
                model.cpu()
                self.writeDebug(f'CUDA cores are available but CPU is selected. Performance will be degraded.\n')
            else:
                model.cuda()
                self.writeDebug(f'Selected CUDA version and GPU calculations.\n')
        else:
            if device != 'cuda':
                model.cpu()
                self.writeDebug(f'CPU is selected and no CUDA cores available. Calculations will be slower.\n')
            else:
                model.cpu()
                self.writeDebug(f'ERROR: CUDA is selected but no CUDA cores available. Switched do CPU.\n')

    def detect_signs(self, image_path=None, frame=None, model=None):
        if model is None:
            return None
        
        if image_path is not None:
            image = Image.open(image_path)
        else:
            image = frame
        pred = model(image)
        return pd.DataFrame(pred.pandas().xyxy[0])
        
    def filter_detected_signs(self, signs, min_confidence=0.5, size=(32, 32)):
        if signs is None:
            return None
        
        signs = signs[signs.confidence > min_confidence] # filter by confidence
        signs = signs[(signs.xmax - signs.xmin) > size[0]] # filter by width
        signs = signs[(signs.ymax - signs.ymin) > size[1]] # filter by height

        return signs
        
    def draw_boxes(self, image, boxes):
        if boxes is None:
            return image
        
        if not boxes.empty:
            for _, row in boxes.iterrows():
                xmin = int(row['xmin'])
                ymin = int(row['ymin'])
                xmax = int(row['xmax'])
                ymax = int(row['ymax'])
                cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 2)
        return image

    def recognize(self, image_path=None, image=None):
        if image_path is not None:
            image = Image.open(image_path)
            detections = self.detect_signs(model=self.yolo_model, image_path=image_path)
        else:
            detections = self.detect_signs(model=self.yolo_model, frame=image)

        detections = self.filter_detected_signs(detections)

        if isinstance(image, np.ndarray):
            image_np = image.copy()
        else:
            image_np = np.array(image.convert('RGB'))
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        frame = self.draw_boxes(image_np, detections)

        frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        images_to_analyze = []

        for _, row in detections.iterrows():
                xmin = int(row['xmin'])
                ymin = int(row['ymin'])
                xmax = int(row['xmax'])
                ymax = int(row['ymax'])
                
                cropped_img = frame.crop((xmin, ymin, xmax, ymax))

                images_to_analyze.append(cropped_img)

        class_label = self.classificator_model.classify(images_to_analyze)

        for i in range(len(class_label)):
            try:
                class_label[i] += " - " + self.sign_translation[class_label[i]]
            except:
                print(f"Translation not found for {class_label[i]}")
                pass

        detections['class_label'] = class_label

        return detections, frame