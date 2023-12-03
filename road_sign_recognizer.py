import torch
from classificator import Classificator
from sinking_stack import SinkingStack
import pandas as pd
from PIL import Image
from io import BytesIO
import cv2
from log_holder import LogHolder
import numpy as np
import base64
import os
import markdown
import re
from stack_observer import StackObserver, AudioPlayerStackObserver
from video_engine import VideoEngine
from audio_player import AudioPlayer
import av
import sys
try:
    import torch_directml
except:
    pass

class RoadSignRecognizerSingletonMeta(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            print("Creating new instance...")
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        else:
            instance = cls._instances[cls]

            yolo_model_path = kwargs.get('yolo_model_path')
            classificator = kwargs.get('classificator_model_path')
            class_bindings_path = kwargs.get('class_bindings_path')
            sign_translation_path = kwargs.get('sign_translation_path')
            device = kwargs.get('device')
            runtime_engine = kwargs.get('runtime_engine') 
            detection_confidence = kwargs.get('detection_confidence')
            classification_confidence = kwargs.get('classification_confidence')

            if yolo_model_path != cls._instances[cls].yolo_model_path or device != cls._instances[cls].device or runtime_engine != cls._instances[cls].runtime_engine:
                print("Reloading model...")
                instance.load_models(yolo_model_path, classificator, class_bindings_path, sign_translation_path, device, runtime_engine)

            instance.detection_confidence = detection_confidence
            instance.classification_confidence = classification_confidence
            
        return cls._instances[cls]

class RoadSignRecognizer(metaclass=RoadSignRecognizerSingletonMeta):
    def __init__(self, yolo_model_path, classificator_model_path, class_bindings_path=None, sign_translation_path=None, debug_info_element=None, device='cuda', runtime_engine=None, detection_confidence=0.5, classification_confidence=0.5):
        self.debug_info_element = debug_info_element

        device = self.map_device(device)

        if not hasattr(self, 'log_holder'):
            self.log_holder = LogHolder()        
            
        if not os.path.exists('./yolov5'):
            os.system('git clone https://github.com/neuralmagic/yolov5')      
        
        if not hasattr(self, 'classificator_model'):
            self.classificator_model = Classificator(image_size=32, device=device)

        if not hasattr(self, 'stack'):     
            self.stack = SinkingStack(capacity=10)

        if not hasattr(self, 'stack_observer'):
            self.stack_observer = StackObserver(self.writeDebug)
            self.stack.subscribe(self.stack_observer)

        if not hasattr(self, 'yolo_model'): # no YOLO, no other model loaded
            self.load_models(yolo_model_path, classificator_model_path, class_bindings_path, sign_translation_path, device, runtime_engine)

        if not hasattr(self, 'video_engine'):
            self.video_engine = VideoEngine(self)

        self.detection_confidence = detection_confidence
        self.classification_confidence = classification_confidence

    def map_device(self, device):
        if device == 'cuda':
            return 'cuda'
        elif device == 'cpu':
            return 'cpu'
        elif device == 'dml':
            if 'torch_directml' in sys.modules:
                if torch_directml.is_available():
                    try:
                        torch.device('dml')
                        return 'dml'
                    except:
                        dml = torch_directml.device() # fallback
                        return dml
                else:
                    return 'cpu'
        else:
            return 'cpu'

    def load_models(self, yolo_model_path, classificator_model_path, class_bindings_path=None, sign_translation_path=None, device='cuda', runtime_engine=None):
        device = self.map_device(device)
        
        if runtime_engine is not None:
            self.runtime_engine = runtime_engine
            if self.runtime_engine == 'onnx':
                device = 'cpu' # for now
        else:
            if device == 'cuda':
                self.runtime_engine = 'pytorch'
            else:
                self.runtime_engine = 'onnx'

        # get yolo_model_path without extension
        yolo_model_path, _ = os.path.splitext(yolo_model_path)
        classificator_model_path, _ = os.path.splitext(classificator_model_path)

        if self.runtime_engine == 'onnx':
            yolo_model_path = yolo_model_path + ".onnx" # double check if correct model is loaded (torch.hub.load do the rest)
            classificator_model_path = classificator_model_path + ".onnx"
        elif self.runtime_engine == 'pytorch':
            yolo_model_path = yolo_model_path + ".pt"
            classificator_model_path = classificator_model_path + ".pt"

        self.yolo_model_path = yolo_model_path
        self.classificator_model_path = classificator_model_path
        self.device = device  

        self.yolo_model = torch.hub.load('./yolov5', 'custom', path=yolo_model_path, source='local')
        self.classificator_model.load_model(model_path=classificator_model_path, labels_path=class_bindings_path, engine=self.runtime_engine)

        self.redirectModel(self.yolo_model, self.device)
        self.classificator_model.redirect_model(self.device)

        self.writeDebug(f'YOLO model loaded from {yolo_model_path} to {device} device.\n')

        self.writeDebug(f'Classificator model loaded from {classificator_model_path}.\n')

        self.stack.clear()

        self.previous_detections = None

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
            self.debug_info_element.write(str(self.log_holder), unsafe_allow_html=True)

    def show_video_frame(self, frame):
        self.frame_holder.image(frame)

    def dataframeToMarkdown(self, df):
        markdown_table = df.to_markdown(index=False)
        table_html = markdown.markdown(markdown_table, extensions=['tables'])
        table_html = table_html.replace('<table>', '<table style="width: 100%;">')
        table_html = table_html.replace('<tr>', '<tr style="height: 110px;">')

        if "<th>" not in table_html:
            table_html = re.sub(r'(<th style="text-align: left;">)', r'<th style="text-align: left; width: 15%;">', table_html, 1)
            table_html = re.sub(r'(<th style="text-align: left;">)', r'<th style="text-align: left; width: 80%;">', table_html, 1)
            table_html = re.sub(r'(<th style="text-align: left;">)', r'<th style="text-align: left; width: 5%;">', table_html, 1)
        else:
            table_html = re.sub(r'(<th>)', r'<th style="width: 15%;">', table_html, 1)
            table_html = re.sub(r'(<th>)', r'<th style="width: 80%;">', table_html, 1)
            table_html = re.sub(r'(<th>)', r'<th style="width: 5%;">', table_html, 1)

        #print(table_html)

        return table_html
    
    def add_to_stack(self, detections):
        detections = detections.sort_values(by=['xmin', 'ymin'])
        
        if self.previous_detections is not None:
            self.previous_detections = self.previous_detections.sort_values(by=['xmin', 'ymin'])

            def calculate_distance(detection1, detection2):
                return ((detection1.xmin - detection2.xmin)**2 + (detection1.ymin - detection2.ymin)**2)**0.5

            threshold = 250 # a litle problem here when frame_skip is not 0

            #print (f'Previous detections: {self.previous_detections}')
            #print (f'Current detections: {detections}')

            for current_det in detections.itertuples():
                for prev_det in self.previous_detections.itertuples():
                    #print (f'{current_det} - {prev_det} = {calculate_distance(current_det, prev_det)}')
                    if calculate_distance(current_det, prev_det) < threshold:
                        #print(f'Pushed {current_det}')
                        self.stack.push(current_det)
                        self.log_holder.clear()
                        #self.writeDebug(self.stack.print())
                        break

    def redirectModel(self, model, device):
        if torch.cuda.is_available():
            if self.runtime_engine == 'pytorch':
                if device != 'cuda':
                    model.cpu()
                    self.writeDebug(f'CUDA cores are available but CPU is selected. Performance will be degraded.\n')
                else:
                    model.cuda()
                    self.writeDebug(f'Selected CUDA version and GPU calculations.\n')
            else:
                self.writeDebug(f'Selected ONNX Runtime and switched to CPU but PyTorch with CUDA is available.\n')
        else:
            if self.runtime_engine == 'pytorch':
                if device != 'cuda':
                    model.cpu()
                    self.writeDebug(f'CPU is selected and no CUDA cores available. Calculations will be slower.\n')
                else:
                    model.cpu()
                    self.writeDebug(f'ERROR: CUDA is selected but no CUDA cores available. Switched do CPU.\n')
            else:
                self.writeDebug(f'Selected ONNX Runtime and selected CPU. Calculations should be faster than PyTorch.\n')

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
    
    def image_to_base64(self, pil_image):
        buffered = BytesIO()
        pil_image = pil_image.convert("RGB")
        pil_image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode()

    def filter_classifications(self, classifications, min_confidence=0.5):
        if classifications is None:
            return None
        return classifications[classifications.class_confidence > min_confidence]
    
    def recalculate_detections(self, detections, original_height, original_width, detector_image_size):
        if detections is None:
            return None
        detections['xmin'] = detections['xmin'] * original_width / detector_image_size[0]
        detections['ymin'] = detections['ymin'] * original_height / detector_image_size[1]
        detections['xmax'] = detections['xmax'] * original_width / detector_image_size[0]
        detections['ymax'] = detections['ymax'] * original_height / detector_image_size[1]
        return detections
    
    def recognize_video(self, video_path, manual_frame_skip = 0, audio_component = None):
        self.log_holder.clear()
        if audio_component is not None:
            self.stack.unsubscribe_all()
            self.audio_stack_observer = AudioPlayerStackObserver(AudioPlayer(audio_component))
            self.stack.subscribe(self.audio_stack_observer)
            self.stack.subscribe(self.stack_observer)
        self.video_engine.process(video_path, manual_frame_skip)

    def camera_input_video(self, frame):
        frame = frame.to_ndarray(format="bgr24")
        detections, frame = self.recognize(image=frame)

        frame = np.array(frame)

        return av.VideoFrame.from_ndarray(frame, format="bgr24")

    def recognize(self, image_path=None, image=None, detector_image_size=(640, 640)):
        if image_path is not None:
            image = Image.open(image_path)
            detections = self.detect_signs(model=self.yolo_model, image_path=image_path)
        else:
            resized_image = cv2.resize(image, detector_image_size)
            detections = self.detect_signs(model=self.yolo_model, frame=resized_image)

            original_height, original_width = image.shape[:2]

            detections = self.recalculate_detections(detections, original_height, original_width, detector_image_size)

        detections = self.filter_detected_signs(detections, min_confidence=self.detection_confidence)

        #self.frame_count += 1

        images_to_analyze = []

        image_copy = image.copy()
        if isinstance(image_copy, np.ndarray):
            image_copy = cv2.cvtColor(image_copy, cv2.COLOR_RGB2BGR)
        else:
            image_copy = cv2.cvtColor(np.array(image_copy), cv2.COLOR_RGB2BGR)

        for _, row in detections.iterrows():
            xmin = int(row['xmin'])
            ymin = int(row['ymin'])
            xmax = int(row['xmax'])
            ymax = int(row['ymax'])

            if isinstance(image, np.ndarray):
                cropped_img = Image.fromarray(image_copy[ymin:ymax, xmin:xmax])
            else:
                cropped_img = image.crop((xmin, ymin, xmax, ymax))

            images_to_analyze.append(cropped_img)

        class_label, probs = self.classificator_model.classify(images_to_analyze)

        for i in range(len(class_label)):
            try:
                class_label[i] += " - " + self.sign_translation[class_label[i]]
            except:
                print(f"Translation not found for {class_label[i]}")
                pass

        detections['class_label'] = class_label
        detections['class_confidence'] = probs
        detections.insert(0, 'image', images_to_analyze)

        detections = self.filter_classifications(detections, min_confidence=self.classification_confidence)

        # round probs to 2 decimals
        detections['class_confidence'] = detections['class_confidence'].apply(lambda x: f"{round(x*100, 2)} %")

        # sort by class_label
        detections = detections.sort_values(by='class_label')

        #self.classificator_filter.filter(detections, self.frame_count)

        #print(self.classificator_filter.get_detections())

        if isinstance(image, np.ndarray):
            image_np = image.copy()
        else:
            image_np = np.array(image.convert('RGB'))
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        frame = self.draw_boxes(image_np, detections)

        frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        detections['image'] = detections['image'].apply(lambda img: f"<img style='width: 64px; height: auto;' src=\"data:image/jpeg;base64,{self.image_to_base64(img)}\" />")

        self.add_to_stack(detections)
        self.previous_detections = detections.copy()

        detections.drop(['xmin', 'ymin', 'xmax', 'ymax', 'confidence', 'class', 'name'], axis=1, inplace=True)

        return detections, frame
