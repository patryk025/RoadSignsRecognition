import onnx
from onnxruntime.quantization import QuantType, QuantizationMode,quantize_static, QuantFormat,CalibrationDataReader
import onnxruntime
import cv2 
import os 
import numpy as np
from classificator import Classificator
import torch

print("Model converter")

do_quantize = False
do_prune = False

yolo_model_path = 'yolov5/runs/train/yolo_road_det_v2/weights/best.pt'
classification_model_path = 'saved_models/best_model.pt'

print(f"YOLO model: {yolo_model_path}")

"""
# test yolo model

test_image_dir = 'yolov5/data/images/test'
test_annot_dir = 'yolov5/data/labels/test'

if not os.path.exists(test_image_dir):
    print("Test images not found. Skipping test...")
else:
    print("Testing YOLO model...")
    
    yolo_model = torch.hub.load('./yolov5', 'custom', path=yolo_model_path, source='local')

    yolo_model.eval()

    image_names = os.listdir(test_image_dir)

    for image_name in image_names:
        image_path = os.path.join(test_image_dir, image_name)
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = yolo_model(image)

        # compare with annotations
    
"""


print("Converting YOLO model...")

yolo_convert_command = f'python yolov5/export.py --weights {yolo_model_path} --include onnx --dynamic'
os.system(yolo_convert_command)

calibration_dataset = 'dataset/detection/calibration'

# source https://medium.com/@abdelsalam.h.a.a/boosting-yolov5-performance-on-cpu-with-quantization-techniques-for-raspberry-pi4-too-dc2e24f68269

def format_yolov5(frame):
        row, col, _ = frame.shape
        _max = max(col, row)
        result = np.zeros((_max, _max, 3), np.uint8)
        result[0:row, 0:col] = frame
        return result

def _preprocess_images(images_folder: str, height: int, width: int, size_limit=0):
    """
    Loads a batch of images and preprocess them
    parameter images_folder: path to folder storing images
    parameter height: image height in pixels
    parameter width: image width in pixels
    parameter size_limit: number of images to load. Default is 0 which means all images are picked.
    return: list of matrices characterizing multiple images
    """
    image_names = os.listdir(images_folder)
    if size_limit > 0 and len(image_names) >= size_limit:
        batch_filenames = [image_names[i] for i in range(size_limit)]
    else:
        batch_filenames = image_names
    unconcatenated_batch_data = []

    for image_name in batch_filenames:
        image_filepath = images_folder + "/" + image_name
        pillow_img = cv2.imread(image_filepath)
        pillow_img = format_yolov5(pillow_img)
        nchw_data = cv2.dnn.blobFromImage(pillow_img, 1 / 255.0, (height,width), swapRB=True)
        unconcatenated_batch_data.append(nchw_data)
        
    batch_data = np.concatenate(
        np.expand_dims(unconcatenated_batch_data, axis=0), axis=0)
    
    return batch_data

class yolov5_cal_data_reader(CalibrationDataReader):
    def __init__(self, calibration_image_folder: str, model_path: str):
        self.enum_data = None

        # Use inference session to get input shape.
        session = onnxruntime.InferenceSession(model_path, None)
        (_, _, height, width) = session.get_inputs()[0].shape

        # Convert image to input data
        self.nhwc_data_list = _preprocess_images(
            calibration_image_folder, height, width, size_limit=0
        )
        self.input_name = session.get_inputs()[0].name
        self.datasize = len(self.nhwc_data_list)

    def get_next(self):
        if self.enum_data is None:
            self.enum_data = iter(
                [{self.input_name: nhwc_data} for nhwc_data in self.nhwc_data_list]
            )
        return next(self.enum_data, None)

    def rewind(self):
        self.enum_data = None

if do_quantize:
    print("Quantizing YOLO model for CPU usage...")

    model_path = yolo_model_path[:-2] + 'onnx'
    outout_model_quant = yolo_model_path[:-3] + '_cpu.onnx'

    dr = yolov5_cal_data_reader(calibration_dataset, model_path)

    quantize_static(
        model_path,
        outout_model_quant,
        calibration_data_reader=dr,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        nodes_to_exclude=['Mul_275', 'Mul_285', 'Concat_291', 
                        'Mul_328', 'Mul_338', 'Concat_344',
                        'Mul_381', 'Mul_391', 'Concat_397',
                        'Reshape_295','Reshape_348','Reshape_401',
                        'Concat_402'],
        per_channel=False,
        reduce_range=True,
    )

print("Converting classification model...")

classificator = Classificator(device='cpu') # is needed for onnx
classificator.load_model(classification_model_path, None, 'pytorch')
classificator.save_models(custom_name=classification_model_path.split('/')[-1].split('.')[0], convert_to_onnx=True)

if do_quantize:
    #TODO: model quantization for classification
    print("Quantizing classification model for CPU usage...")
    pass