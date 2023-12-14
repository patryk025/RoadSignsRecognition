import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.tensorboard import SummaryWriter
from torchinfo import summary
from PIL import Image
from torchvision import transforms
import numpy as np
import re
import torch.nn.functional as F
import onnxruntime
import json
from scipy.special import softmax

class Classificator:
    class ConvNet(nn.Module):
        """
        def __init__(self, num_classes=10, image_size=32):
            super(Classificator.ConvNet, self).__init__()

            self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2)
            self.relu1 = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(32, 32, kernel_size=5, stride=1, padding=2)
            self.relu2 = nn.ReLU(inplace=True)
            self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.dropout1 = nn.Dropout2d(p=0.25)
            self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
            self.relu3 = nn.ReLU(inplace=True)
            self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
            self.relu4 = nn.ReLU(inplace=True)
            self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            self.dropout2 = nn.Dropout2d(p=0.25)

            self.image_size = image_size // 4

            self.linear1 = nn.Linear(64 * self.image_size * self.image_size, 256)
            self.relu5 = nn.ReLU(inplace=True)
            self.dropout3 = nn.Dropout(p=0.5)
            self.linear2 = nn.Linear(256, num_classes)

        def forward(self, x):
            self.save_image(self.tensor_to_image(x), "input")
            x = self.relu1(self.conv1(x))
            self.save_image(self.tensor_to_image(x), "conv1")
            x = self.relu2(self.conv2(x))
            self.save_image(self.tensor_to_image(x), "conv2")
            x = self.maxpool1(x)
            self.save_image(self.tensor_to_image(x), "maxpool1")
            x = self.dropout1(x)
            x = self.relu3(self.conv3(x))
            self.save_image(self.tensor_to_image(x), "conv3")
            x = self.relu4(self.conv4(x))
            self.save_image(self.tensor_to_image(x), "conv4")
            x = self.maxpool2(x)
            self.save_image(self.tensor_to_image(x), "maxpool2")
            x = self.dropout2(x)

            x = x.view(x.size(0), -1)
            self.save_image(self.tensor_to_image(x), "classificator_input")

            x = self.relu5(self.linear1(x))
            x = self.dropout3(x)
            x = self.linear2(x)
            return x

        """

        def __init__(self, num_classes=10, image_size=32):
            super(Classificator.ConvNet, self).__init__()

            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=1, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=5, stride=1, padding=2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=0.25),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(p=0.25),
            )

            self.image_size = image_size // 4

            self.classifier = nn.Sequential(
                nn.Linear(64 * self.image_size * self.image_size, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.5),
                nn.Linear(256, num_classes),
            )

        def forward(self, x):
            self.save_image(self.tensor_to_image(x), "input")
            for layer in self.features:
                x = layer(x)
                layer_name = str(layer)
                if layer_name == "Conv2d(3, 32, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))":
                    layer_name = "conv1"
                elif layer_name == "Conv2d(32, 32, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))":
                    layer_name = "conv2"
                elif layer_name == "Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))":
                    layer_name = "conv3"
                elif layer_name == "Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))":
                    layer_name = "conv4"
                elif layer_name == "MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)":
                    layer_name = "maxpool1"
                elif layer_name == "MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)":
                    layer_name = "maxpool2"
                elif layer_name == "Dropout2d(p=0.25, inplace=False)":
                    layer_name = "dropout1"
                elif "ReLU" in layer_name:
                    layer_name = ""
                if layer_name != "":
                    self.save_image(self.tensor_to_image(x), layer_name)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x
        
        def tensor_to_image(self, tensor):
            if tensor.shape[1] == 3:
                numpy_image = tensor.permute(0, 2, 3, 1).cpu().detach().numpy()
                numpy_image = numpy_image[0]
            else:
                numpy_image = tensor.squeeze().cpu().detach().numpy()
                numpy_image = numpy_image[0]

            numpy_image -= numpy_image.min()
            numpy_image /= numpy_image.max()

            return numpy_image
        
        def save_image(self, image, layer):
            if image.shape == ():
                return
            image = Image.fromarray((image * 255).astype(np.uint8))
            image = image.convert("RGB")
            image.save("layer_{}.png".format(layer))

        
        def summary(self, image_size, device):
            summary(self, input_size=(64, 3, image_size, image_size), device=device)

    def __init__(self, num_classes=10, image_size=32, device=None):
        if device is not None:
            self.device = device
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.model = Classificator.ConvNet(num_classes, image_size)
        self.model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.CrossEntropyLoss()
        self.criterion.to(self.device)

        self.num_classes = num_classes
        self.image_size = image_size
        self.save_dir = "saved_models"
        self.epoch = 0
        self.total_iterations = 0
        self.engine = "pytorch" # default engine

    def image_to_tensor(self, image):
        transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"File {image} not found")
            image = Image.open(image)

        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        # convert to RGB
        image = image.convert("RGB")

        if isinstance(image, Image.Image):
            image = transform(image)

        if not torch.is_tensor(image):
            image = torch.tensor(image, dtype=torch.float32)

        return image
    
    def redirect_model(self, device):
        self.model = self.model.to(device)
        self.device = device


    def classify(self, image):
        if isinstance(image, list):
            if len(image) == 0:
                return ([], [])
            images = []
            for img in image:
                img = self.image_to_tensor(img)
                images.append(img)
            image = torch.stack(images)
        else:
            image = self.image_to_tensor(image)

            if len(image.shape) == 3:
                image = image.unsqueeze(0)

        # do the inference
        if isinstance(self.model, onnxruntime.InferenceSession):
            # ONNX Runtime
            image = image.numpy()
            inputs = {self.model.get_inputs()[0].name: image}
            outputs = self.model.run(None, inputs)
            probabilities = softmax(outputs[0], axis=1)
        else:
            # PyTorch
            image = image.to(self.device)
            self.model.eval()
            outputs = self.model(image)
            probabilities = torch.nn.functional.softmax(outputs, dim=1).detach().cpu().numpy()

        predicted_classes_idx = np.argmax(probabilities, axis=1)
        max_probs = np.max(probabilities, axis=1)
        max_probs = max_probs.tolist()        

        if len(self.classifier_labels) > 0:
            predicted_classes = [self.classifier_labels[idx] for idx in predicted_classes_idx]
        else:
            predicted_classes = predicted_classes_idx.tolist()

        return predicted_classes, max_probs

    def test_model(self, dataloader):
        if self.engine != "pytorch":
            print("Engine is not PyTorch. Testing is not supported yet.")
            return
        self.model.eval()
        total_loss = 0.0
        correct = 0
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)

                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / len(dataloader.dataset)

        return avg_loss, accuracy

    def train(self, dataloaders = None, epochs = 10, early_stop = False, patience=5):
        if self.engine != "pytorch":
            print("Engine is not PyTorch. Training is not supported yet.")
            return
        
        self.model.summary(self.image_size, self.device)

        if dataloaders is None:
            print("No dataloader provided. Aborting...")
            return
        
        self.writer = SummaryWriter()
        
        train_dataloader, val_dataloader, test_dataloader = None, None, None

        if len(dataloaders) == 3:
            train_dataloader, val_dataloader, test_dataloader = dataloaders
        elif len(dataloaders) == 2:
            train_dataloader, test_dataloader = dataloaders
        else:
            train_dataloader = dataloaders

        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        best_val_loss = float('inf')
        epochs_no_improve = 0

        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            self.model.train()

            for i, (inputs, labels) in enumerate(train_dataloader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.total_iterations += 1

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                _, predicted = torch.max(outputs, 1)
                correct = (predicted == labels).sum().item()
                running_accuracy = correct / inputs.size(0)

                self.writer.add_scalar('accuracy/train', running_accuracy, self.total_iterations)
                self.writer.add_scalar('loss/train', loss.item(), self.total_iterations)

                print(f'Epoch {epoch+1}/{epochs}, Step {i+1}/{len(train_dataloader)}, training loss: {loss.item():.4f}, accuracy: {running_accuracy*100:.2f}%')

            self.writer.flush()

            if val_dataloader is not None:
                print('Validating...')
                avg_val_loss, accuracy = self.test_model(val_dataloader)

                print(f'Epoch {epoch+1}/{epochs}, validation Loss: {avg_val_loss:.4f}, accuracy: {accuracy*100:.2f}%')

                self.writer.add_scalar('loss/val', avg_val_loss, self.total_iterations)
                self.writer.add_scalar('accuracy/val', accuracy, self.total_iterations)
                self.writer.flush()

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    self.save_models(custom_name="best_model", final=True)
                    epochs_no_improve = 0
                elif early_stop:
                    epochs_no_improve += 1
                    if epochs_no_improve == patience:
                        print("Early stopping triggered")

                        print('Testing...')
                        avg_test_loss, accuracy = self.test_model(test_dataloader)

                        print(f'testing Loss: {avg_test_loss:.4f}, accuracy: {accuracy*100:.2f}%')

                        self.writer.add_scalar('loss/test', avg_test_loss, self.total_iterations)
                        self.writer.add_scalar('accuracy/test', accuracy, self.total_iterations)
                        self.writer.flush()

                        self.save_models(custom_name="final_model", final=True)
                        return
            self.save_models()
        if test_dataloader is not None:
            print('Testing...')
            avg_test_loss, accuracy = self.test_model(test_dataloader)

            print(f'testing Loss: {avg_test_loss:.4f}, accuracy: {accuracy*100:.2f}%')

            self.writer.add_scalar('loss/test', avg_test_loss, self.total_iterations)
            self.writer.add_scalar('accuracy/test', accuracy, self.total_iterations)
            self.writer.flush()
            
        self.save_models(custom_name="final_model", final=True)

    def save_models(self, custom_name = None, final = False, convert_to_onnx = False):
        metadata = {
            'n_classes': self.num_classes,
            'epochs': self.epoch,
            'total_iterations': self.total_iterations
        }

        if custom_name:
            name = custom_name
        else:
            name = f"model_epoch_{self.epoch}_iter_{self.total_iterations}"

        if not convert_to_onnx:
            if final:
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'metadata': metadata
                }, os.path.join(self.save_dir, f"{name}.pt"))
            else:
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'metadata': metadata
                }, os.path.join(self.save_dir, f"{name}.pt"))
        else:
            # TODO: add support for final and non-final models
            metadata_json = json.dumps(metadata)
            with open(os.path.join(self.save_dir, f"{name}_metadata.json"), "w") as json_file:
                json_file.write(metadata_json)

            torch.onnx.export(self.model,
                                torch.randn(1, 3, self.image_size, self.image_size),
                                os.path.join(self.save_dir, f"{name}.onnx"),
                                export_params=True,
                                opset_version=11,
                                do_constant_folding=True,
                                input_names=['input'],
                                output_names=['output'],
                                dynamic_axes={'input': {0: 'batch_size'},
                                            'output': {0: 'batch_size'}})

    def load_model(self, model_path, labels_path, engine):
        self.engine = engine

        print(f'Loading model from {model_path} in {engine}...')
        if engine == 'pytorch':
            model = torch.load(model_path, map_location=self.device)

            self.num_classes = model['metadata']['n_classes']

            # resize last layer
            num_ftrs = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(num_ftrs, self.num_classes)

            """
            original_state_dict = self.model.state_dict()

            new_state_dict = {}

            for key in original_state_dict.keys():
                new_key = key
                new_key = new_key.replace('features.0', 'conv1')
                new_key = new_key.replace('features.2', 'conv2')
                new_key = new_key.replace('features.6', 'conv3')
                new_key = new_key.replace('features.8', 'conv4')
                new_key = new_key.replace('classifier.0', 'linear1')
                new_key = new_key.replace('classifier.3', 'linear2')
                new_state_dict[new_key] = original_state_dict[key]

            self.model.load_state_dict(new_state_dict)
            """
            self.model.load_state_dict(model['model_state_dict'])
            try:
                self.optimizer.load_state_dict(model['optimizer_state_dict'])
            except:
                pass

            self.epoch = model['metadata']['epochs']
            self.total_iterations = model['metadata']['total_iterations']

            self.model.to(self.device)
            self.criterion.to(self.device)

            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)

        elif engine == 'onnx':
            self.model = onnxruntime.InferenceSession(model_path)
            
            # check if metadata file exists
            if os.path.exists(model_path.replace('.onnx', '_metadata.json')):
                metadata = json.load(open(model_path.replace('.onnx', '_metadata.json'), 'r'))
                self.num_classes = metadata['n_classes']
                self.epoch = metadata['epochs']
                self.total_iterations = metadata['total_iterations']
            else:
                # fallback
                print('No metadata file found, trying guessing from model...')
                
                output_shape = self.model.get_outputs()[0].shape
                self.num_classes = output_shape[-1]

                print('Number of classes:', self.num_classes)

                self.epoch = 0
                self.total_iterations = 0
                    
        else:
            raise ValueError("Unsupported model format")
        
        self.classifier_labels = {}
        
        if labels_path:
            with open(labels_path, "r") as f:
                for line in f:
                    idx, label = line.strip().split(",")
                    label = re.sub(r'-B-', '/', label)
                    label = re.sub(r'-C-', '/', label)
                    self.classifier_labels[int(idx)] = label

        """
        if engine == 'pytorch':
            self.model.summary(self.image_size, self.device)
        else:
            print("Summary is not supported for ONNX model yet")

        """