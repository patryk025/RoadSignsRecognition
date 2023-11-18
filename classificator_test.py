from classificator import Classificator
from utils.dataloader import DatasetDataloader

def main():
    print("Image Classificator Test")

    image_size = 32
            
    classificator = Classificator(image_size=image_size)

    classificator.load_model(model_path="saved_models/best_model.pt", labels_path="labels.csv")

    class_prediction = classificator.classify(["../Bez tytułu.png", "../1.png", "../2.png"])

    print(class_prediction)

if __name__ == '__main__':
    main()
