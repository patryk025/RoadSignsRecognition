from classificator_debug import Classificator
from utils.dataloader import DatasetDataloader

def main():
    print("Image Classificator Test")

    image_size = 32
            
    classificator = Classificator(image_size=image_size)

    classificator.load_model(model_path="models/classificator/v2/best_model.pt", labels_path="labels.csv", engine="pytorch")

    #class_prediction = classificator.classify(["../Bez tytułu.png", "../1.png", "../2.png"])
    #class_prediction = classificator.classify(["../1.png"])
    class_prediction = classificator.classify(["../2.png"])
    #class_prediction = classificator.classify(["../Bez tytułu.png"])

    print(class_prediction)

if __name__ == '__main__':
    main()
