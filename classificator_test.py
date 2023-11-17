from classificator import Classificator
from utils.dataloader import DatasetDataloader

def main():
    print("Image Classificator Test")

    image_size = 32

    labels = {}
    
    with open("labels.csv", "r") as f:
        for line in f:
            idx, label = line.strip().split(",")
            labels[int(idx)] = label
            
    classificator = Classificator(image_size=image_size)

    classificator.load_model(model_path="saved_models/best_model.pt")

    class_number = classificator.classify("../Bez tytułu.png")

    print(labels[class_number])

if __name__ == '__main__':
    main()
