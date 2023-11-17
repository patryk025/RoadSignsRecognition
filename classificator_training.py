from classificator import Classificator
from utils.dataloader import DatasetDataloader

def main():
    print("Image Classificator Training")

    image_size = 32

    print(f"Loading dataset with image size {image_size}x{image_size}...")

    dataset = DatasetDataloader(root="../dataset/rozpoznawanie", image_size=image_size)

    trainloader, valloader, testloader = dataset.loader(batch_size=64, shuffle=True, num_workers=2)

    num_of_classes = len(dataset.dataset.classes)

    print("Number of classes:", num_of_classes)

    # save labels and index to file

    idx = 0
    with open("labels.csv", "w") as f:
        for label in dataset.dataset.classes:
            f.write(str(idx) + "," + label + "\n")
            idx += 1
            
    classificator = Classificator(num_classes=94, image_size=image_size)

    classificator.train(epochs=100, save_interval=500, dataloaders=(trainloader, valloader, testloader), early_stop=True)

if __name__ == '__main__':
    main()
