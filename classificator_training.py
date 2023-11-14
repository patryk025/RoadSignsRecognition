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

    acgan = Classificator(n_classes=num_of_classes, image_size=image_size)

    acgan.train(epochs=100, max_iter=100000, save_interval=500, dataloaders=(trainloader, valloader, testloader))

if __name__ == '__main__':
    main()
