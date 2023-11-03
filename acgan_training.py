from acgan import ACGAN
from utils.acgan_dataset import ACGANDataset

def main():
    print("ACGAN Training")

    image_size = 128

    print(f"Loading dataset with image size {image_size}x{image_size}...")

    dataset = ACGANDataset(root="../dataset/rozpoznawanie", image_size=128)

    trainloader, valloader, testloader = dataset.loader(batch_size=128, shuffle=True, num_workers=2)

    num_of_classes = len(dataset.dataset.classes)

    print("Number of classes:", num_of_classes)

    acgan = ACGAN(n_classes=num_of_classes, size="big")

    acgan.train(epochs=100, max_iter=100000, save_interval=1000, dataloaders=(trainloader, valloader, testloader))

if __name__ == '__main__':
    main()
