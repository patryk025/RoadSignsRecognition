from acgan import ACGAN

acgan = ACGAN(size="custom", image_size=32, n_classes=94)

acgan.load_model(d_model_path="saved_models/D_model_epoch_38_iter_10000.pt", g_model_path="saved_models/G_model_epoch_38_iter_10000.pt")

#label = acgan.classify("G:/rozpoznawanie_znakow/Bez tytułu.png")

#print(label)

# print acgan fixed noise and fixed label
print(acgan.fixed_noise[0])
print(acgan.fixed_labels)

image = acgan.generate(1)

print(image)

# bind label to image and save everyone in folder test_gen
import os

# Create the test_gen folder if it doesn't exist
if not os.path.exists("test_gen"):
    os.makedirs("test_gen")

labels_desc = open("labels.csv", "r")

label_desc = []

for line in labels_desc:
    label_desc.append(line.split(",")[1].strip())

# Bind label to image and save everyone in folder test_gen
for i in range(len(acgan.fixed_labels)):
    label = label_desc[acgan.fixed_labels[i]]
    image_path = f"test_gen/{label}.png"
    image.save(image_path)
    print(f"Saved image with label {label} at {image_path}")