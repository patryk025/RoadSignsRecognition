from acgan import ACGAN

acgan = ACGAN(size="big")

acgan.load_model(d_model_path="saved_models/D_model_best.pth", g_model_path="saved_models/G_model_best.pth")

label = acgan.classify("G:/rozpoznawanie_znakow/Bez tytułu.png")

print(label)

# print acgan fixed noise and fixed label
print(acgan.fixed_noise[0])
print(acgan.fixed_label)

image = acgan.generate(1)

print(image)