import csv
import os
from PIL import Image

annotations_dir = './annotations'

images_dir = '.'

for csv_file in os.listdir(annotations_dir):
    if not csv_file.endswith('.csv'):
        continue

    with open(os.path.join(annotations_dir, csv_file)) as csvfile:
        reader = csv.DictReader(csvfile)

        for row in reader:
            image_path = os.path.join(images_dir, row['Path'])

            image = Image.open(image_path)

            image_width, image_height = image.size

            x1 = int(row['Roi.X1'])
            y1 = int(row['Roi.Y1'])
            x2 = int(row['Roi.X2'])
            y2 = int(row['Roi.Y2'])

            x_center = (x1 + x2) / (2 * image_width)
            y_center = (y1 + y2) / (2 * image_height)
            width = (x2 - x1) / image_width
            height = (y2 - y1) / image_height

            txt_file = os.path.splitext(row['Path'])[0] + '.txt'
            txt_path = os.path.join(annotations_dir, txt_file)

            with open(txt_path, 'a') as f:
                f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
