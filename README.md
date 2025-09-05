# Robbery & Mask Detection with YOLOv11

This is a small project where I trained a YOLOv11 model to detect:

- Intruders
- Medical masks
- No masks (robbery masks included)

The dataset comes from Roboflow, and I fine-tuned a pretrained YOLOv11s model to work with my data.

---

## Example Predictions

Here are a couple of example predictions from the model:

![Example 1](examples/example1.jpg)
![Example 2](examples/example2.jpg)


---

## Dataset

The dataset is **not included** here because it is large, but you can get it from Roboflow.

After downloading, make sure your dataset is structured like this:


robbery-mask-dataset/
├── train/
├── valid/
├── test/
└── data.yaml


---

## Requirements

Install the required packages:

pip install -r requirements.txt


---

## Training

To train the model, run:

from ultralytics import YOLO

model = YOLO("yolo11s.pt")  # pretrained YOLOv11s weights
model.train(data="data.yaml", epochs=10, imgsz=640)


Adjust `epochs` and `imgsz` as needed.

---

## Inference / Predictions

After training, you can run predictions:

from ultralytics import YOLO
from IPython.display import Image, display
import glob

model = YOLO("runs/detect/train/weights/best.pt")

results = model.predict(source="valid/images", conf=0.25, save=True)

# Display first 5 predictions
pred_images = glob.glob("runs/detect/predict/*.jpg")
for img_path in pred_images[:5]:
    display(Image(img_path))


---

## Notes

- The model was trained on a relatively small dataset, so results might vary.  
- Use augmentations like flips, rotation, and brightness changes to improve performance.
