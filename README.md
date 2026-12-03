<div align="center">

<img src="assets/logo.svg" alt="logo" width="120" height="120">

# Multi-Object Detection with YOLOv8s

**Upload an image, get bounding boxes, labels and confidence scores from a pretrained YOLOv8s model in a Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8s-00FFFF)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-image%20I%2FO-5C3EE8?logo=opencv&logoColor=white)

<p><a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a></p>

<img src="assets/banner.svg" alt="Multi-object detection: upload an image, OpenCV decodes it, YOLOv8s infers at confidence 0.5, Streamlit shows boxes, labels and scores." width="900">

</div>

## Features

- Streamlit web app (`Hosted_app.py`): upload a JPG, PNG or WEBP, see detections drawn on the image, download the annotated PNG.
- Pretrained Ultralytics `yolov8s.pt` weights (COCO classes) committed in the repo, so no separate download is needed.
- Model inspector: parameter names and shapes, stride, class count and layer list shown under the result.
- Standalone script (`yolov8s_multiobject_detection.py`) for a single image with a matplotlib window, and `model_values.py` to print the model structure in the terminal.

## Architecture

```mermaid
flowchart LR
  U[Uploaded image] --> D[OpenCV decode]
  D --> M[YOLOv8s inference, conf 0.5]
  M --> B[Boxes, labels, scores]
  B --> R[Random-colour overlay]
  R --> O[Streamlit image + PNG download]
```

## Tech stack

Python, Ultralytics YOLOv8s (PyTorch), Streamlit, OpenCV, NumPy, Matplotlib, Pillow, tabulate.

## Quickstart

```bash
git clone https://github.com/RijulBhardwaj/Multi-Object-Detection_YoloV8s.git
cd Multi-Object-Detection_YoloV8s
pip install -r requirements.txt
streamlit run Hosted_app.py          # http://localhost:8501
# or, one image in a window:
python yolov8s_multiobject_detection.py path/to/image.jpg
```

No environment variables are needed (`.env.example` is a placeholder).

## Project structure

```
Hosted_app.py                      Streamlit app
yolov8s_multiobject_detection.py   CLI/matplotlib single-image detection
model_values.py                    prints parameters, hyperparameters, layers
yolov8s.pt                         pretrained weights (about 22 MB)
requirements.txt
```

## Results

The weights are the stock Ultralytics COCO checkpoint (80 classes, for example person, car, dog). This repository does not train or fine-tune a model, so no accuracy figures are reported here.

## Roadmap

- Video and webcam input.
- Confidence slider in the UI (currently fixed at 0.5 in the app).
- Hosted demo (for example Hugging Face Spaces or Streamlit Community Cloud).
- Add a LICENSE file. Note that Ultralytics is AGPL-3.0, which affects how this project can be licensed.

## Acknowledgments

[Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8 and [Streamlit](https://streamlit.io/).
