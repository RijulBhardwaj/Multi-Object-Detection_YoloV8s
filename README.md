<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon owl wearing glasses made of green detection boxes with a class tag above."></td>
<td>
<h1>Multi-Object Detection with YOLOv8s</h1>
<b>Upload an image, get bounding boxes, labels and confidence scores.</b><br>
<b>A pretrained YOLOv8s model behind a Streamlit app.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<img src="https://img.shields.io/badge/PYTHON-3.8%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.8+">
<img src="https://img.shields.io/badge/MODEL-YOLOV8S_COCO-00B8D9?style=for-the-badge&labelColor=0D1117" alt="MODEL: YOLOV8S COCO">
<img src="https://img.shields.io/badge/CONFIDENCE-0.5-F59E0B?style=for-the-badge&labelColor=0D1117" alt="CONFIDENCE: 0.5">
<img src="https://img.shields.io/badge/STACK-ULTRALYTICS_%2B_STREAMLIT-FF4B4B?style=for-the-badge&labelColor=0D1117" alt="STACK: ULTRALYTICS + STREAMLIT">
</p>
<p align="center">
<img src="https://img.shields.io/badge/YOLOv8s-00B8D9?style=flat" alt="YOLOv8s">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white" alt="OpenCV">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat" alt="Matplotlib">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=streamlit+run+Hosted_app.py" alt="Animated terminal line typing: streamlit run Hosted_app.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: an owl is overwhelmed by many objects in a photo, uploads it to a YOLOv8s Streamlit app, and gets boxes, labels and scores back with a PNG download.">

<p><a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a></p>

<img src="assets/banner.svg" alt="Multi-object detection: upload an image, OpenCV decodes it, YOLOv8s infers at confidence 0.5, Streamlit shows boxes, labels and scores." width="900">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish, requirements added, .env untracked (PR #1).
- **2024-11-29**: App and YOLOv8s weights uploaded.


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
