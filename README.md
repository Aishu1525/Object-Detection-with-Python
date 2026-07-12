# Object-Detection-with-Python

## Project Overview

Object Detection with Python is a Computer Vision project that detects and identifies multiple objects in images and real-time video streams using Artificial Intelligence and Deep Learning. The system utilizes a pretrained TensorFlow object detection model along with OpenCV to recognize objects, classify them, and draw bounding boxes with confidence scores around each detected object.

The project demonstrates how AI can automatically analyze visual data, making it useful in applications such as surveillance systems, traffic monitoring, autonomous vehicles, robotics, and smart security.

---

## Features

* Detects multiple objects in real time.
* Supports webcam, image, and video input.
* Displays object labels with confidence scores.
* Draws bounding boxes around detected objects.
* Uses a pretrained deep learning model for high accuracy.
* Easy to install and run.

---

## Technologies Used

* **Programming Language:** Python
* **Libraries:** OpenCV, NumPy
* **Framework:** TensorFlow
* **Model:** SSD MobileNet (Pretrained CNN Model)
* **Dataset:** Microsoft COCO Dataset

---

## Project Structure

```text
Object-Detection/
│
├── object_detection.py
├── requirements.txt
├── coco_labels.txt
├── README.md
├── model/
│   ├── checkpoint/
│   ├── saved_model/
│   │   ├── saved_model.pb
│   │   └── variables/
│   └── pipeline.config
├── images/
└── output/
```

---

## System Requirements

### Hardware

* Intel Core i3 Processor or above
* 4 GB RAM (8 GB recommended)
* Webcam (for live detection)

### Software

* Windows 10/11, Linux, or macOS
* Python 3.9 or above
* TensorFlow
* OpenCV
* NumPy

---

## Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/Aishu1525/Object-Detection-with-Python.git
cd object-detection-python
```

### Step 2: Install the required packages

```bash
pip install -r requirements.txt
```

### Step 3: Download the pretrained model

Download the SSD MobileNet TensorFlow model and place it inside the **model/** folder.

### Step 4: Run the project

```bash
python object_detection.py
```

---

## Algorithm

1. Import the required libraries.
2. Load the pretrained TensorFlow model.
3. Load the COCO class labels.
4. Capture frames from the webcam or read an image/video.
5. Preprocess the input frame.
6. Perform object detection.
7. Extract class labels, confidence scores, and bounding boxes.
8. Draw bounding boxes and labels.
9. Display the processed output.
10. Repeat until the user exits.

---

## Dataset

* **Dataset Name:** Microsoft COCO (Common Objects in Context)
* **Number of Images:** 330,000+
* **Object Categories:** 80
* **Annotation Format:** JSON
* **Image Format:** JPG

The pretrained SSD MobileNet model has already been trained using the COCO dataset.

---

## Project Workflow

```text
Start
   │
   ▼
Load TensorFlow Model
   │
   ▼
Capture Image/Video
   │
   ▼
Preprocess Input
   │
   ▼
Run Object Detection
   │
   ▼
Identify Objects
   │
   ▼
Draw Bounding Boxes
   │
   ▼
Display Output
   │
   ▼
End
```

---

## Output

The application displays:

* Detected object names
* Confidence scores
* Bounding boxes around detected objects
* Real-time webcam detection

---

## Applications

* Smart Surveillance
* Traffic Monitoring
* Autonomous Vehicles
* Robotics
* Smart Retail
* Industrial Automation
* Healthcare Imaging

---

## Future Enhancements

* Face Recognition
* Number Plate Detection
* Weapon Detection
* Crowd Analysis
* Custom Object Detection
* Cloud Deployment
* Mobile Application Support

---

## Conclusion

This project demonstrates the implementation of Artificial Intelligence and Computer Vision for real-time object detection using Python. By combining TensorFlow, OpenCV, and a pretrained SSD MobileNet model, the system can accurately identify and locate multiple objects in images and video streams. The project serves as a practical introduction to deep learning-based object detection and provides a strong foundation for building more advanced AI applications.

---
