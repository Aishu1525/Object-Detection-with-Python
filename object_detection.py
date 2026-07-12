import os
import cv2
import numpy as np
import tensorflow as tf

# -----------------------------------------------------
# Load COCO Labels
# -----------------------------------------------------

with open("coco_labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# -----------------------------------------------------
# Load SSD MobileNet Model
# -----------------------------------------------------

print("Loading SSD MobileNet Model...")

detect_fn = tf.saved_model.load("model/saved_model")

print("Model Loaded Successfully!")

# -----------------------------------------------------
# Detection Threshold
# -----------------------------------------------------

CONFIDENCE_THRESHOLD = 0.5


# -----------------------------------------------------
# Detect Objects
# -----------------------------------------------------

def detect_objects(image):

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    input_tensor = tf.convert_to_tensor(rgb)

    input_tensor = input_tensor[tf.newaxis, ...]

    detections = detect_fn(input_tensor)

    return detections


# -----------------------------------------------------
# Draw Bounding Boxes
# -----------------------------------------------------

def draw_boxes(image, detections):

    boxes = detections["detection_boxes"][0].numpy()

    scores = detections["detection_scores"][0].numpy()

    classes = detections["detection_classes"][0].numpy().astype(np.int32)

    num = int(detections["num_detections"][0])

    height, width, _ = image.shape

    for i in range(num):

        if scores[i] < CONFIDENCE_THRESHOLD:
            continue

        ymin, xmin, ymax, xmax = boxes[i]

        left = int(xmin * width)

        top = int(ymin * height)

        right = int(xmax * width)

        bottom = int(ymax * height)

        cv2.rectangle(
            image,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2,
        )

        class_id = classes[i]

        if 1 <= class_id <= len(class_names):
            label = class_names[class_id - 1]
        else:
            label = "Unknown"

        confidence = scores[i] * 100

        text = f"{label} : {confidence:.2f}%"

        cv2.putText(
            image,
            text,
            (left, max(top - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    return image

# -----------------------------------------------------
# Detect Objects in an Image
# -----------------------------------------------------

def detect_image():

    image_path = "images/test.jpg"

    if not os.path.exists(image_path):
        print("Image not found!")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image.")
        return

    print("Detecting objects...")

    detections = detect_objects(image)

    output = draw_boxes(image.copy(), detections)

    os.makedirs("output", exist_ok=True)

    output_path = "output/result.jpg"

    cv2.imwrite(output_path, output)

    print("Detection completed.")
    print("Output saved at:", output_path)

    cv2.imshow("Object Detection - Image", output)

    cv2.waitKey(0)

    cv2.destroyAllWindows()

# -----------------------------------------------------
# Real-Time Webcam Object Detection
# -----------------------------------------------------

def detect_webcam():

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    print("Starting webcam...")
    print("Press Q to quit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        detections = detect_objects(frame)

        output = draw_boxes(frame.copy(), detections)

        cv2.imshow("Real-Time Object Detection", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

    cv2.destroyAllWindows()

# -----------------------------------------------------
# Main Program
# -----------------------------------------------------

if __name__ == "__main__":

    print("\n===== OBJECT DETECTION WITH PYTHON =====")

    print("1. Detect Objects in Image")
    print("2. Detect Objects using Webcam")

    choice = input("Enter your choice (1 or 2): ")

    if choice == "1":
        detect_image()


    elif choice == "2":
        detect_webcam()

    else:
        print("Invalid Choice.")