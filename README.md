# Face Detection Using Haar Cascades with OpenCV and Matplotlib

# NAME : UDHAYA S
# REG NO : 212225230287


## Aim

To develop a Python program using OpenCV to perform the following image processing and computer vision operations:

1. Extract Region of Interest (ROI) from an image.
2. Perform face detection using Haar Cascades in static images.
3. Perform eye detection in images.
4. Perform real-time face detection with labels using a webcam.

## Software Requirements

- Python 3.7 or above
- Anaconda
- OpenCV (`opencv-python`)
- NumPy
- Matplotlib
- Jupyter Notebook or Python IDE (VS Code / PyCharm)


## Algorithm

### I. Load and Display Images

1. Import the required libraries: NumPy, OpenCV, and Matplotlib.
2. Load grayscale images using `cv2.imread()` with flag `0`.
3. Display the images using `plt.imshow()` with `cmap='gray'`.

### II. Load Haar Cascade Classifiers

1. Load the pre-trained Haar Cascade XML files for face detection and eye detection.
2. Initialize the classifiers using `cv2.CascadeClassifier()`.

### III. Perform Face Detection in Images

1. Define a function named `detect_face()` that creates a copy of the input image.
2. Use `face_cascade.detectMultiScale()` to detect faces.
3. Draw white rectangles around the detected faces with thickness 10.
4. Return the processed image containing the detected faces.

### IV. Perform Eye Detection in Images

1. Define a function named `detect_eyes()` that creates a copy of the input image.
2. Use `eye_cascade.detectMultiScale()` to detect eyes.
3. Draw white rectangles around the detected eyes with thickness 10.
4. Return the processed image containing the detected eyes.

### V. Display Detection Results on Images

1. Call the `detect_face()` or `detect_eyes()` function on the loaded images.
2. Display the processed images using `plt.imshow()` with `cmap='gray'`.
3. Highlight the detected regions using rectangular bounding boxes.

### VI. Perform Real-Time Face Detection Using Webcam

1. Capture video from the webcam using `cv2.VideoCapture(0)`.
2. Create a loop to continuously read frames from the webcam.
3. Apply the `detect_face()` function to each video frame.
4. Display the video frames with rectangles around detected faces.
5. Press the ESC key (key code 27) to exit the loop.
6. Release the video capture using `cap.release()`.
7. Close all OpenCV windows using `cv2.destroyAllWindows()`.
## PROGRAM 
~~~ PYTHON

import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('udhaya.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[480:700, 360:520]
mask = np.zeros_like(image)
mask[480:700, 360:520] = roi

segmented_roi = cv2.bitwise_and(image, mask)

segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

edges = cv2.Canny(blurred_image, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')


import urllib.request

url1 = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"

url2 = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"

urllib.request.urlretrieve(url1, "deploy.prototxt")
urllib.request.urlretrieve(url2, "mobilenet_iter_73000.caffemodel")


import cv2
import matplotlib.pyplot as plt

config_file = "deploy.prototxt"
weights = "mobilenet_iter_73000.caffemodel"

net = cv2.dnn.readNetFromCaffe(config_file, weights)

image = cv2.imread("img_2.jpeg")

if image is None:
    print("Error: Image not found. Check the image path.")

else:
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    net.setInput(blob)
    detections = net.forward()

    classes = [
        "background", "aeroplane", "bicycle", "bird", "boat",
        "bottle", "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor"
    ]

    height, width = image.shape[:2]

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            class_id = int(detections[0, 0, i, 1])

            x1 = int(detections[0, 0, i, 3] * width)
            y1 = int(detections[0, 0, i, 4] * height)
            x2 = int(detections[0, 0, i, 5] * width)
            y2 = int(detections[0, 0, i, 6] * height)

            label = classes[class_id]
            text = f"{label}: {confidence * 100:.2f}%"

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, text, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 2
            )

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(image_rgb)
    plt.title("Object Detection using MobileNet-SSD")
    plt.axis("off")
    plt.show()

~~~




## Expected Output
<img width="383" height="490" alt="image" src="https://github.com/user-attachments/assets/d6fea116-ac81-4c7e-8e92-8846a46a6b57" /><br>
<img width="337" height="468" alt="image" src="https://github.com/user-attachments/assets/e95e151a-c54c-4e99-900d-7126aed3ff4e" /><br>
<img width="335" height="468" alt="image" src="https://github.com/user-attachments/assets/13d32382-0dd3-4bcc-a305-15ee8a175abf" /><br>
<img width="325" height="460" alt="image" src="https://github.com/user-attachments/assets/c554e98c-789b-404e-bf6d-1ab08933c94a" /><br>
<img width="332" height="461" alt="image" src="https://github.com/user-attachments/assets/22fe35fc-26b4-4421-bdd8-419e7b407c07" /><br>
<img width="820" height="661" alt="image" src="https://github.com/user-attachments/assets/8a2198d5-08c7-4fd9-aa95-0f7370a65398" />




## Result

Thus, face detection, eye detection, ROI extraction, and real-time face detection using Haar Cascade classifiers were implemented successfully using OpenCV and Matplotlib.
