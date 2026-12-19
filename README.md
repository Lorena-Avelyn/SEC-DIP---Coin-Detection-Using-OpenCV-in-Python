# SEC – Coin Detection Using OpenCV in Python

**Name:** Lorena Avelyn R  
**Register Number:** 212224040174

## Aim
To detect coins in an input image using image processing techniques with the OpenCV library in Python.

## Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return blurred

def detect_fractures(preprocessed, original):
    kernel = np.ones((5, 5), np.uint8)
    erosion = cv2.erode(preprocessed, kernel, iterations=1)
    dilation = cv2.dilate(erosion, kernel, iterations=1)
    edges = cv2.Canny(dilation, 50, 150)

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = original.copy()
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
    return result

def present_results(original_image, processed_image):
    original_rgb = cv2.cvtColor(
        original_image, cv2.COLOR_BGR2RGB
    )
    processed_rgb = cv2.cvtColor(
        processed_image, cv2.COLOR_BGR2RGB
    )

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(original_rgb)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Coin Detected Image")
    plt.imshow(processed_rgb)
    plt.axis('off')

    plt.show()

# Main Execution
image_path = 'coinsA.jpng'
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found. Check the file path.")
else:
    preprocessed = preprocess_image(image)
    detected_image = detect_fractures(preprocessed, image)
    present_results(image, detected_image)
```

## Output

<img width="1262" height="630" alt="Screenshot 2026-12-19 145451" src="https://github.com/user-attachments/assets/74102abf-be52-42ae-bfa6-309b5abd94de" />

## Result

Thus, coin detection was performed successfully using image processing techniques with the OpenCV library in Python.

## Libraries Used

- OpenCV (`cv2`)
- NumPy
- Matplotlib

## Image Processing Techniques

1. Grayscale Conversion
2. Gaussian Blurring
3. Erosion
4. Dilation
5. Canny Edge Detection
6. Contour Detection
