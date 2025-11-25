import cv2
import numpy as np

# Known diameter of a coin in mm (e.g., a quarter is about 24.26 mm)
coin_diameter_mm = 24.26

# Load the image
image_path = 'path_to_your_image.jpg'  # Replace with your image path
image = cv2.imread(image_path)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect circles using Hough Transform
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                             param1=50, param2=30, minRadius=0, maxRadius=0)

if circles is not None:
    circles = np.uint16(np.around(circles))
    # Assuming the first circle is the coin for scale
    coin_circle = circles[0][0]  # Take the first detected circle
    coin_radius_px = coin_circle[2]

    # Calculate the scale (mm/pixel)
    scale = coin_diameter_mm / (coin_radius_px * 2)
    print('Scale (mm/pixel):', scale)

    # Estimate the diameter of the ring
    # Assuming the second circle is the ring (this could be modified)
    ring_circle = circles[0][1]  # Take the second detected circle
    ring_radius_px = ring_circle[2]
    ring_diameter_mm = ring_radius_px * 2 * scale
    print('Estimated ring diameter (mm):', ring_diameter_mm)
else:
    print('No circles detected')
