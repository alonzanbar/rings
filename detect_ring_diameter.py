import cv2
import numpy as np

def estimate_ring_diameter(image: np.ndarray, known_coin_diameter_mm: float) -> float or None:
    """
    Estimate the diameter of a ring in an image, using a coin of known diameter as reference.

    Args:
        image: Image as a numpy array (BGR, as read by cv2).
        known_coin_diameter_mm: The diameter of the coin in millimeters.

    Returns:
        Estimated diameter of the ring in mm, or None if detection fails.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 7)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=50,
        param1=50,
        param2=30,
        minRadius=10,
        maxRadius=0,
    )
    if circles is None or len(circles[0]) < 2:
        return None

    circles = np.uint16(np.around(circles[0]))
    # Sort by diameter (2*radius), largest is likely the ring, next is coin
    diameters = sorted([(2 * c[2], c) for c in circles], reverse=True)
    ring_diameter_px, _ = diameters[0]
    coin_diameter_px, _ = diameters[1]

    pixel_per_mm = coin_diameter_px / known_coin_diameter_mm
    ring_diameter_mm = ring_diameter_px / pixel_per_mm
    return ring_diameter_mm
