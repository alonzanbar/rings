from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
import numpy as np
import cv2

from detect_ring_diameter import estimate_ring_diameter

app = FastAPI()

# Allow CORS for development, adjust/remove in production!
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
KNOWN_COIN_DIAMETER_MM = 24.26  # Replace with actual coin diameter in mm

@app.post("/estimate_diameter/")
async def estimate_diameter(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    result = estimate_ring_diameter(image, KNOWN_COIN_DIAMETER_MM)
    if result is None:
        raise HTTPException(status_code=422, detail="Could not detect both coin and ring.")

    return JSONResponse(
        content={
            "ring_diameter_mm": result,
            "message": f"Estimated ring diameter: {result:.2f} mm"
        }
    )
