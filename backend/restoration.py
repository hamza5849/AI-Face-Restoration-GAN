"""Photo restoration shared by the Flask server and the Hugging Face Space."""
import io
import os
import threading

import cv2
import numpy as np
from PIL import Image

from gfpgan import GFPGANer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
MODEL_PATH = os.path.join(BASE_DIR, "experiments", "pretrained_models", "GFPGANv1.4.pth")

MAX_UPLOAD_MB = 10
MAX_PIXELS = 50_000_000  # refuse images that would exhaust memory when decoded
MAX_SIDE = 4096          # larger photos are reduced to this size
UPSCALE_LIMIT = 2048     # photos up to this size are doubled, larger ones keep their size
DETECTION_SIZE = 1080    # face detection does not need more than this

NO_FACE_MESSAGE = (
    "No face was found. Try a photo where the face is larger and clearly visible"
)

# Loaded once at startup. The model is downloaded if it is not there yet.
restorer = GFPGANer(
    model_path=MODEL_PATH if os.path.isfile(MODEL_PATH) else MODEL_URL,
    upscale=2,
    arch="clean",
    channel_multiplier=2,
    bg_upsampler=None,
)
# The restorer keeps the faces of the current photo in memory, so two photos
# processed at once would mix their faces. Only one may use it at a time.
restorer_lock = threading.Lock()


class BadImage(ValueError):
    """The upload is not an image we can process."""


def decode_image(data):
    """Turn uploaded bytes into a BGR image, respecting the photo's rotation."""
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as header:
            width, height = header.size
    except Image.DecompressionBombError:
        raise BadImage("Image dimensions are too large")
    except Exception:
        raise BadImage("Invalid image file. Please upload a JPG or PNG photo")

    if width * height > MAX_PIXELS:
        raise BadImage("Image dimensions are too large")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise BadImage("Invalid or damaged image file")

    longest = max(image.shape[:2])
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def is_grayscale(image):
    """True for black-and-white photos, allowing for JPEG colour noise."""
    pixels = image.astype(np.int16)
    return float((pixels.max(axis=2) - pixels.min(axis=2)).mean()) < 2


def restore(image, strength):
    """Return (number of faces found, restored image)."""
    upscale = 2 if max(image.shape[:2]) <= UPSCALE_LIMIT else 1

    with restorer_lock:
        _, faces, restored = restorer.enhance(
            image,
            paste_back=True,
            strength=strength,
            upscale=upscale,
            max_det_size=DETECTION_SIZE,
        )

    # The model was trained on colour photos and may tint black-and-white faces
    if faces and is_grayscale(image):
        restored = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
    return len(faces), restored


def encode_png(image):
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Could not encode restored image")
    return buffer.tobytes()
