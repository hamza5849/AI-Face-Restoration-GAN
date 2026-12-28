"""Hugging Face Space: the same web page, with the AI on a shared free GPU."""
import spaces  # must be imported before anything that uses torch

import base64
import binascii
from pathlib import Path

import gradio as gr
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.restoration import (
    MAX_UPLOAD_MB, NO_FACE_MESSAGE, BadImage, decode_image, encode_png, restore
)

DIST = Path(__file__).parent / "frontend" / "dist"

app = gr.Server()


@spaces.GPU(duration=30)
def restore_on_gpu(image, strength):
    return restore(image, strength)


@app.api(name="restore", concurrency_limit=1)
def restore_photo(image: str, strength: float) -> str:
    """Restore a base64 JPG or PNG. Returns the result as a base64 PNG.

    Photos travel as text rather than files because Gradio keeps uploaded
    files on disk, and this app promises not to save photos.
    """
    if len(image) > MAX_UPLOAD_MB * 1024 * 1024 * 4 / 3 + 4:
        raise gr.Error(f"Image size must be less than {MAX_UPLOAD_MB} MB")
    if not 0 <= strength <= 1:
        raise gr.Error("Strength must be a number from 0 to 1")

    try:
        decoded = decode_image(base64.b64decode(image, validate=True))
    except (BadImage, binascii.Error) as error:
        raise gr.Error(str(error))

    face_count, restored = restore_on_gpu(decoded, strength)
    if face_count == 0:
        raise gr.Error(NO_FACE_MESSAGE)
    return base64.b64encode(encode_png(restored)).decode("ascii")


@app.get("/health")
def health():
    return {"status": "ready"}


@app.get("/")
def page():
    return FileResponse(DIST / "index.html")


@app.get("/favicon.svg")
def favicon():
    return FileResponse(DIST / "favicon.svg")


# Not /assets: Gradio uses that address for its own files
app.mount("/page", StaticFiles(directory=DIST / "page"))

if __name__ == "__main__":
    app.launch(ssr_mode=False, show_error=True)
