import base64
import os
import sys

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)  # lets "python backend/app.py" find the packages

from backend.restoration import (  # noqa: E402
    MAX_UPLOAD_MB, NO_FACE_MESSAGE, BadImage, decode_image, encode_png, restore
)

DIST_DIR = os.path.join(BASE_DIR, "frontend", "dist")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
CORS(app)


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify({"error": f"Image size must be less than {MAX_UPLOAD_MB} MB"}), 413


@app.get("/health")
def health():
    return jsonify({"status": "ready"})


@app.get("/")
@app.get("/<path:path>")
def frontend(path="index.html"):
    """Serve the built web page, so one server can run the whole app."""
    if path == "index.html" and not os.path.isfile(os.path.join(DIST_DIR, path)):
        return jsonify({"message": "AI Face Restoration API is running!"})
    return send_from_directory(DIST_DIR, path)


@app.post("/restore")
def restore_image():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded"}), 400

    try:
        strength = float(request.form.get("strength", 1))
    except ValueError:
        strength = -1
    if not 0 <= strength <= 1:
        return jsonify({"error": "Strength must be a number from 0 to 1"}), 400

    try:
        face_count, restored = restore(decode_image(file.read()), strength)
    except BadImage as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Image restoration failed")
        return jsonify({"error": "Restoration failed. Please try another photo"}), 500

    if face_count == 0:
        return jsonify({"error": NO_FACE_MESSAGE}), 422

    encoded = base64.b64encode(encode_png(restored)).decode("ascii")
    return jsonify({
        "message": "Image restored successfully",
        "faces": face_count,
        "image": f"data:image/png;base64,{encoded}",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
