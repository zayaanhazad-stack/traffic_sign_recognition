"""Serve uploaded image predictions through the existing Flask interface."""

from functools import lru_cache
import os

from flask import Flask, render_template, request
from PIL import Image

from inference import Predictor, ROOT


def create_app(checkpoint=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    if checkpoint is None:
        checkpoint = os.environ.get("TRAFFIC_SIGN_MODEL", ROOT / "model.pth")

    @lru_cache(maxsize=1)
    def get_predictor():
        return Predictor(checkpoint)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/predict")
    def upload():
        file = request.files.get("file")
        if not file or not file.filename:
            return "Choose an image to classify.", 400

        try:
            with Image.open(file.stream) as uploaded:
                image = uploaded.convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            return "Upload a valid image.", 400

        try:
            label, confidence = get_predictor().predict(image)
        except FileNotFoundError:
            return "Model checkpoint missing. Run python main.py first.", 503
        return f"{label} ({confidence:.1%})"

    return app


app = create_app()

if __name__ == "__main__":
    app.run(port=5001)
