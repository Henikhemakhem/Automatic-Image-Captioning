import io
import os
import time
import warnings

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import (
    AutoProcessor,
    BlipProcessor,
    BlipForConditionalGeneration,
    CLIPModel,
)


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {
    "JPEG": {".jpg", ".jpeg"},
    "PNG": {".png"},
    "WEBP": {".webp"},
}
IMAGE_CATEGORIES = (
    (
        "Photograph",
        "a real-life photograph captured with a camera, showing a real scene",
    ),
    ("Painting", "a painting made with paint on a canvas or other surface"),
    ("Drawing", "a hand-drawn illustration, sketch, or line drawing"),
    (
        "Diagram / Schematic",
        "a diagram, chart, map, infographic, or technical schematic",
    ),
    (
        "Other",
        "another kind of image such as a logo, icon, screenshot, or graphic",
    ),
)


class ImageAnalyzer:
    """Loads CLIP and BLIP models once and reuses them."""

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # 1. Load CLIP for image classification
        clip_name = "openai/clip-vit-base-patch32"
        self.clip_processor = AutoProcessor.from_pretrained(clip_name)
        self.clip_model = CLIPModel.from_pretrained(
            clip_name
        ).to(self.device).eval()

        # 2. Load BLIP for image captioning
        blip_name = "Salesforce/blip-image-captioning-base"
        self.blip_processor = BlipProcessor.from_pretrained(blip_name)
        self.blip_model = BlipForConditionalGeneration.from_pretrained(
            blip_name
        ).to(self.device).eval()

        # 3. Classification prompts
        self.category_prompts = [
            f"This is {description}."
            for _, description in IMAGE_CATEGORIES
        ]

    def analyze(self, image):
        with torch.inference_mode():
            # STEP 1: Classify image using CLIP
            clip_inputs = self.clip_processor(
                text=self.category_prompts,
                images=image,
                return_tensors="pt",
                padding=True,
            )
            clip_inputs = {
                key: value.to(self.device)
                for key, value in clip_inputs.items()
            }

            logits = self.clip_model(**clip_inputs).logits_per_image[0]
            probabilities = logits.softmax(dim=0)
            category_index = int(probabilities.argmax().item())
            category = IMAGE_CATEGORIES[category_index][0]
            confidence = float(probabilities[category_index].item())

            # STEP 2: Generate caption using BLIP (same as notebook)
            inputs = self.blip_processor(images=image, return_tensors="pt").to(self.device)
            out = self.blip_model.generate(**inputs)
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True).strip()

        if not caption:
            raise RuntimeError("BLIP returned an empty caption.")

        return {
            "classification": {
                "category": category,
                "confidence": confidence,
            },
            "caption": caption,
        }


def _read_image(upload):
    extension = os.path.splitext(upload.filename or "")[1].lower()
    if extension not in {ext for extensions in ALLOWED_FORMATS.values() for ext in extensions}:
        raise ValueError("Unsupported image format. Upload a JPEG, PNG, or WebP image.")

    contents = upload.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 10 MB upload limit.")
    if not contents:
        raise ValueError("The uploaded file is empty.")

    stream = io.BytesIO(contents)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as image:
                image_format = image.format
                image.verify()
            if image_format not in ALLOWED_FORMATS or extension not in ALLOWED_FORMATS[image_format]:
                raise ValueError("File extension does not match a supported image format.")

            stream.seek(0)
            with Image.open(stream) as image:
                if image.width * image.height > 20_000_000:
                    raise ValueError("Image dimensions exceed the 20 megapixel limit.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except ValueError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
    ) as error:
        raise ValueError("The uploaded file is not a readable image.") from error


def create_app(analyzer=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 1024
    app.extensions["image_analyzer"] = analyzer if analyzer is not None else ImageAnalyzer()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"success": True, "models_loaded": True})

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"success": False, "error": "Request exceeds the 10 MB upload limit."}), 413

    @app.post("/api/analyze-image")
    def analyze_image():
        upload = request.files.get("image")
        if upload is None:
            return jsonify({"success": False, "error": 'Missing image file in the "image" field.'}), 400

        try:
            image = _read_image(upload)
        except ValueError as error:
            return jsonify({"success": False, "error": str(error)}), 400

        started = time.perf_counter()
        try:
            result = app.extensions["image_analyzer"].analyze(image)
        except Exception:
            app.logger.exception("Image analysis failed.")
            return jsonify({"success": False, "error": "Image analysis failed. Please try again."}), 500
        finally:
            image.close()

        return jsonify(
            {
                "success": True,
                **result,
                "processing_time": round(time.perf_counter() - started, 2),
            }
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        use_reloader=False,
    )