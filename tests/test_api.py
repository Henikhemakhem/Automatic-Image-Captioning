import io
import unittest

from PIL import Image, ImageDraw

from app import create_app


class FakeAnalyzer:
    def analyze(self, image):
        if image.size == (32, 24):
            return {
                "classification": {"category": "Photograph", "confidence": 0.91},
                "caption": "A blue-toned outdoor scene with trees in the distance.",
            }
        return {
            "classification": {"category": "Diagram / Schematic", "confidence": 0.88},
            "caption": "A box connected to a second box by an arrow.",
        }


def image_upload(image, name, image_format):
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    buffer.seek(0)
    return {"image": (buffer, name)}


class ImageApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(analyzer=FakeAnalyzer())
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_health_reports_ready(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["models_loaded"])

    def test_accepts_photo_style_jpeg(self):
        photo = Image.new("RGB", (32, 24), (20, 40, 60))
        draw = ImageDraw.Draw(photo)
        draw.rectangle((0, 12, 31, 23), fill=(55, 110, 75))
        response = self.client.post(
            "/api/analyze-image",
            data=image_upload(photo, "scene.jpg", "JPEG"),
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["classification"]["category"], "Photograph")
        self.assertEqual(payload["caption"], "A blue-toned outdoor scene with trees in the distance.")
        self.assertIn("processing_time", payload)

    def test_accepts_nonphotographic_diagram(self):
        diagram = Image.new("RGB", (64, 32), "white")
        draw = ImageDraw.Draw(diagram)
        draw.rectangle((4, 8, 24, 23), outline="black", width=2)
        draw.rectangle((40, 8, 60, 23), outline="black", width=2)
        draw.line((24, 16, 40, 16), fill="black", width=2)
        response = self.client.post(
            "/api/analyze-image",
            data=image_upload(diagram, "flow.png", "PNG"),
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["classification"]["category"], "Diagram / Schematic"
        )

    def test_rejects_mismatched_extension_and_image_data(self):
        png = Image.new("RGB", (8, 8), "white")
        response = self.client.post(
            "/api/analyze-image",
            data=image_upload(png, "not-a-jpeg.jpg", "PNG"),
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("does not match", response.get_json()["error"])

    def test_rejects_missing_image(self):
        response = self.client.post("/api/analyze-image", data={})
        self.assertEqual(response.status_code, 400)

    def test_rejects_unreadable_image(self):
        response = self.client.post(
            "/api/analyze-image",
            data={"image": (io.BytesIO(b"not an image"), "broken.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("readable image", response.get_json()["error"])

    def test_rejects_oversized_image(self):
        oversized = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
        response = self.client.post(
            "/api/analyze-image",
            data={"image": (oversized, "large.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("10 MB", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
