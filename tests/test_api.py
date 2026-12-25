
from fastapi.testclient import TestClient
from PIL import Image
from io import BytesIO

from api.main import app

client = TestClient(app)


def create_test_image():
    image = Image.new("RGB", (224, 224), color="red")
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict():
    image = create_test_image()

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] in [
        "pizza",
        "hamburger",
        "sushi",
        "ice_cream",
        "french_fries"
    ]

    assert 0 <= data["confidence"] <= 1


def test_predict_invalid_file():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")}
    )

    assert response.status_code == 400
