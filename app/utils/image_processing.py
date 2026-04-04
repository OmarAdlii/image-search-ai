import io
from PIL import Image


SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF","JPG","TIFF","jfif"}


def load_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))

    if image.format not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {image.format}")

    if image.mode != "RGB":
        image = image.convert("RGB")
    return image

if __name__ == "__main__":
    # Example usage
    with open(r"E:\snapdeal\image_search\data\products\iphone17.webp", "rb") as f:
        img_data = f.read()
    img = load_image(img_data)
    print(f"Loaded image size: {img.size}, format: {img.format}")