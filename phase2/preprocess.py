"""Shared photo preprocessing: pad to a square, then shrink to 32x32."""
from PIL import Image, ImageOps

PAD_COLOR = (128, 128, 128)  # change here if you prefer e.g. light blue (200, 220, 240)


def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    side = max(image.size)
    image = ImageOps.pad(image, (side, side), color=PAD_COLOR, centering=(0.5, 0.5))
    return image.resize((32, 32), Image.Resampling.LANCZOS)