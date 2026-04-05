"""
Q-Shield — QR Code Generator (Testing Utility)

Generates sample QR code images for both benign and malicious URLs
to facilitate testing of the detection pipeline.

Usage:
    python -m scripts.generate_qr
"""

import sys
from pathlib import Path

import qrcode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qshield.utils import get_logger

logger = get_logger("generate_qr")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "test_qr"

SAMPLES = [
    ("google_safe.png",        "https://www.google.com"),
    ("github_safe.png",        "https://www.github.com"),
    ("wikipedia_safe.png",     "https://www.wikipedia.org"),
    ("phishing_paypal.png",    "http://paypa1-verify.com/update"),
    ("phishing_microsoft.png", "http://secure-login-microsoft.tk/auth"),
    ("phishing_apple.png",     "http://apple-id-verify.ml/account/suspend"),
    ("phishing_ip.png",        "http://192.168.1.100/banking/login.php"),
    ("phishing_amazon.png",    "http://amazon-order-confirm.cf/track?id=12345"),
]


def generate() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, url in SAMPLES:
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=4,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        path = OUTPUT_DIR / filename
        img.save(str(path))
        logger.info("Generated %s → %s", filename, url)

    logger.info("All QR codes saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    generate()
