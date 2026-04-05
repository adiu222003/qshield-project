"""
Generate test QR codes for Q-Shield validation.

Creates:
    data/test_qr/benign/     — QR codes for trusted/safe URLs
    data/test_qr/malicious/  — QR codes for phishing/suspicious URLs

Usage:
    python scripts/generate_test_qr.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import qrcode
except ImportError:
    print("Installing qrcode library...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "qrcode[pil]"])
    import qrcode

OUTPUT = Path(__file__).resolve().parent.parent / "data" / "test_qr"

BENIGN_URLS = [
    ("google", "https://www.google.com"),
    ("github", "https://github.com"),
    ("wikipedia", "https://en.wikipedia.org"),
    ("microsoft", "https://www.microsoft.com"),
    ("amazon", "https://www.amazon.com"),
    ("youtube", "https://www.youtube.com"),
    ("stackoverflow", "https://stackoverflow.com"),
    ("reddit", "https://www.reddit.com"),
    ("linkedin", "https://www.linkedin.com"),
    ("apple", "https://www.apple.com"),
]

MALICIOUS_URLS = [
    ("paypal_fake", "http://paypa1-login-security.com/verify"),
    ("amazon_phish", "http://amazon-verify-account.xyz/login"),
    ("microsoft_fake", "http://microsoft-secure-alert.tk/update"),
    ("apple_phish", "http://apple-id-verification.club/confirm"),
    ("netflix_fake", "http://netflix-billing-update.online/payment"),
    ("google_impersonation", "http://google-account-suspended.ga/restore"),
    ("bank_phish", "http://sbi-netbanking-secure.top/otp"),
    ("dhl_scam", "http://dhl-package-tracking.buzz/shipment"),
    ("paypal_typo", "http://paypaI-support.cf/dispute"),
    ("chase_fake", "http://chase-account-locked.icu/unlock"),
]


def generate_qr(url: str, filepath: Path) -> None:
    """Generate a QR code image for the given URL."""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(str(filepath))


def main():
    benign_dir = OUTPUT / "benign"
    malicious_dir = OUTPUT / "malicious"
    benign_dir.mkdir(parents=True, exist_ok=True)
    malicious_dir.mkdir(parents=True, exist_ok=True)

    print("=== Generating Benign QR Codes ===")
    for name, url in BENIGN_URLS:
        path = benign_dir / f"qr_{name}.png"
        generate_qr(url, path)
        print(f"  ✅ {name:25s} → {url}")

    print(f"\n=== Generating Malicious QR Codes ===")
    for name, url in MALICIOUS_URLS:
        path = malicious_dir / f"qr_{name}.png"
        generate_qr(url, path)
        print(f"  🚨 {name:25s} → {url}")

    print(f"\nDone! {len(BENIGN_URLS)} benign + {len(MALICIOUS_URLS)} malicious QR codes saved to:")
    print(f"  {OUTPUT}")


if __name__ == "__main__":
    main()
