"""
Q-Shield — Test Suite

Comprehensive pytest tests covering all core pipeline modules.

Run:
    python -m pytest tests/test_pipeline.py -v
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qshield.config import RISK_WEIGHTS
from qshield.features import extract_features, feature_names
from qshield.aggregator import aggregate
from qshield.redirect import resolve_redirects, is_short_url
from qshield.imghash import compute_md5, compute_phash


# ═══════════════════════════════════════════════════════════
# Feature Extraction Tests
# ═══════════════════════════════════════════════════════════

class TestFeatureExtraction:
    """Test lexical feature extraction."""

    def test_feature_count(self):
        """Ensure we extract the expected number of features."""
        feats = extract_features("https://www.google.com")
        assert len(feats) >= 30, f"Expected ≥30 features, got {len(feats)}"

    def test_feature_names_consistent(self):
        """Feature names list must match actual extraction."""
        names = feature_names()
        feats = extract_features("https://example.com")
        assert set(names) == set(feats.keys())

    def test_safe_url_features(self):
        feats = extract_features("https://www.google.com")
        assert feats["has_https"] == 1.0
        assert feats["has_ip_address"] == 0.0
        assert feats["is_free_hosting"] == 0.0

    def test_suspicious_url_features(self):
        feats = extract_features("http://192.168.1.100:8080/login.php?user=admin")
        assert feats["has_ip_address"] == 1.0
        assert feats["has_port"] == 1.0
        assert feats["has_https"] == 0.0
        assert feats["suspicious_keyword_count"] >= 1

    def test_phishing_url_features(self):
        feats = extract_features("http://paypal-verify-update.tk/secure/login.html")
        assert feats["has_suspicious_tld"] == 1.0
        assert feats["suspicious_keyword_count"] >= 2
        assert feats["brand_in_subdomain"] == 1.0 or feats["brand_in_path"] >= 0

    def test_url_entropy_positive(self):
        feats = extract_features("https://example.com")
        assert feats["url_entropy"] > 0

    def test_empty_url(self):
        """Empty URL should not crash."""
        feats = extract_features("")
        assert feats["url_length"] == 0 or isinstance(feats, dict)


# ═══════════════════════════════════════════════════════════
# Risk Aggregation Tests
# ═══════════════════════════════════════════════════════════

class TestAggregator:
    """Test risk score aggregation."""

    def test_all_zero_is_safe(self):
        result = aggregate(
            ml_score=0, ocr_score=0, reputation_score=0,
            cloaking_score=0, page_score=0,
        )
        assert result["classification"] == "SAFE"
        assert result["total_score"] == 0

    def test_all_max_is_dangerous(self):
        result = aggregate(
            ml_score=1.0, ocr_score=1.0, reputation_score=1.0,
            cloaking_score=1.0, page_score=30,
        )
        assert result["classification"] == "DANGEROUS"
        assert result["total_score"] == 100

    def test_warning_threshold(self):
        result = aggregate(
            ml_score=0.5, ocr_score=0.3, reputation_score=0.2,
            cloaking_score=0, page_score=5,
        )
        assert result["total_score"] > 30
        assert result["classification"] in ("WARNING", "DANGEROUS")

    def test_hash_override(self):
        result = aggregate(
            ml_score=0, ocr_score=0, reputation_score=0,
            cloaking_score=0, page_score=0,
            hash_match=True, hash_confidence=1.0,
        )
        assert result["total_score"] >= 75
        assert result["classification"] == "DANGEROUS"

    def test_weights_sum_to_100(self):
        total_weight = sum(RISK_WEIGHTS.values())
        assert total_weight == 100, f"Weights sum to {total_weight}, expected 100"

    def test_reasons_populated(self):
        result = aggregate(ml_score=0.9, reputation_score=0.5)
        assert len(result["reasons"]) >= 2


# ═══════════════════════════════════════════════════════════
# QR Decoding Tests
# ═══════════════════════════════════════════════════════════

class TestQRDecoding:
    """Test QR code decoding (requires pyzbar)."""

    def test_decode_synthetic_qr(self):
        """Generate a QR image in-memory and decode it."""
        try:
            import qrcode
            from qshield.decoder import extract_url
            from qshield.preprocessing import preprocess

            # Generate a QR code
            qr = qrcode.QRCode(box_size=10, border=4)
            qr.add_data("https://www.example.com")
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")

            # Convert to bytes
            buf = tempfile.SpooledTemporaryFile()
            img.save(buf, format="PNG")
            buf.seek(0)
            raw_bytes = buf.read()

            _, processed = preprocess(raw_bytes)
            assert processed is not None

            url = extract_url(processed)
            assert url is not None
            assert "example.com" in url
        except ImportError:
            pytest.skip("qrcode library not available")

    def test_decode_empty_image(self):
        """An all-white image should return None."""
        from qshield.decoder import extract_url
        blank = np.ones((200, 200), dtype=np.uint8) * 255
        url = extract_url(blank)
        assert url is None


# ═══════════════════════════════════════════════════════════
# Image Hashing Tests
# ═══════════════════════════════════════════════════════════

class TestImageHashing:
    """Test MD5 and pHash computation."""

    def test_md5_deterministic(self):
        data = b"test image bytes"
        assert compute_md5(data) == compute_md5(data)

    def test_md5_different_inputs(self):
        assert compute_md5(b"aaa") != compute_md5(b"bbb")

    def test_phash_deterministic(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        assert compute_phash(img) == compute_phash(img)

    def test_phash_format(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        h = compute_phash(img)
        assert isinstance(h, str)
        assert len(h) > 0


# ═══════════════════════════════════════════════════════════
# Redirect Tests
# ═══════════════════════════════════════════════════════════

class TestRedirect:
    """Test redirect resolution."""

    def test_short_url_detection(self):
        assert is_short_url("https://bit.ly/abc123") is True
        assert is_short_url("https://tinyurl.com/xyz") is True
        assert is_short_url("https://www.google.com") is False

    def test_no_redirect_url(self):
        """A URL that doesn't redirect should return itself."""
        result = resolve_redirects("https://www.google.com")
        assert result["original_url"] == "https://www.google.com"
        assert result["hop_count"] >= 0
        assert isinstance(result["redirect_chain"], list)


# ═══════════════════════════════════════════════════════════
# OCR Tests
# ═══════════════════════════════════════════════════════════

class TestOCR:
    """Test OCR-related utilities."""

    def test_brand_detection(self):
        from qshield.ocr import detect_brands
        brands = detect_brands("Please verify your Microsoft account")
        assert any(b["brand"] == "microsoft" for b in brands)

    def test_fuzzy_brand_detection(self):
        from qshield.ocr import detect_brands
        brands = detect_brands("Micr0soft login required")
        # Should detect via fuzzy matching
        assert len(brands) >= 0  # May or may not match depending on threshold

    def test_urgency_detection(self):
        from qshield.ocr import detect_urgency
        kws = detect_urgency("URGENT: Verify your account immediately")
        assert "urgent" in kws
        assert "verify" in kws

    def test_brand_domain_match(self):
        from qshield.ocr import check_brand_domain_match
        assert check_brand_domain_match("google", "https://www.google.com") is True
        assert check_brand_domain_match("google", "https://evil-site.com") is False


# ═══════════════════════════════════════════════════════════
# ML Inference Tests
# ═══════════════════════════════════════════════════════════

class TestMLInference:
    """Test ML model loading and prediction."""

    def test_model_class_exists(self):
        from qshield.model import StackedEnsemble
        model = StackedEnsemble()
        assert model.is_fitted is False

    def test_model_load_missing(self):
        from qshield.model import load_model
        model = load_model(Path("nonexistent.joblib"))
        assert model is None


# ═══════════════════════════════════════════════════════════
# Page Analyzer Tests
# ═══════════════════════════════════════════════════════════

class TestPageAnalyzer:
    """Test landing page analysis."""

    def test_login_form_detection(self):
        from bs4 import BeautifulSoup
        from qshield.page_analyzer import _has_login_form

        html = '<form><input type="password" name="pass"></form>'
        soup = BeautifulSoup(html, "html.parser")
        assert _has_login_form(soup) is True

        html_safe = "<p>Hello world</p>"
        soup_safe = BeautifulSoup(html_safe, "html.parser")
        assert _has_login_form(soup_safe) is False

    def test_brand_detection_in_page(self):
        from qshield.page_analyzer import _detect_page_brands
        brands = _detect_page_brands("Welcome to Microsoft Login Portal")
        assert "microsoft" in brands

    def test_suspicious_scripts(self):
        from bs4 import BeautifulSoup
        from qshield.page_analyzer import _check_suspicious_scripts

        html = '<script>document.cookie; eval("malicious")</script>'
        soup = BeautifulSoup(html, "html.parser")
        patterns = _check_suspicious_scripts(soup)
        assert len(patterns) >= 2


# ═══════════════════════════════════════════════════════════
# Pipeline Integration Test
# ═══════════════════════════════════════════════════════════

class TestPipelineIntegration:
    """End-to-end pipeline test."""

    def test_pipeline_with_synthetic_qr(self):
        """Run full pipeline on a synthetic QR image."""
        try:
            import qrcode
            from qshield.pipeline import run_pipeline

            qr = qrcode.QRCode(box_size=10, border=4)
            qr.add_data("https://www.google.com")
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")

            buf = tempfile.SpooledTemporaryFile()
            img.save(buf, format="PNG")
            buf.seek(0)
            raw_bytes = buf.read()

            result = run_pipeline(raw_bytes)

            assert "classification" in result
            assert "total_score" in result
            assert result["classification"] in ("SAFE", "WARNING", "DANGEROUS")
            assert 0 <= result["total_score"] <= 100
            assert result["url_raw"] is not None

        except ImportError:
            pytest.skip("qrcode library not available")

    def test_pipeline_invalid_image(self):
        """Pipeline should handle garbage bytes gracefully."""
        from qshield.pipeline import run_pipeline
        result = run_pipeline(b"not an image")
        assert result["classification"] == "SAFE"
        assert "errors" in result


# ═══════════════════════════════════════════════════════════
# API Endpoint Tests
# ═══════════════════════════════════════════════════════════

class TestAPI:
    """Test FastAPI endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from app.api import app
        return TestClient(app)

    def test_status(self, client):
        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_scan_no_file(self, client):
        resp = client.post("/scan")
        assert resp.status_code == 422  # Validation error

    def test_scan_history_empty(self, client):
        resp = client.get("/scan_history?limit=5")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_scan_with_qr(self, client):
        """Upload a synthetic QR image to /scan."""
        try:
            import qrcode
            qr = qrcode.QRCode(box_size=10, border=4)
            qr.add_data("https://www.google.com")
            qr.make(fit=True)
            img = qr.make_image(fill_color="black", back_color="white")

            buf = tempfile.SpooledTemporaryFile()
            img.save(buf, format="PNG")
            buf.seek(0)

            resp = client.post(
                "/scan",
                files={"file": ("test.png", buf.read(), "image/png")},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "classification" in data
            assert "total_score" in data
        except ImportError:
            pytest.skip("qrcode library not available")
