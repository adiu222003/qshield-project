"""
Q-Shield — Streamlit User Interface

Premium dark-themed UI for QR code phishing detection.

Features:
    • Upload QR image or scan via webcam
    • Risk score gauge (plotly)
    • Redirect chain display
    • OCR & page analysis details
    • Full explanation output
    • Color-coded verdicts (green/yellow/red)
    • Scan history sidebar
"""

import io
import requests
import streamlit as st
import plotly.graph_objects as go
from PIL import Image
# Need local copy since Streamlit runs this file directly and might not have `qshield` in PYTHONPATH.
RISK_WEIGHTS = {
    "ml": 40,
    "url_heuristic": 35,
    "ocr": 15,
    "reputation": 10,
}
# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Q-Shield — QR Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark premium theme) ──────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .main-header h1 {
        color: #00d4ff;
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #a0a0c0;
        font-size: 1.05rem;
        margin-top: 0.5rem;
    }

    .verdict-safe {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
    }
    .verdict-warning {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #333;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
    }
    .verdict-dangerous {
        background: linear-gradient(135deg, #e53935, #d32f2f);
        color: white;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 700;
    }

    .detail-card {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .detail-card h4 {
        color: #00d4ff;
        margin-bottom: 0.5rem;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }

    .score-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .pill-safe { background: #00b09b; color: white; }
    .pill-warning { background: #f7971e; color: #333; }
    .pill-danger { background: #e53935; color: white; }
</style>
""", unsafe_allow_html=True)

# ── API URL ──────────────────────────────────────────────────
API_BASE = "http://127.0.0.1:8000"


def _risk_gauge(score: int) -> go.Figure:
    """Create a plotly gauge meter for risk score."""
    if score <= 30:
        bar_color = "#00b09b"
    elif score <= 60:
        bar_color = "#f7971e"
    else:
        bar_color = "#e53935"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": "Risk Score", "font": {"size": 20, "color": "#a0a0c0"}},
        number={"suffix": "/100", "font": {"size": 36, "color": "white"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555", "tickwidth": 1},
            "bar": {"color": bar_color, "thickness": 0.75},
            "bgcolor": "#1a1a2e",
            "bordercolor": "#2a2a4a",
            "steps": [
                {"range": [0, 30], "color": "rgba(0,176,155,0.15)"},
                {"range": [30, 60], "color": "rgba(247,151,30,0.15)"},
                {"range": [60, 100], "color": "rgba(229,57,53,0.15)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=50, b=20, l=40, r=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
    )
    return fig


def _verdict_html(classification: str, score: int) -> str:
    cls_map = {
        "SAFE": "verdict-safe",
        "WARNING": "verdict-warning",
        "DANGEROUS": "verdict-dangerous",
    }
    icons = {"SAFE": "✅", "WARNING": "⚠️", "DANGEROUS": "🚨"}
    css = cls_map.get(classification, "verdict-safe")
    icon = icons.get(classification, "")
    return f'<div class="{css}">{icon} {classification} — Score: {score}/100</div>'


def _render_detail_card(title: str, content: str) -> None:
    st.markdown(
        f'<div class="detail-card"><h4>{title}</h4>{content}</div>',
        unsafe_allow_html=True,
    )


def _pill(classification: str) -> str:
    cls_map = {"SAFE": "pill-safe", "WARNING": "pill-warning", "DANGEROUS": "pill-danger"}
    css = cls_map.get(classification, "pill-safe")
    return f'<span class="score-pill {css}">{classification}</span>'


# ── Header ───────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🛡️ Q-Shield</h1>
    <p>Hybrid QR-Code Phishing Detection System</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar: scan history ────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    API_BASE = st.text_input("API URL", value=API_BASE)

    st.markdown("---")
    st.markdown("### 📜 Scan History")
    try:
        response = requests.get(f"{API_BASE}/scan_history?limit=10", timeout=3)
        history = response.json()
    except Exception:
        history = None

    if history is None:
        st.warning("API server not running. Start FastAPI to enable scan history.")
    elif history:
        st.dataframe(history)
    else:
        st.info("No scans yet")


# ── Main content ─────────────────────────────────────────────
tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Camera Scan"])

with tab_upload:
    uploaded = st.file_uploader(
        "Upload a QR code image",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="Supported formats: PNG, JPG, BMP, WebP",
    )

with tab_camera:
    camera_img = st.camera_input("Scan QR code using your webcam")

# Determine which image to use
image_source = uploaded or camera_img

if image_source:
    # Preview
    col_preview, col_result = st.columns([1, 2])

    with col_preview:
        st.markdown("#### 📸 Input Image")
        pil_img = Image.open(image_source)
        st.image(pil_img, use_container_width=True)

    # Call API
    with st.spinner("🔍 Analyzing QR code …"):
        try:
            image_source.seek(0)
            files = {"file": (image_source.name, image_source.read(), "image/png")}
            resp = requests.post(f"{API_BASE}/scan", files=files, timeout=30)
            if resp.status_code != 200:
                st.error(f"API Error: {resp.status_code} — {resp.text}")
                st.stop()
            result = resp.json()
        except requests.ConnectionError:
            st.error(
                "❌ Cannot connect to the Q-Shield API. "
                "Make sure it's running: `uvicorn app.api:app --reload`"
            )
            st.stop()
        except Exception as exc:
            st.error(f"Error: {exc}")
            st.stop()

    with col_result:
        # Verdict badge
        st.markdown(
            _verdict_html(result["classification"], result["total_score"]),
            unsafe_allow_html=True,
        )
        st.markdown("")

        # Risk gauge
        st.plotly_chart(
            _risk_gauge(result["total_score"]),
            use_container_width=True,
        )

    st.markdown("---")

    # ── Details ──────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        # URLs
        st.markdown("#### 🔗 URL Information")
        st.code(f"Raw URL:   {result.get('url_raw', 'N/A')}")
        st.code(f"Final URL: {result.get('url_final', 'N/A')}")

        # Redirect chain
        chain = result.get("redirect_chain", [])
        if chain and len(chain) > 1:
            st.markdown("##### ↪️ Redirect Chain")
            for i, hop in enumerate(chain):
                st.text(f"  {i+1}. {hop}")

        # Score breakdown
        st.markdown("#### 📊 Score Breakdown")
        scores = result.get("scores", {})
        if scores:
            for module, score in scores.items():
                max_w = RISK_WEIGHTS.get(module, 20)
                pct = min((score / max_w) * 100, 100) if max_w else 0
                st.progress(min(pct / 100, 1.0), text=f"{module}: {score:.1f} / {max_w}")

        # ML Classification
        st.markdown("#### 🤖 ML Classification")
        st.info("Machine learning analysis completed.")
        
        override_triggered = result.get("ml_override_triggered")
        if not override_triggered:
            override_triggered = any("High ML" in r for r in result.get("reasons", []))
            
        if override_triggered:
            st.warning("High-confidence phishing indicators detected.")

    with col_b:
        # OCR
        ocr = result.get("ocr_result", {})
        if ocr:
            st.markdown("#### 🔤 OCR Analysis")
            ocr_text = ocr.get("ocr_text", "")
            if ocr_text:
                st.text_area("Extracted Text", ocr_text, height=80, disabled=True)
            brands = ocr.get("brands_detected", [])
            if brands:
                st.warning(f"Brands detected: {', '.join(b['brand'] for b in brands)}")
            if ocr.get("brand_mismatch"):
                st.error(f"⚠️ Brand mismatch: '{ocr.get('mismatched_brand')}' not in domain")

        # Landing page analysis
        page = result.get("page_analysis", {})
        if page and not page.get("error"):
            st.markdown("#### 🌐 Landing Page Analysis")
            cols = st.columns(2)
            with cols[0]:
                val = "✅ YES" if page.get("login_form_detected") else "❌ No"
                st.metric("Login Form", val)
            with cols[1]:
                val = page.get("brand_detected") or "None"
                st.metric("Brand Detected", val)
            cols2 = st.columns(2)
            with cols2[0]:
                val = "✅ Yes" if page.get("domain_match") else "❌ NO"
                st.metric("Domain Match", val)
            with cols2[1]:
                st.metric("Page Risk", f"{page.get('page_risk_score', 0)}/30")

    # Full explanation
    st.markdown("---")
    st.markdown("#### 📝 Full Explanation")
    st.code(result.get("explanation", "No explanation available"), language="text")

    # Latency
    latency = result.get("latency_ms", 0)
    st.caption(f"⏱️ Analysis completed in {latency} ms")

    # Feedback buttons
    st.markdown("---")
    col_fp, col_fn = st.columns(2)
    with col_fp:
        if st.button("👍 Report as Safe (False Positive)", use_container_width=True):
            try:
                requests.post(
                    f"{API_BASE}/report",
                    params={"url": result.get("url_final", ""), "is_false_positive": True},
                    timeout=5,
                )
                st.success("Feedback submitted — thank you!")
            except Exception:
                st.warning("Could not submit feedback")
    with col_fn:
        if st.button("👎 Report as Malicious (False Negative)", use_container_width=True):
            try:
                requests.post(
                    f"{API_BASE}/report",
                    params={"url": result.get("url_final", ""), "is_false_negative": True},
                    timeout=5,
                )
                st.success("Feedback submitted — thank you!")
            except Exception:
                st.warning("Could not submit feedback")

else:
    # Landing state
    st.markdown("""
    <div style="text-align: center; padding: 3rem 0;">
        <h3 style="color: #a0a0c0;">Upload a QR code image or use your camera to begin scanning</h3>
        <p style="color: #666;">Q-Shield will analyze the QR code across 12 detection layers</p>
    </div>
    """, unsafe_allow_html=True)

    # Feature highlights
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("##### 🧬 Image Hashing")
        st.caption("MD5 + pHash blacklist")
    with c2:
        st.markdown("##### 🔗 Redirect Tracing")
        st.caption("Follow short-link chains")
    with c3:
        st.markdown("##### 🤖 ML Detection")
        st.caption("Stacked ensemble model")
    with c4:
        st.markdown("##### 🌐 Page Analysis")
        st.caption("Landing page inspection")
