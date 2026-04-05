# Q-Shield — Hybrid QR-Code Phishing Detection System

> Detect malicious QR codes **before** the user opens the link.

Q-Shield is a multi-layer quishing (QR phishing) detection framework that combines image hashing, computer vision, NLP, URL reputation checks, machine learning, and landing page analysis to classify QR codes as **SAFE**, **WARNING**, or **DANGEROUS**.

---

## Features

| Layer | Technique |
|---|---|
| Image Hash Blacklist | MD5 + perceptual hash matching |
| Image Preprocessing | OpenCV grayscale, denoise, threshold |
| QR Decoding | pyzbar region detection & URL extraction |
| Redirect Resolution | HTTP chain following (max 10 hops) |
| Cloaking Detection | Desktop vs. mobile UA + TF-IDF cosine similarity |
| OCR Context Analysis | Brand detection with fuzzy matching + domain comparison |
| URL Reputation | VirusTotal, Google Safe Browsing, local blacklist |
| Lexical Feature Extraction | ~30 URL features including entropy, domain age |
| ML Classification | Stacked RandomForest + XGBoost → LogReg meta-classifier |
| Landing Page Analysis | Login-form, brand-impersonation, suspicious-script detection |
| Risk Aggregation | Weighted 0–100 score with SAFE / WARNING / DANGEROUS verdict |
| Explanation Engine | Human-readable bullet points + SHAP feature importance |

---

## Architecture

```
QR Image Upload
      ↓
Image Normalization → Hash Blacklist Check
      ↓
Image Preprocessing → QR Decoding
      ↓
Redirect Resolution → Cloaking Detection
      ↓
OCR Context Analysis → URL Reputation Check
      ↓
Lexical Feature Extraction → ML Classification
      ↓
Landing Page Analyzer → Risk Aggregation
      ↓
Explanation Generator → UI Result
```

---

## Quick Start

### 0. Prerequisites (Windows)

| Dependency | Install |
|---|---|
| **Python 3.10+** | [python.org](https://www.python.org/downloads/) |
| **Tesseract OCR** | [Download installer](https://github.com/UB-Mannheim/tesseract/wiki) → install to `C:\Program Files\Tesseract-OCR\` |
| **ZBar** | `pip install pyzbar` installs the Python wrapper; the ZBar DLL is bundled on Windows |

**API Keys (optional):** For full reputation checks set these environment variables:
```bash
set VIRUSTOTAL_API_KEY=your_key_here
set GOOGLE_SAFE_BROWSING_KEY=your_key_here
```
The system works without them — those checks will simply report "no API key configured".

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Bootstrap dataset & train model

```bash
python -m scripts.ingest_dataset
python -m scripts.train
```

### 4. Generate test QR codes (optional)

```bash
python -m scripts.generate_qr
```

### 5. Start FastAPI backend

```bash
uvicorn app.api:app --reload --port 8000
```

### 6. Start Streamlit UI

```bash
streamlit run app/main.py
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/scan` | Upload a QR image for analysis |
| `GET` | `/status` | Health check |
| `POST` | `/report` | Report false positive / negative |
| `GET` | `/scan_history` | Retrieve past scan results |

---

## Project Structure

```
qshield_project/
├── app/
│   ├── api.py          # FastAPI backend
│   └── main.py         # Streamlit UI
├── qshield/
│   ├── config.py       # Centralized constants
│   ├── pipeline.py     # Pipeline orchestrator
│   ├── preprocessing.py
│   ├── decoder.py
│   ├── imghash.py
│   ├── redirect.py
│   ├── cloaking.py
│   ├── ocr.py
│   ├── reputation.py
│   ├── features.py
│   ├── model.py
│   ├── page_analyzer.py
│   ├── aggregator.py
│   ├── explainer.py
│   └── utils.py
├── scripts/
├── data/
├── models/
├── tests/
├── requirements.txt
└── README.md
```

---

## Target Metrics

| Metric | Target |
|---|---|
| Accuracy | ≥ 95 % |
| ROC-AUC | ≥ 0.98 |
| Latency | ≤ 2 seconds |

---

## License

MIT
