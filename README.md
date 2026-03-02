# 📄 OCR-to-Markdown (PaddleOCR + spaCy)

> Convert PDF documents to structured Markdown using **PP-StructureV3** with **spaCy** NLP refinement — optimized for **Mac M2 Apple Silicon**.

---

## ✨ Features

| Feature | Description |
|---|---|
| **PP-StructureV3 engine** | Layout-aware parsing with table, formula, and reading-order support |
| **Native Markdown output** | PPStructure generates Markdown directly — no manual text assembly |
| **spaCy NLP refinement** | Sentence segmentation, list detection, paragraph cleanup, entity awareness |
| **Mac M2 optimized** | CPU-only inference tuned for ARM64, 16GB RAM |
| **Scan correction** | Built-in document unwarping for skewed/noisy scans |
| **FastAPI-ready** | Accepts `bytes` input for future API integration |

---

## 🛠️ Mac M2 Setup Guide

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install PaddlePaddle (CPU for Apple Silicon)

```bash
pip install paddlepaddle==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

> **Verify installation:**
> ```bash
> python -c "import paddle; print(paddle.__version__); print(paddle.device.get_device())"
> # Expected: 3.2.1 / cpu
> ```

### 3. Install PaddleOCR + spaCy

```bash
pip install "paddleocr[doc-parser]"
pip install spacy
python -m spacy download en_core_web_sm
```

Or install everything at once:

```bash
pip install paddlepaddle==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### ⚠️ Troubleshooting

| Issue | Solution |
|---|---|
| `No module named 'paddle'` | Ensure you installed from the CPU index URL above |
| `OSError: en_core_web_sm not found` | Run `python -m spacy download en_core_web_sm` |
| High memory usage | Reduce PDF DPI or process fewer pages at a time |
| Slow first run | Model weights are downloaded on first use (~300MB) |

---

## 🚀 Usage

### Command Line

```bash
# Basic usage — outputs <filename>.md alongside the PDF
python ocr_to_markdown.py document.pdf

# Specify output path
python ocr_to_markdown.py document.pdf -o output.md

# Skip spaCy post-processing (raw PPStructure output)
python ocr_to_markdown.py document.pdf --no-nlp

# Verbose debug logging
python ocr_to_markdown.py document.pdf -v
```

### Python API

```python
from ocr_to_markdown import process_pdf, save_markdown

# From a file path
markdown = process_pdf(pdf_path="document.pdf")
save_markdown(markdown, "output.md")

# Without NLP post-processing
markdown = process_pdf(pdf_path="document.pdf", use_nlp=False)
```

---

## 🔌 FastAPI Integration

```python
from fastapi import FastAPI, UploadFile, HTTPException
from ocr_to_markdown import process_pdf

app = FastAPI()

@app.post("/ocr")
async def ocr_endpoint(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    content = await file.read()
    markdown = process_pdf(pdf_bytes=content)
    return {"filename": file.filename, "markdown": markdown}
```

---

## 📁 Project Structure

```
PaddleOCR/
├── ocr_to_markdown.py    # Core module — PP-StructureV3 + spaCy pipeline
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## 🧩 API Reference

| Function | Signature | Purpose |
|---|---|---|
| `setup_paddleocr()` | `() → PPStructure` | Init/cache PP-StructureV3 engine (CPU, layout analysis) |
| `nlp_postprocess()` | `(text: str) → str` | spaCy refinement — sentences, lists, paragraphs, cleanup |
| `process_pdf()` | `(pdf_path?, pdf_bytes?, use_nlp=True) → str` | Full pipeline orchestrator |
| `save_markdown()` | `(md_str, output_path) → str` | Write `.md` file to disk |

---

## ⚙️ GPU Note

This project is configured for **CPU-only** on Mac M2, since PaddlePaddle does not support MPS (Apple GPU) acceleration as of v3.2. If you move to a Linux/CUDA machine:

```python
# In ocr_to_markdown.py, change:
use_gpu=True  # in setup_paddleocr()
```

And install the CUDA variant of PaddlePaddle instead.

---

## 📝 License

MIT
