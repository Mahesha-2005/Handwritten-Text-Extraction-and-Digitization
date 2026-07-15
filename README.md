# Handwritten Text Extraction and Digitization (HWTE)

A Streamlit web app that extracts text from handwritten or printed documents (PDFs and images) using OCR, then lets users export the extracted text as TXT/PDF and translate it into multiple languages.

Built on top of the [docTR](https://github.com/mindee/doctr) OCR library (Mindee), with a custom UI, text export, and translation layer added on top.

## Features

- Upload a document (PDF, PNG, JPG) and select which page to analyze
- Choose from multiple text **detection** architectures (DBNet, FAST, LinkNet, etc.) and **recognition** architectures (CRNN, ViTSTR, PARSeq, etc.)
- Visualize the detection heatmap, OCR bounding boxes, and reconstructed page
- View raw OCR output in JSON format
- Export extracted text as **TXT** or **PDF**
- Translate extracted text into 14 languages (Hindi, Kannada, Tamil, French, Spanish, and more) and download the translation

## Tech Stack

- **OCR Engine:** docTR (PyTorch backend)
- **Frontend:** Streamlit
- **Image Processing:** OpenCV, NumPy, Matplotlib
- **PDF Export:** fpdf2
- **Translation:** googletrans

## System Requirements

| Requirement | Details |
|---|---|
| **OS** | Windows, Linux, or macOS |
| **Python** | 3.9 – 3.11 |
| **RAM** | 8 GB minimum (16 GB recommended for larger documents/models) |
| **GPU** | Optional — runs on CPU, but a CUDA-capable GPU (2GB+ VRAM) speeds up inference significantly |
| **Disk space** | ~2–3 GB free (for dependencies + auto-downloaded model weights) |
| **Internet** | Required on first run only, to auto-download pretrained model weights |

## Models

This project doesn't bundle model weight files directly in the repo (pretrained weights are several hundred MB each). Instead, `backend/pytorch.py` loads them **automatically at runtime** via docTR's model zoo (`pretrained=True`), cached locally after the first download.

**Text Detection architectures available:**
`db_resnet50`, `db_resnet34`, `db_mobilenet_v3_large`, `linknet_resnet18`, `linknet_resnet34`, `linknet_resnet50`, `fast_base`, `fast_small`, `fast_tiny`

**Text Recognition architectures available:**
`crnn_vgg16_bn`, `crnn_mobilenet_v3_small`, `crnn_mobilenet_v3_large`, `master`, `sar_resnet31`, `vitstr_small`, `vitstr_base`, `parseq`, `viptr_tiny`

You can pick any detection + recognition pair from the sidebar dropdowns at runtime — no manual model download or setup needed.

## Sample Data

The `sample_data/` folder includes two sample handwritten documents you can use to test the app immediately after setup:
- `Handwriting-test-dataset-for-OCR-operation.pdf` — general handwritten text sample
- `french-writing.pdf` — handwritten French text sample (useful for testing detection on non-English scripts and the translation feature)

## How It Works (Pipeline)

1. **Document ingestion** — uploaded PDF/image is loaded via `DocumentFile` and split into pages
2. **Text detection** — the selected detection model produces a segmentation heatmap locating text regions on the page
3. **Text recognition** — detected regions are cropped and passed to the recognition model, which converts each into machine-readable text
4. **Post-processing** — binarization and box thresholds (adjustable in the sidebar) refine which regions are accepted as valid text boxes
5. **Reconstruction & export** — the recognized text is reassembled into a synthesized page image and exported as JSON, plain text, or PDF
6. **Translation (optional)** — the extracted text is passed through Google Translate into one of 14 supported languages

## Project Structure

```
├── app.py                  # Main Streamlit app (UI, model params, export, translation)
├── backend/
│   └── pytorch.py          # docTR predictor loading + inference helpers
├── sample_data/
│   ├── Handwriting-test-dataset-for-OCR-operation.pdf
│   └── french-writing.pdf
├── requirements.txt
└── README.md
```

## Setup & Installation

```bash
# Clone the repo
git clone https://github.com/Mahesha-2005/Handwritten-Text-Extraction-and-Digitization.git
cd Handwritten-Text-Extraction-and-Digitization

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Optional: full Unicode support in exported PDFs
Download [DejaVuSans.ttf](https://dejavu-fonts.github.io/) and place it in the project root for full Unicode character support in exported PDFs. Without it, the app falls back to a standard font.

## Running the App

```bash
streamlit run app.py
```

Then open the local URL Streamlit provides (usually `http://localhost:8501`) in your browser.

## Usage

1. Upload a PDF or image from the sidebar
2. Select detection/recognition models and adjust parameters (binarization threshold, box threshold, page orientation options)
3. Click **Analyze page** to run OCR
4. View the extracted text, download it as TXT/PDF, or translate it into another language

## Acknowledgements

This project uses [docTR](https://github.com/mindee/doctr), an open-source OCR library by Mindee, licensed under Apache 2.0.

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
