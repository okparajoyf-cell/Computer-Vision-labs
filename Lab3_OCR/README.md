# Lab 3: Optical Character Recognition (OCR)

**Course:** MIT8311 Computer Vision, MIVA Open University
**Notebook:** `MIT8311_Lab3_OCR.ipynb` (Google Colab, T4 GPU)

## Goal
Build and compare two OCR pipelines:
- **Tesseract** (classical, LSTM-based) for clean documents.
- **EasyOCR** (deep learning: CRAFT text detector + CRNN recogniser) for scene text such as street signs.

OCR is a two-stage pipeline: **text detection** (where is the text?) and **text recognition** (what does it say?).

## What the notebook does
1. Installs and configures Tesseract and EasyOCR.
2. Reads a clean document with Tesseract after Otsu thresholding.
3. Reads a "STOP" street sign with EasyOCR and draws a green box with the confidence score.
4. Stress test: runs Tesseract on the same street sign to show where classical OCR fails.
5. Head-to-head table: both engines on both images (error rate and speed).
6. Extension: rescues Tesseract with HSV colour-based preprocessing, and explains why this does not generalise.
7. Extension: benchmark on 50 damaged text images (noise, blur, skew, poor lighting), scored with CER and WER.

## Key results
| Test | Tesseract | EasyOCR |
|---|---|---|
| Clean document (CER) | 0.013 (with Otsu) | 0.039 |
| Street sign "STOP" | Failed: empty / "31 OP" | Correct, 100% confidence |
| Benchmark, 50 damaged images (mean CER) | 0.079 raw → **0.005** preprocessed | 0.027 |
| Benchmark time (50 images, T4 GPU) | 9.5 s raw | **1.7 s** |

## Main takeaways
- Tesseract is excellent on document-style text, especially with preprocessing. Preprocessing cut its error on uneven lighting from 0.323 to 0.000.
- On scene text, Tesseract failed. A shadow split "STOP" into two parts, and it misread "ST" as "31".
- EasyOCR read the sign with no hand-made rules. It learned to separate text from background from data (contextual robustness).
- Preprocessing did not help EasyOCR overall, and it made blurred images worse. Binarisation removes grey-level detail the model uses.
- Trade-off: EasyOCR needs a GPU for good speed. Tesseract runs well on a CPU.

## Tools
Python, OpenCV, Tesseract (pytesseract), EasyOCR (PyTorch), jiwer, pandas, Matplotlib.

## How to run
Open the notebook in Colab, set **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
