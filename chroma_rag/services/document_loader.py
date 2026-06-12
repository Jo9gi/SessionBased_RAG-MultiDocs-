import os
import pandas as pd
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, TextLoader

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None

try:
    import fitz  # PyMuPDF
    from PIL import Image
except ImportError:
    fitz = None
    Image = None

# =====================================================
# DYNAMIC DOCUMENT LOADER WITH OCR SUPPORT
# =====================================================

# PaddleOCR configuration is intentionally set to use the transformers engine
# and the PP-OCRv6 models for detection + recognition.

_ocr_model = None

def _get_paddle_ocr():
    global _ocr_model
    if PaddleOCR is None:
        raise ImportError(
            "paddleocr is required for OCR support. Install it with 'pip install paddleocr'."
        )

    if _ocr_model is None:
        _ocr_model = PaddleOCR(
            text_detection_model_name="PP-OCRv6_small_det",
            text_recognition_model_name="PP-OCRv6_small_rec",
            engine="transformers",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    return _ocr_model


def _parse_paddle_result(result):
    text_lines = []

    for item in result:
        if isinstance(item, dict):
            if "rec_texts" in item and isinstance(item["rec_texts"], list):
                text_lines.extend([text for text in item["rec_texts"] if text])
            elif "text" in item and isinstance(item["text"], str):
                text_lines.append(item["text"])
            else:
                for value in item.values():
                    if isinstance(value, list):
                        for sub in value:
                            if isinstance(sub, (list, tuple)) and len(sub) >= 2 and isinstance(sub[1], str):
                                text_lines.append(sub[1])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[1], str):
                text_lines.append(item[1])
            elif isinstance(item[1], (list, tuple)) and len(item[1]) >= 1 and isinstance(item[1][0], str):
                text_lines.append(item[1][0])
        elif isinstance(item, str):
            text_lines.append(item)

    return "\n".join(line.strip() for line in text_lines if line and line.strip()).strip()


def _ocr_with_paddle(source):
    ocr = _get_paddle_ocr()
    result = ocr.predict(source)
    return _parse_paddle_result(result)


def _load_scanned_pdf_with_ocr(file_path):
    if fitz is None or Image is None:
        raise ImportError(
            "To OCR scanned PDFs, install pymupdf and Pillow: 'pip install pymupdf Pillow'."
        )

    document = fitz.open(file_path)
    pages = []

    for page_num, page in enumerate(document):
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        page_text = _ocr_with_paddle(image)

        pages.append(Document(
            page_content=page_text,
            metadata={
                "source": file_path,
                "page": page_num + 1,
                "document_type": ".pdf",
                "ocr_type": "paddle_scanned_pdf",
            },
        ))

    return pages


def load_document(file_path):
    """
    Loads and parses a document dynamically based on its file extension.
    Supported extensions: .pdf, .docx, .txt, .xlsx, .xls, and image files via PaddleOCR.
    """

    ext = os.path.splitext(file_path)[1].lower()
    documents = []

    if ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        # OCR images directly before chunking
        documents.append(Document(
            page_content=_ocr_with_paddle(file_path),
            metadata={
                "source": file_path,
                "document_type": ext,
                "ocr_type": "paddle_image",
            },
        ))
        return documents

    if ext == ".pdf":
        # OLD: Use PyMuPDFLoader for PDF text extraction
        # loader = PyMuPDFLoader(file_path)
        # documents = loader.load()

        loader = PyMuPDFLoader(file_path)
        documents = loader.load()

        if not any(doc.page_content.strip() for doc in documents):
            # Scanned PDF fallback: render each page and OCR it with PaddleOCR
            documents = _load_scanned_pdf_with_ocr(file_path)

    elif ext == ".docx":
        # Docx2txtLoader uses the docx2txt package to extract text from Word files
        loader = Docx2txtLoader(file_path)
        documents = loader.load()

    elif ext == ".txt":
        # TextLoader reads raw text files with a specific encoding
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()

    elif ext in [".xlsx", ".xls"]:
        # Excel files can contain multiple sheets. We parse each sheet and format it as text.
        try:
            excel_data = pd.read_excel(file_path, sheet_name=None)  # Load all sheets as dict of DataFrames
            for sheet_name, df in excel_data.items():
                # Convert the dataframe to a clean CSV-like string representation
                df_string = df.to_csv(index=False)
                doc = Document(
                    page_content=f"Sheet Name: {sheet_name}\n\n{df_string}",
                    metadata={
                        "source": file_path,
                        "sheet_name": sheet_name,
                    },
                )
                documents.append(doc)
        except Exception as e:
            raise IOError(f"Failed to read Excel file {file_path}: {str(e)}")

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Standardize metadata keys for all loaded document pages/sheets
    file_name = os.path.basename(file_path)
    for doc in documents:
        doc.metadata["source"] = file_path
        doc.metadata["file_name"] = file_name
        doc.metadata["page"] = doc.metadata.get("page", 0)
        doc.metadata["document_type"] = ext

    return documents
