import io
import re
from typing import BinaryIO, Tuple, Union

_VERDICT_START_RE = re.compile(
    r"^\s*(?:final\s+order|judgment\s+(?:and|&)\s+order|judgment\s+order|order\s+and\s+sentence|sentencing\s+order|disposal|conclusion\s+and\s+order)\s*[:\-]?\s*$"
    r"|\b(?:final\s+order\s*[:\-]|we\s+accordingly\s+(?:dismiss|allow|dispose)|"
    r"convicted\s+under\s+(?:section|ipc)\s+[0-9]|sentenced\s+to\s+undergo|appeal\s+is\s+hereby\s+(?:dismissed|allowed))\b",
    flags=re.IGNORECASE | re.MULTILINE,
)


class DocumentReader:
    """
    Extracts and cleans raw text from FIR/judgment documents provided as PDF, DOCX, TXT, or bytes.
    Automatically scrubs boilerplate headers/footers, optionally falls back to OCR for scanned PDFs,
    and splits pre-verdict facts from final verdict/sentencing sections to prevent outcome leakage.
    """

    @staticmethod
    def _try_ocr_pdf(raw_bytes: Union[bytes, None], file_path: Union[str, None]) -> str:
        """Optional OCR fallback using PyMuPDF rasterization + pytesseract (if installed)."""
        try:
            import pytesseract
            from PIL import Image
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz
        except ImportError as exc:
            raise ValueError(
                "PDF contains no selectable text and optional OCR packages (pytesseract + Pillow) are not installed. "
                "Please paste text manually or install pytesseract + Tesseract-OCR."
            ) from exc

        doc = fitz.open(stream=raw_bytes, filetype="pdf") if raw_bytes is not None else fitz.open(str(file_path))
        pages = []
        try:
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(img) or ""
                if text.strip():
                    pages.append(text)
        finally:
            doc.close()
        return "\n".join(pages)

    @staticmethod
    def extract_text_from_pdf(file_input: Union[str, bytes, BinaryIO], enable_ocr: bool = False) -> str:
        """
        Extracts text from a PDF file path, bytes, or file-like object using PyMuPDF
        with a clean fallback to pypdf and optional pytesseract OCR for scanned PDFs.
        """
        raw_bytes: Union[bytes, None] = None
        if isinstance(file_input, (bytes, bytearray)):
            raw_bytes = bytes(file_input)
        elif hasattr(file_input, "read"):
            raw_bytes = file_input.read()

        extracted_pages = []
        fitz_error = None

        # 1. Try PyMuPDF first (fastest and cleanest; prefer modern `pymupdf` over deprecated `fitz`)
        try:
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz
            if raw_bytes is not None:
                doc = fitz.open(stream=raw_bytes, filetype="pdf")
            else:
                doc = fitz.open(str(file_input))
            try:
                for page in doc:
                    text = page.get_text() or ""
                    if text.strip():
                        extracted_pages.append(text)
            finally:
                doc.close()
        except Exception as exc:
            fitz_error = exc
            extracted_pages = []

        # 2. Fallback to pypdf if PyMuPDF is missing or failed
        if not extracted_pages:
            try:
                import pypdf
                if raw_bytes is not None:
                    with io.BytesIO(raw_bytes) as stream:
                        reader = pypdf.PdfReader(stream)
                        for page in reader.pages:
                            text = page.extract_text() or ""
                            if text.strip():
                                extracted_pages.append(text)
                else:
                    with open(str(file_input), "rb") as stream:
                        reader = pypdf.PdfReader(stream)
                        for page in reader.pages:
                            text = page.extract_text() or ""
                            if text.strip():
                                extracted_pages.append(text)
            except Exception as pypdf_err:
                raise RuntimeError(
                    f"Could not extract text from PDF (PyMuPDF: {fitz_error}; pypdf: {pypdf_err})."
                ) from pypdf_err

        raw_text = "\n".join(extracted_pages)
        cleaned = DocumentReader.clean_fir_text(raw_text)

        if not cleaned and enable_ocr:
            ocr_text = DocumentReader._try_ocr_pdf(raw_bytes, None if raw_bytes is not None else str(file_input))
            cleaned = DocumentReader.clean_fir_text(ocr_text)

        if not cleaned:
            raise ValueError(
                "PDF contains no selectable text. If this is a scanned image PDF, enable OCR (requires Tesseract) or paste the text manually."
            )
        return cleaned

    @staticmethod
    def extract_text_from_docx(file_input: Union[str, bytes, BinaryIO]) -> str:
        """Extracts clean paragraph text from a Word (.docx) document."""
        try:
            import docx
        except ImportError as exc:
            raise RuntimeError("python-docx is not installed. Run: pip install python-docx") from exc

        if isinstance(file_input, (bytes, bytearray)):
            document = docx.Document(io.BytesIO(bytes(file_input)))
        elif hasattr(file_input, "read"):
            document = docx.Document(io.BytesIO(file_input.read()))
        else:
            document = docx.Document(str(file_input))

        parts = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text and c.text.strip())
                if row_text:
                    parts.append(row_text)

        cleaned = DocumentReader.clean_fir_text("\n".join(parts))
        if not cleaned:
            raise ValueError("DOCX document contains no readable text.")
        return cleaned

    @staticmethod
    def extract_text(file_input: Union[str, bytes, BinaryIO], filename: str, enable_ocr: bool = False) -> str:
        """Unified dispatcher for PDF, DOCX, and TXT files."""
        ext = (filename or "").lower().rsplit(".", 1)[-1]
        if ext == "pdf":
            return DocumentReader.extract_text_from_pdf(file_input, enable_ocr=enable_ocr)
        if ext == "docx":
            return DocumentReader.extract_text_from_docx(file_input)
        if isinstance(file_input, (bytes, bytearray)):
            return DocumentReader.clean_fir_text(bytes(file_input).decode("utf-8", errors="ignore"))
        if hasattr(file_input, "read"):
            raw = file_input.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
            return DocumentReader.clean_fir_text(text)
        with open(str(file_input), "r", encoding="utf-8", errors="ignore") as f:
            return DocumentReader.clean_fir_text(f.read())

    @staticmethod
    def split_facts_and_verdict(text: str) -> Tuple[str, str, bool]:
        """
        Splits a full court judgment into (facts_only, stripped_verdict, was_stripped)
        so outcome/sentencing paragraphs never leak into Stage 1–4 prediction.
        """
        if not text:
            return "", "", False
        match = _VERDICT_START_RE.search(text)
        # Only strip when a substantial factual body precedes the verdict marker
        if match and match.start() >= 80:
            return text[: match.start()].strip(), text[match.start():].strip(), True
        return text.strip(), "", False

    @staticmethod
    def clean_fir_text(text: str) -> str:
        """
        Cleans extracted document text: removes repetitive headers, police station boilerplate,
        and multiple whitespace breaks while preserving operative factual paragraphs.
        """
        cleaned = re.sub(r"(?i)Page\s+[0-9]+\s+of\s+[0-9]+", "", text)
        cleaned = re.sub(r"(?i)FIR\s+No\.?:?\s*[0-9\/\-]+", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()
