import io
import re
from typing import Union, BinaryIO


class DocumentReader:
    """
    Extracts and cleans raw text from FIR documents provided as PDF, TXT, or bytes.
    Automatically scrubs boilerplate headers, footers, and page numbers.
    """

    @staticmethod
    def extract_text_from_pdf(file_input: Union[str, bytes, BinaryIO]) -> str:
        """
        Extracts text from a PDF file path, bytes, or file-like object using PyMuPDF
        with a clean fallback to pypdf.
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
        if not cleaned:
            raise ValueError(
                "PDF contains no selectable text. If this is a scanned image PDF, please paste the FIR text manually or run OCR."
            )
        return cleaned

    @staticmethod
    def clean_fir_text(text: str) -> str:
        """
        Cleans extracted PDF text: removes repetitive headers, police station boilerplate,
        and multiple whitespace breaks while preserving operative factual paragraphs.
        """
        cleaned = re.sub(r"(?i)Page\s+[0-9]+\s+of\s+[0-9]+", "", text)
        cleaned = re.sub(r"(?i)FIR\s+No\.?:?\s*[0-9\/\-]+", "", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()
