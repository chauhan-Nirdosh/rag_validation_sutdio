"""Document loading and text extraction helpers.

The app stores uploaded files locally, then this module extracts text from
supported formats. The returned value is always a list of dictionaries so later
RAG phases can chunk, embed, and evaluate each piece with its metadata.
"""

from pathlib import Path
from typing import Any


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded in a user-friendly way."""


class DocumentLoader:
    """Read uploaded documents and return extracted text with metadata."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".png", ".jpg", ".jpeg"}

    def load(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract text from a supported file.

        Args:
            file_path: Path to a file saved under storage/uploads.

        Returns:
            A list of dictionaries. Each dictionary contains text plus metadata
            such as file name, file type, page number, slide number, or row.
        """

        file_path = Path(file_path)
        self._validate_file(file_path)

        file_type = file_path.suffix.lower()

        if file_type == ".pdf":
            return self._load_pdf(file_path)
        if file_type == ".docx":
            return self._load_docx(file_path)
        if file_type == ".xlsx":
            return self._load_xlsx(file_path)
        if file_type == ".pptx":
            return self._load_pptx(file_path)
        if file_type in {".png", ".jpg", ".jpeg"}:
            return self._load_image(file_path)

        supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
        raise DocumentLoadError(f"Unsupported file type '{file_type}'. Supported types: {supported}.")

    def _validate_file(self, file_path: Path) -> None:
        """Check common file problems before format-specific extraction."""

        if not file_path.exists():
            raise DocumentLoadError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise DocumentLoadError(f"Expected a file but received: {file_path}")

        if file_path.stat().st_size == 0:
            raise DocumentLoadError(f"'{file_path.name}' is empty and cannot be extracted.")

        if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise DocumentLoadError(f"Unsupported file type '{file_path.suffix}'. Supported types: {supported}.")

    def _base_metadata(self, file_path: Path) -> dict[str, Any]:
        """Create metadata shared by every extracted record."""

        return {
            "file_name": file_path.name,
            "file_type": file_path.suffix.lower().lstrip("."),
        }

    def _record(self, file_path: Path, text: str, **metadata: Any) -> dict[str, Any] | None:
        """Build one output record, skipping empty text safely."""

        cleaned_text = text.strip()
        if not cleaned_text:
            return None

        record = self._base_metadata(file_path)
        record.update(metadata)
        record["text"] = cleaned_text
        return record

    def _load_pdf(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract one text record per PDF page using PyMuPDF."""

        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise DocumentLoadError("PyMuPDF is not installed. Run: pip install pymupdf") from exc

        records: list[dict[str, Any]] = []

        try:
            with fitz.open(file_path) as document:
                for page_index, page in enumerate(document, start=1):
                    record = self._record(
                        file_path,
                        page.get_text("text"),
                        page_number=page_index,
                    )
                    if record:
                        records.append(record)
        except Exception as exc:
            raise DocumentLoadError(f"Could not read PDF '{file_path.name}': {exc}") from exc

        return records

    def _load_docx(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract text from DOCX paragraphs and tables."""

        try:
            from docx import Document
        except ImportError as exc:
            raise DocumentLoadError("python-docx is not installed. Run: pip install python-docx") from exc

        try:
            document = Document(file_path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not read DOCX '{file_path.name}': {exc}") from exc

        parts: list[str] = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)

        record = self._record(file_path, "\n".join(parts))
        return [record] if record else []

    def _load_xlsx(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract one text record per non-empty Excel row."""

        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise DocumentLoadError("openpyxl is not installed. Run: pip install openpyxl") from exc

        try:
            workbook = load_workbook(file_path, read_only=True, data_only=True)
        except Exception as exc:
            raise DocumentLoadError(f"Could not read XLSX '{file_path.name}': {exc}") from exc

        records: list[dict[str, Any]] = []

        try:
            for sheet in workbook.worksheets:
                for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                    values = [str(value).strip() for value in row if value is not None and str(value).strip()]
                    if not values:
                        continue

                    record = self._record(
                        file_path,
                        " | ".join(values),
                        sheet_name=sheet.title,
                        row_number=row_number,
                    )
                    if record:
                        records.append(record)
        finally:
            workbook.close()

        return records

    def _load_pptx(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract one text record per PowerPoint slide."""

        try:
            from pptx import Presentation
        except ImportError as exc:
            raise DocumentLoadError("python-pptx is not installed. Run: pip install python-pptx") from exc

        try:
            presentation = Presentation(file_path)
        except Exception as exc:
            raise DocumentLoadError(f"Could not read PPTX '{file_path.name}': {exc}") from exc

        records: list[dict[str, Any]] = []

        for slide_number, slide in enumerate(presentation.slides, start=1):
            slide_parts: list[str] = []

            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_parts.append(shape.text)

            record = self._record(
                file_path,
                "\n".join(slide_parts),
                slide_number=slide_number,
            )
            if record:
                records.append(record)

        return records

    def _load_image(self, file_path: Path) -> list[dict[str, Any]]:
        """Extract text from an image using pytesseract OCR."""

        try:
            from PIL import Image
            import pytesseract
        except ImportError as exc:
            raise DocumentLoadError(
                "Image OCR dependencies are not installed. Run: pip install pillow pytesseract"
            ) from exc

        try:
            with Image.open(file_path) as image:
                text = pytesseract.image_to_string(image)
        except pytesseract.TesseractNotFoundError as exc:
            raise DocumentLoadError(
                "Tesseract OCR is not installed or not on PATH. Install the Tesseract app for your operating system."
            ) from exc
        except Exception as exc:
            raise DocumentLoadError(f"Could not OCR image '{file_path.name}': {exc}") from exc

        record = self._record(file_path, text, image_name=file_path.name)
        return [record] if record else []
