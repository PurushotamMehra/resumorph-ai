class PDFParser:
    def parse(self, content: bytes) -> str:
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("PDF content must be bytes.")
        if not content:
            raise ValueError("PDF content must not be empty.")
        return "PDF parsing is not implemented yet."
