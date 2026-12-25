"""Step 7: read the text of an uploaded file (PDF or plain text).

uploads.py runs this file as a separate program: the document arrives on standard
input and its pages leave on standard output, as JSON. So nothing is written to
disk, and a broken or malicious PDF can be stopped without stopping the app.
"""
import io
import json
import sys

from pypdf import PdfReader

from extract_pages import looks_rotated, page_texts


class UnreadableFile(Exception):
    """The message is shown to the visitor."""


def read_pages(data, max_pages):
    """The text of each page. A plain text file is one page."""
    if not data.startswith(b"%PDF"):
        try:
            return [data.decode("utf-8-sig")]
        except UnicodeDecodeError:
            raise UnreadableFile("This is not a PDF or a UTF-8 text file.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UnreadableFile("This PDF is protected by a password.")
        count = len(reader.pages)
        if count > max_pages:
            raise UnreadableFile(f"This PDF has {count} pages; the limit is {max_pages}.")
        return [reader.pages[n - 1].extract_text() or "" if looks_rotated(text) else text
                for n, text in page_texts(io.BytesIO(data))]
    except UnreadableFile:
        raise
    except Exception:
        raise UnreadableFile("This PDF could not be read.")


def main():
    try:
        result = {"pages": read_pages(sys.stdin.buffer.read(), int(sys.argv[1]))}
    except UnreadableFile as error:
        result = {"error": str(error)}
    sys.stdout.buffer.write(json.dumps(result).encode("ascii"))


if __name__ == "__main__":
    main()
