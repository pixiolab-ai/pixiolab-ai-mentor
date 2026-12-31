import re
import pymupdf  # PyMuPDF

def page_words(pdf_path: str) -> list[dict]:
    """Every word with its page and box, from the PDF text layer."""
    words = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            for x0, y0, x1, y1, text, *_ in page.get_text("words"):
                words.append({"page": page.number, "text": text,
                              "bbox": (x0, y0, x1, y1)})
    return words

def norm(s: str) -> str:
    """Compare loosely: case, spaces, thousands separators, currency."""
    return re.sub(r"[\s,$€£]", "", s).lower()

def locate(value: str, words: list[dict], max_span: int = 12) -> dict:
    """Find the word span that spells `value`; return page + union box."""
    target = norm(value)
    for i, first in enumerate(words):
        span = ""
        for j in range(i, min(i + max_span, len(words))):
            if words[j]["page"] != first["page"]:
                break
            span += norm(words[j]["text"])
            if span == target:
                xs0, ys0, xs1, ys1 = zip(*(w["bbox"] for w in words[i:j + 1]))
                return {"match": "found", "page": first["page"],
                        "bbox": (min(xs0), min(ys0), max(xs1), max(ys1))}
            if not target.startswith(span):
                break
    return {"match": "none"}            # unsupported: never auto-approve
