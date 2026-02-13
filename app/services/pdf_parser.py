from dataclasses import dataclass
from typing import Dict, List

import fitz

from app.config import settings


@dataclass
class ParsedChunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str
    page: int
    keywords: List[str]


class PDFParser:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse(self, pdf_path: str, doc_id: str) -> List[ParsedChunk]:
        with fitz.open(pdf_path) as doc:
            toc_ranges = self._build_toc_ranges(doc)

            chunks: List[ParsedChunk] = []
            global_idx = 0
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                text = page.get_text("text").strip()
                if not text:
                    continue

                section = self._section_for_page(page_idx + 1, toc_ranges)
                for piece in self._split_text(text):
                    chunk_id = f"{doc_id}:{global_idx}"
                    global_idx += 1
                    chunks.append(
                        ParsedChunk(
                            chunk_id=chunk_id,
                            doc_id=doc_id,
                            text=piece,
                            section=section,
                            page=page_idx + 1,
                            keywords=self._extract_keywords(piece),
                        )
                    )

            return chunks

    def _build_toc_ranges(self, doc: fitz.Document) -> List[Dict[str, int | str]]:
        toc = doc.get_toc(simple=True)
        if not toc:
            return []

        ranges: List[Dict[str, int | str]] = []
        for i, (_, title, start_page) in enumerate(toc):
            end_page = len(doc)
            if i + 1 < len(toc):
                end_page = int(toc[i + 1][2]) - 1
            ranges.append(
                {
                    "title": title.strip() or "Untitled",
                    "start": int(start_page),
                    "end": max(int(start_page), int(end_page)),
                }
            )
        return ranges

    def _section_for_page(self, page: int, toc_ranges: List[Dict[str, int | str]]) -> str:
        for entry in toc_ranges:
            if int(entry["start"]) <= page <= int(entry["end"]):
                return str(entry["title"])
        return "General"

    def _split_text(self, text: str) -> List[str]:
        clean = " ".join(text.split())
        if len(clean) <= self.chunk_size:
            return [clean]

        output: List[str] = []
        start = 0
        while start < len(clean):
            end = min(start + self.chunk_size, len(clean))
            output.append(clean[start:end])
            if end == len(clean):
                break
            start = max(0, end - self.chunk_overlap)
        return output

    def _extract_keywords(self, text: str) -> List[str]:
        # Lightweight keyword extraction: keep unique long-enough tokens as retrievable hints.
        words = [w.strip(".,()[]{}:;!?\"'`") for w in text.split()]
        filtered: List[str] = []
        seen = set()
        for w in words:
            if len(w) < 2:
                continue
            token = w.lower()
            if token in seen:
                continue
            seen.add(token)
            filtered.append(w)
            if len(filtered) >= 8:
                break
        return filtered


def build_default_parser() -> PDFParser:
    return PDFParser(settings.chunk_size, settings.chunk_overlap)
