import os
import re
import hashlib
from typing import List, Dict, Tuple

import tiktoken


def _read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _md_sections(text: str) -> List[Tuple[str, str]]:
    """Split markdown text into (section_title, body) pairs by heading lines."""
    parts = re.split(r"\n(?=#+\s)", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        lines = p.splitlines()
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else "Body"
        out.append((title, p))
    return out or [("Body", text)]


def chunk_text_by_tokens(text: str, max_tokens: int = 512, overlap: int = 64) -> List[str]:
    """Split text into overlapping token windows using tiktoken cl100k_base."""
    enc = tiktoken.get_encoding("cl100k_base")
    token_ids = enc.encode(text)
    chunks = []
    i = 0
    while i < len(token_ids):
        window = token_ids[i : i + max_tokens]
        chunks.append(enc.decode(window))
        if i + max_tokens >= len(token_ids):
            break
        i += max_tokens - overlap
    return chunks


def load_documents(data_dir: str) -> List[Dict]:
    docs = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith((".md", ".txt")):
            continue
        path = os.path.join(data_dir, fname)
        text = _read_text_file(path)
        for section, body in _md_sections(text):
            docs.append({"title": fname, "section": section, "text": body})
    return docs


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
