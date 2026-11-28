import re
from dataclasses import dataclass
from typing import Any

from src.config import settings

HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
CODE_FENCE = "`" * 3


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a semantically coherent chunk with hierarchical metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


def _validate_chunk_params(max_chunk_size: int, overlap: int) -> None:
    """Validates chunk sizing parameters to prevent infinite splitting loops."""
    if max_chunk_size <= 0:
        raise ValueError(f"max_chunk_size must be strictly positive, got {max_chunk_size}.")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}.")
    if overlap >= max_chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly less than max_chunk_size ({max_chunk_size}) "
            "to prevent infinite splitting loops."
        )


def _split_into_atomic_blocks(section_body: str) -> list[tuple[str, bool]]:
    """
    Splits a Markdown section body into atomic blocks of (content, is_code_block).
    Fenced code blocks are kept intact so they are never split mid-snippet.
    """
    blocks: list[tuple[str, bool]] = []
    buffer: list[str] = []
    in_code_block = False

    for line in section_body.splitlines():
        stripped = line.strip()
        if stripped.startswith(CODE_FENCE):
            if not in_code_block:
                prose = "\n".join(buffer).strip()
                if prose:
                    blocks.append((prose, False))
                buffer = [line]
                in_code_block = True
            else:
                buffer.append(line)
                code_block = "\n".join(buffer).strip()
                if code_block:
                    blocks.append((code_block, True))
                buffer = []
                in_code_block = False
        else:
            buffer.append(line)

    remaining = "\n".join(buffer).strip()
    if remaining:
        blocks.append((remaining, in_code_block))

    return blocks


def _split_prose_safely(prose: str, max_chunk_size: int, overlap: int) -> list[str]:
    """
    Splits oversized prose along paragraph, line, or whitespace boundaries.
    Technical identifiers and words are never cut in the middle unless a single
    unbroken token exceeds max_chunk_size.
    """
    prose = prose.strip()
    if not prose:
        return []
    if len(prose) <= max_chunk_size:
        return [prose]

    pieces: list[str] = []
    start = 0
    text_len = len(prose)

    while start < text_len:
        hard_end = min(start + max_chunk_size, text_len)
        if hard_end == text_len:
            tail = prose[start:hard_end].strip()
            if tail:
                pieces.append(tail)
            break

        window = prose[start:hard_end]
        split_offset = -1
        for separator in ("\n\n", "\n", " "):
            pos = window.rfind(separator)
            if pos > max_chunk_size // 4:
                split_offset = pos + len(separator)
                break

        if split_offset <= 0:
            # Avoid cutting mid-word if a whitespace boundary exists anywhere before hard_end
            fallback_space = window.rfind(" ")
            if fallback_space > 0:
                split_offset = fallback_space + 1
            else:
                # Single unbroken token exceeds max_chunk_size
                split_offset = hard_end - start

        end = start + split_offset
        piece = prose[start:end].strip()
        if piece:
            pieces.append(piece)

        if overlap == 0:
            start = end
            continue

        raw_next_start = max(start + 1, end - overlap)
        # Snap next_start forward to a word boundary so technical tokens are never sliced
        if raw_next_start < text_len and not prose[raw_next_start - 1].isspace():
            next_space = prose.find(" ", raw_next_start, end)
            if next_space != -1:
                raw_next_start = next_space + 1
            else:
                raw_next_start = end

        start = max(start + 1, raw_next_start)

    return pieces


def _pack_section_blocks(
    blocks: list[tuple[str, bool]],
    max_chunk_size: int,
    overlap: int,
) -> list[str]:
    """
    Packs atomic prose and fenced code blocks into chunks up to max_chunk_size.
    Fenced code blocks are never broken across chunks.
    """
    packed: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_parts, current_len
        if current_parts:
            packed.append("\n\n".join(current_parts).strip())
            current_parts = []
            current_len = 0

    for block_text, is_code in blocks:
        if is_code:
            candidate_len = len(block_text) if not current_parts else current_len + 2 + len(block_text)
            if candidate_len <= max_chunk_size:
                current_parts.append(block_text)
                current_len = candidate_len
            else:
                flush_current()
                # Emit the entire code block intact even if it exceeds max_chunk_size
                packed.append(block_text)
            continue

        # Prose block
        if len(block_text) <= max_chunk_size:
            candidate_len = len(block_text) if not current_parts else current_len + 2 + len(block_text)
            if candidate_len <= max_chunk_size:
                current_parts.append(block_text)
                current_len = candidate_len
            else:
                flush_current()
                current_parts.append(block_text)
                current_len = len(block_text)
        else:
            flush_current()
            for sub_piece in _split_prose_safely(block_text, max_chunk_size, overlap):
                packed.append(sub_piece)

    flush_current()
    return packed


def chunk_markdown(
    text: str,
    source: str,
    max_chunk_size: int = settings.MAX_CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """
    Splits a Markdown document hierarchically by headings (#, ##, ###, ...) while
    preserving section breadcrumbs in metadata and keeping code blocks and technical
    identifiers intact.
    """
    _validate_chunk_params(max_chunk_size=max_chunk_size, overlap=overlap)

    if not text or not text.strip():
        return []

    lines = text.splitlines()
    sections: list[tuple[str, str, str]] = []
    header_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_code_block = False

    def flush_section() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        section_path = " > ".join(title for _, title in header_stack) or "Document Root"
        section_title = header_stack[-1][1] if header_stack else "Document Root"
        sections.append((section_path, section_title, body))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith(CODE_FENCE):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block:
            match = HEADER_PATTERN.match(line)
            if match:
                flush_section()
                current_lines = [line]
                level = len(match.group(1))
                title = match.group(2).strip()
                while header_stack and header_stack[-1][0] >= level:
                    header_stack.pop()
                header_stack.append((level, title))
                continue

        current_lines.append(line)

    flush_section()

    if not sections:
        sections = [("Document Root", "Document Root", text.strip())]

    safe_source = re.sub(r"[^a-zA-Z0-9_.-]+", "_", source)
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section_path, section_title, section_body in sections:
        header_prefix = f"[Section: {section_path}]\n"
        effective_budget = max(1, max_chunk_size - len(header_prefix))
        effective_overlap = min(overlap, effective_budget - 1) if effective_budget > 1 else 0

        blocks = _split_into_atomic_blocks(section_body)
        packed_bodies = _pack_section_blocks(
            blocks=blocks,
            max_chunk_size=effective_budget,
            overlap=effective_overlap,
        )

        for body_part in packed_bodies:
            chunk_text = f"{header_prefix}{body_part}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{safe_source}::chunk_{chunk_index}",
                    text=chunk_text,
                    metadata={
                        "source": source,
                        "section": section_path,
                        "section_title": section_title,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1

    return chunks
