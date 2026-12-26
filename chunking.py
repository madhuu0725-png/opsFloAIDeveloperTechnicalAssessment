"""Line-aware chunking: whole instructions stay together, with one line of overlap."""


def chunk_text(text: str, size: int = 220) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    title, chunks, current = lines[0], [], []
    for line in lines[1:]:
        if current and len(" ".join(current + [line])) > size:
            chunks.append(current)
            current = current[-1:]  # overlap
        current.append(line)
    if current:
        chunks.append(current)
    # Prefix the document title so every chunk keeps its context.
    return [f"{title}: {' '.join(c)}" for c in chunks]
