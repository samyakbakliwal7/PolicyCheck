"""Split a document into section-based parents and small child chunks used only for searching."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

PARENT, CHILD, SMALL = 1500, 400, 600
HEADING = re.compile(r"^\s*(?:(?:section|part|clause|annexure|benefit)\s+[\w.]+\b.{0,80}"
                     r"|\d{1,2}(?:\.\d{1,2}){0,3}[.)]?\s+[A-Z][^.]{2,90}"
                     r"|[A-Z][A-Z &/,'()-]{6,80})\s*:?\s*$", re.I)
CAPS_OR_NUMBER = re.compile(r"^\s*(?:section|part|clause|annexure|benefit|\d|[A-Z][A-Z])", re.I)


def is_heading(line):
    if not HEADING.match(line) or not CAPS_OR_NUMBER.match(line):
        return False
    words = re.sub(r"[^A-Za-z]", "", line)
    return bool(re.match(r"\s*(?:\d|section|part|clause|annexure|benefit)", line, re.I)) or words.isupper()


def make_parents(pages):
    """pages: [(page number, text)]. Returns [(start page, text)], which may run over a page break."""
    blocks = []
    for number, text in pages:
        for line in text.splitlines():
            if not line.strip():
                continue
            if not blocks or is_heading(line):
                blocks.append((number, []))
            blocks[-1][1].append((number, line))
    merged = []
    for _, lines in blocks:
        size = sum(len(l) + 1 for _, l in lines)
        # Join a short section to the next one, so a lone heading never becomes a parent.
        if merged and merged[-1][0] < SMALL and merged[-1][0] + size <= PARENT:
            merged[-1] = (merged[-1][0] + size, merged[-1][1] + lines)
        else:
            merged.append((size, list(lines)))
    parents = []
    for _, lines in merged:
        current, length = [], 0
        for number, line in lines:
            if current and length + len(line) + 1 > PARENT:
                parents.append((current[0][0], "\n".join(l for _, l in current)))
                # Carry the last lines over, up to about 150 characters.
                tail = []
                while current and sum(len(l) for _, l in tail) + len(current[-1][1]) <= 150:
                    tail.insert(0, current.pop())
                current, length = tail, sum(len(l) + 1 for _, l in tail)
            current.append((number, line))
            length += len(line) + 1
        if current:
            parents.append((current[0][0], "\n".join(l for _, l in current)))
    return parents


def make_children(text):
    return RecursiveCharacterTextSplitter(chunk_size=CHILD, chunk_overlap=50).split_text(text)


def first_parents(child_hits, limit):
    """Map ranked children to their parents, keeping each parent once at its best rank."""
    return list(dict.fromkeys(child_hits))[:limit]
