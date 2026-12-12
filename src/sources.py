"""Tidy the source list of a finished report in code instead of trusting the model.

The report writer merges the analysts' memos, and with them their source lists. The model
tends to carry every memo source into the final list, cited or not, and its numbering can
drift. tidy_sources keeps only the sources the text cites, merges duplicate URLs, and
renumbers sources and citations 1..N in order of first citation.
"""
import re

CITATION = re.compile(r"\[(\d+)\]")
SOURCE_LINE = re.compile(r"^\s*\[(\d+)\]\s*(\S.*?)\s*$")


def _key(source):
    return source.rstrip(".,;/").lower()


def tidy_sources(text, sources_block):
    """Return (text, sources_block) with only cited sources, numbered 1..N.

    A citation whose number has no listed source is removed, since it points nowhere.
    """
    listed = {}
    for line in sources_block.splitlines():
        m = SOURCE_LINE.match(line)
        if m:
            listed.setdefault(int(m.group(1)), m.group(2))

    new_number = {}   # old citation number -> new number
    by_source = {}    # normalised source -> new number, to merge duplicates
    kept = []
    for n in (int(x) for x in CITATION.findall(text)):
        if n in new_number or n not in listed:
            continue
        key = _key(listed[n])
        if key not in by_source:
            kept.append(listed[n])
            by_source[key] = len(kept)
        new_number[n] = by_source[key]

    def renumber(m):
        n = new_number.get(int(m.group(1)))
        return f"[{n}]" if n else ""

    text = CITATION.sub(renumber, text)
    text = re.sub(r"(\[\d+\])(?:\1)+", r"\1", text)  # [1][1] after merging duplicates
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)     # space left before punctuation by a dropped citation
    block = "\n".join(f"[{i}] {s}  " for i, s in enumerate(kept, 1))
    return text, block
