"""Validated bibliographic metadata and BibTeX export helpers."""

import re
from collections.abc import Mapping
from pathlib import PurePosixPath


REFERENCE_FIELDS = {
    "citation_key": 100,
    "entry_type": 32,
    "title": 1_000,
    "authors": 2_000,
    "year": 10,
    "venue": 1_000,
    "doi": 250,
    "url": 2_000,
}
ENTRY_TYPES = {"article", "inproceedings", "inbook", "techreport", "misc"}


def validate_reference_metadata(value: object) -> dict[str, str]:
    """Return normalized source metadata with bounded, plain-text fields."""
    if not isinstance(value, Mapping):
        raise ValueError("Reference metadata must be a mapping of fields to text values.")
    normalized = {}
    for field, max_length in REFERENCE_FIELDS.items():
        raw = value.get(field, "")
        if not isinstance(raw, str):
            raise ValueError(f"Reference field {field} must be text.")
        text = raw.strip()
        if len(text) > max_length:
            raise ValueError(f"Reference field {field} must be {max_length} characters or fewer.")
        normalized[field] = text

    normalized["entry_type"] = normalized["entry_type"].casefold() or "misc"
    if normalized["entry_type"] not in ENTRY_TYPES:
        raise ValueError("Choose a supported BibTeX type: article, inproceedings, inbook, techreport, or misc.")
    if normalized["year"] and not re.fullmatch(r"\d{4}", normalized["year"]):
        raise ValueError("Year must be four digits, for example 2025.")
    if normalized["citation_key"] and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_:-]*", normalized["citation_key"]):
        raise ValueError("Citation key must start with a letter and contain only letters, numbers, _, :, or -.")
    return normalized


def _escape_bibtex(value: str) -> str:
    """Escape common special characters in a BibTeX field value."""
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
    }
    return "".join(replacements.get(character, character) for character in value)


def _make_citation_key(source: str, metadata: dict[str, str]) -> str:
    if metadata["citation_key"]:
        return metadata["citation_key"]
    author_seed = metadata["authors"].split(" and ", 1)[0]
    author_seed = author_seed.split(",", 1)[0].split()[-1] if author_seed.split() else "paper"
    title_seed = metadata["title"] or PurePosixPath(source).stem
    title_word = next((word for word in re.findall(r"[A-Za-z0-9]+", title_seed) if word), "paper")
    parts = [author_seed, metadata["year"], title_word]
    key = "".join(re.sub(r"[^A-Za-z0-9]", "", part.title()) for part in parts if part)
    return key if key and key[0].isalpha() else f"Paper{key}"


def build_bibtex_export(
    document_names: list[str], metadata_by_source: Mapping[str, object]
) -> tuple[str, list[str]]:
    """Build a BibTeX file and return filenames whose title metadata is missing."""
    entries = []
    missing_titles = []
    used_keys: set[str] = set()
    for source in document_names:
        source_metadata = metadata_by_source.get(source, {})
        metadata = validate_reference_metadata(source_metadata)
        if not metadata["title"]:
            missing_titles.append(source)
            continue

        base_key = _make_citation_key(source, metadata)
        citation_key = base_key
        suffix = 2
        while citation_key.casefold() in used_keys:
            citation_key = f"{base_key}{suffix}"
            suffix += 1
        used_keys.add(citation_key.casefold())

        fields = {"title": metadata["title"], "note": f"Uploaded source file: {source}"}
        for field in ("author", "year"):
            value = metadata["authors"] if field == "author" else metadata[field]
            if value:
                fields[field] = value
        venue_field = "journal" if metadata["entry_type"] == "article" else "booktitle"
        if metadata["venue"]:
            fields[venue_field] = metadata["venue"]
        for field in ("doi", "url"):
            if metadata[field]:
                fields[field] = metadata[field]

        field_lines = [f"  {field} = {{{_escape_bibtex(value)}}}" for field, value in fields.items()]
        entries.append(f"@{metadata['entry_type']}{{{citation_key},\n" + ",\n".join(field_lines) + "\n}")
    return "\n\n".join(entries) + ("\n" if entries else ""), missing_titles
