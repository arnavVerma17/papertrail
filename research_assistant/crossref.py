"""DOI metadata lookup through Crossref's public REST API."""

import json
import re
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen

from .references import validate_reference_metadata


def normalize_doi(value: str) -> str:
    """Accept a DOI, doi: prefix, or doi.org URL and return the DOI string."""
    doi = value.strip().strip("<> \t\r\n")
    doi = re.sub(r"^doi\s*:\s*", "", doi, flags=re.IGNORECASE)
    if doi.casefold().startswith((
        "https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/"
    )):
        doi = unquote(urlsplit(doi).path.lstrip("/"))
    doi = doi.rstrip(".,;)")
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        raise ValueError("Enter a DOI such as 10.1038/s41586-020-2649-2 or a doi.org link.")
    return doi


def _first_text(value: object) -> str:
    if isinstance(value, list):
        return next((item.strip() for item in value if isinstance(item, str) and item.strip()), "")
    return ""


def _publication_year(record: dict) -> str:
    for field in ("published-print", "published-online", "issued", "created"):
        date_object = record.get(field, {})
        date_parts = date_object.get("date-parts", []) if isinstance(date_object, dict) else []
        if date_parts and isinstance(date_parts[0], list) and date_parts[0]:
            try:
                year = int(date_parts[0][0])
            except (TypeError, ValueError):
                continue
            if 1000 <= year <= 9999:
                return str(year)
    return ""


def _authors(record: dict) -> str:
    result = []
    authors = record.get("author", [])
    if not isinstance(authors, list):
        return ""
    for author in authors:
        if not isinstance(author, dict):
            continue
        family = str(author.get("family", "")).strip()
        given = str(author.get("given", "")).strip()
        literal = str(author.get("name", "")).strip()
        if family and given:
            result.append(f"{family}, {given}")
        elif family or literal:
            result.append(family or literal)
    return " and ".join(result)


def _bibtex_type(crossref_type: str) -> str:
    type_map = {
        "journal-article": "article",
        "proceedings-article": "inproceedings",
        "book-chapter": "inbook",
        "report": "techreport",
    }
    return type_map.get(crossref_type, "misc")


def lookup_crossref_doi(value: str, timeout: float = 10.0) -> dict[str, str]:
    """Fetch and normalize public metadata for a DOI registered with Crossref."""
    doi = normalize_doi(value)
    endpoint = f"https://api.crossref.org/works/{quote(doi, safe='')}"
    request = Request(
        endpoint,
        headers={
            "Accept": "application/json",
            "User-Agent": "Papertrail/1.0 (DOI metadata lookup)",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(2_000_001)
    except HTTPError as error:
        if error.code == 404:
            raise ValueError("Crossref has no record for this DOI. Check it or enter the citation details manually.") from error
        raise ValueError(f"Crossref returned HTTP {error.code}. Try again later or enter the details manually.") from error
    except (URLError, TimeoutError, OSError, HTTPException) as error:
        raise ValueError("Could not reach Crossref. Check the connection and try again, or enter the details manually.") from error
    if len(raw) > 2_000_000:
        raise ValueError("Crossref returned an unexpectedly large metadata record.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Crossref returned invalid metadata. Try again later or enter the details manually.") from error
    record = payload.get("message") if isinstance(payload, dict) else None
    if not isinstance(record, dict):
        raise ValueError("Crossref returned no usable metadata for this DOI.")

    metadata = {
        "citation_key": "",
        "entry_type": _bibtex_type(str(record.get("type", ""))),
        "title": _first_text(record.get("title")),
        "authors": _authors(record),
        "year": _publication_year(record),
        "venue": _first_text(record.get("container-title")),
        "doi": str(record.get("DOI", doi)).strip(),
        "url": str(record.get("URL", f"https://doi.org/{doi}")).strip(),
    }
    return validate_reference_metadata(metadata)
