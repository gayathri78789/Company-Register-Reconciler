"""CSV loading, encoding detection, and automatic schema mapping."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .models import ColumnMapping


class InputDataError(ValueError):
    """Raised when an input CSV file is missing, empty, or malformed."""


FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "record_id": (
        "record_id",
        "company_id",
        "entity_id",
        "id",
        "a_id",
        "b_id",
        "reg_id",
        "uid",
        "row_id",
        "key",
    ),
    "name": (
        "company_name",
        "legal_name",
        "entity_name",
        "org_name",
        "organization_name",
        "business_name",
        "registered_name",
        "name",
        "company",
        "title",
    ),
    "alt_name": (
        "alt_name",
        "previous_name",
        "trading_name",
        "dba",
        "alias",
        "other_name",
    ),
    "reg_number": (
        "registration_number",
        "reg_number",
        "reg_no",
        "company_number",
        "crn",
        "ein",
        "tax_id",
        "vat_number",
        "vat",
        "lei",
        "duns",
        "cin",
        "registration_id",
        "company_reg_no",
    ),
    "address": (
        "address",
        "street_address",
        "registered_address",
        "full_address",
        "address_line_1",
        "address1",
        "addr1",
        "addr",
        "street",
        "location",
    ),
    "city": (
        "city",
        "town",
        "locality",
        "municipality",
    ),
    "state": (
        "state",
        "province",
        "region",
        "county",
        "state_province",
    ),
    "postcode": (
        "postcode",
        "postal_code",
        "zip_code",
        "zipcode",
        "zip",
        "pin_code",
    ),
    "country": (
        "country",
        "country_code",
        "jurisdiction",
        "nation",
    ),
    "date": (
        "incorporation_date",
        "inc_date",
        "registration_date",
        "reg_date",
        "founded_date",
        "start_date",
        "created_date",
        "established_date",
        "formation_date",
        "date_of_incorporation",
        "date",
    ),
    "company_type": (
        "company_type",
        "legal_form",
        "entity_type",
        "category",
        "status",
    ),
    "domain": (
        "website",
        "domain",
        "url",
    ),
}


def _canon_header(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def detect_column_mapping(
    headers: list[str],
    overrides: dict[str, str] | None = None,
) -> ColumnMapping:
    """Detect canonical field mappings from CSV column headers."""
    if not headers:
        raise InputDataError("CSV file has no header row.")

    cleaned_headers = [h.strip() for h in headers]
    canon_to_orig: dict[str, str] = {}
    for h in cleaned_headers:
        ch = _canon_header(h)
        if ch and ch not in canon_to_orig:
            canon_to_orig[ch] = h

    resolved: dict[str, str | None] = {k: None for k in FIELD_ALIASES}
    used_cols: set[str] = set()

    if overrides:
        for role, col_name in overrides.items():
            if col_name and col_name in cleaned_headers and role in resolved:
                resolved[role] = col_name
                used_cols.add(col_name)

    # Exact alias pass
    for role, aliases in FIELD_ALIASES.items():
        if resolved[role] is not None:
            continue
        for alias in aliases:
            if alias in canon_to_orig and canon_to_orig[alias] not in used_cols:
                resolved[role] = canon_to_orig[alias]
                used_cols.add(canon_to_orig[alias])
                break

    # Partial substring fallback for record_id and name
    if resolved["record_id"] is None:
        for ch, orig in canon_to_orig.items():
            if orig not in used_cols and (ch.endswith("_id") or ch == "id"):
                resolved["record_id"] = orig
                used_cols.add(orig)
                break

    if resolved["name"] is None:
        for ch, orig in canon_to_orig.items():
            if orig not in used_cols and "name" in ch and "file" not in ch:
                resolved["name"] = orig
                used_cols.add(orig)
                break

    if resolved["record_id"] is None or resolved["name"] is None:
        missing = []
        if resolved["record_id"] is None:
            missing.append("record_id")
        if resolved["name"] is None:
            missing.append("name")
        raise InputDataError(
            f"Could not map required column(s) {missing} from headers {cleaned_headers}."
        )

    return ColumnMapping(**resolved)


def read_register_csv(
    csv_path: str | Path,
    overrides: dict[str, str] | None = None,
) -> tuple[ColumnMapping, list[dict[str, str]]]:
    """Read a company register CSV with encoding fallback and validation."""
    path = Path(csv_path)
    if not path.exists():
        raise InputDataError(f"Input file not found: {path}")
    if not path.is_file():
        raise InputDataError(f"Input path is not a file: {path}")
    if path.stat().st_size == 0:
        raise InputDataError(f"Input file is empty: {path}")

    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as fh:
                sample = fh.read(8192)
                if not sample.strip():
                    raise InputDataError(f"Input file contains no data: {path}")
                fh.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(fh, dialect=dialect)
                if not reader.fieldnames:
                    raise InputDataError(f"Missing CSV header in {path}")
                headers = [h.strip() if h is not None else "" for h in reader.fieldnames]
                mapping = detect_column_mapping(headers, overrides=overrides)
                rows: list[dict[str, str]] = []
                for row_num, raw_row in enumerate(reader, start=2):
                    if None in raw_row and raw_row[None]:
                        # Tolerate trailing unquoted overflow gracefully only if non-critical,
                        # or drop None key cleanly if empty
                        overflow = [x for x in raw_row[None] if x and x.strip()]
                        if overflow:
                            raise InputDataError(
                                f"Malformed CSV row {row_num} in {path}: extra unquoted columns {overflow}"
                            )
                    clean_row = {
                        (k.strip() if k else ""): (v if v is not None else "")
                        for k, v in raw_row.items()
                        if k is not None
                    }
                    if clean_row.get(mapping.record_id, "").strip():
                        rows.append(clean_row)
                if not rows:
                    raise InputDataError(f"No valid records found in {path}")
                return mapping, rows
        except UnicodeDecodeError as exc:
            last_err = exc
            continue

    raise InputDataError(f"Failed to decode CSV file {path}: {last_err}")


def read_and_normalize_csv(
    csv_path: str | Path,
    overrides: dict[str, str] | None = None,
) -> tuple[ColumnMapping, list]:
    """Stream-read a CSV using integer column indices and return normalized records."""
    from .normalizer import normalize_fields

    path = Path(csv_path)
    if not path.exists():
        raise InputDataError(f"Input file not found: {path}")
    if not path.is_file():
        raise InputDataError(f"Input path is not a file: {path}")
    if path.stat().st_size == 0:
        raise InputDataError(f"Input file is empty: {path}")

    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as fh:
                sample = fh.read(8192)
                if not sample.strip():
                    raise InputDataError(f"Input file contains no data: {path}")
                fh.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel
                reader = csv.reader(fh, dialect=dialect)
                try:
                    raw_headers = next(reader)
                except StopIteration:
                    raise InputDataError(f"Missing CSV header in {path}")

                headers = [h.strip() for h in raw_headers]
                mapping = detect_column_mapping(headers, overrides=overrides)
                col_pos = {h: idx for idx, h in enumerate(headers)}
                n_cols = len(headers)

                i_id = col_pos[mapping.record_id]
                i_name = col_pos[mapping.name]
                i_alt = col_pos.get(mapping.alt_name) if mapping.alt_name else None
                i_reg = col_pos.get(mapping.reg_number) if mapping.reg_number else None
                i_addr = col_pos.get(mapping.address) if mapping.address else None
                i_city = col_pos.get(mapping.city) if mapping.city else None
                i_state = col_pos.get(mapping.state) if mapping.state else None
                i_pc = col_pos.get(mapping.postcode) if mapping.postcode else None
                i_country = col_pos.get(mapping.country) if mapping.country else None
                i_date = col_pos.get(mapping.date) if mapping.date else None

                records = []
                rec_idx = 0
                for row_num, row in enumerate(reader, start=2):
                    if not row:
                        continue
                    rlen = len(row)
                    if rlen > n_cols:
                        overflow = [x for x in row[n_cols:] if x and x.strip()]
                        if overflow:
                            raise InputDataError(
                                f"Malformed CSV row {row_num} in {path}: extra unquoted columns {overflow}"
                            )
                    rec_id = row[i_id].strip() if i_id < rlen else ""
                    if not rec_id:
                        continue

                    rec = normalize_fields(
                        idx=rec_idx,
                        record_id=rec_id,
                        raw_name=row[i_name] if i_name < rlen else "",
                        alt_name=row[i_alt] if (i_alt is not None and i_alt < rlen) else "",
                        reg_raw=row[i_reg] if (i_reg is not None and i_reg < rlen) else "",
                        addr_raw=row[i_addr] if (i_addr is not None and i_addr < rlen) else "",
                        city_raw=row[i_city] if (i_city is not None and i_city < rlen) else "",
                        state_raw=row[i_state] if (i_state is not None and i_state < rlen) else "",
                        postcode_raw=row[i_pc] if (i_pc is not None and i_pc < rlen) else "",
                        country_raw=row[i_country] if (i_country is not None and i_country < rlen) else "",
                        date_raw=row[i_date] if (i_date is not None and i_date < rlen) else "",
                    )
                    records.append(rec)
                    rec_idx += 1

                if not records:
                    raise InputDataError(f"No valid records found in {path}")
                return mapping, records
        except UnicodeDecodeError as exc:
            last_err = exc
            continue

    raise InputDataError(f"Failed to decode CSV file {path}: {last_err}")
