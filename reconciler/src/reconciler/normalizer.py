"""Text, company name, address, date, and identifier normalization utilities."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from .models import ColumnMapping, NormalizedRecord

MISSING_MARKERS = frozenset({
    "",
    "na",
    "n/a",
    "n.a.",
    "null",
    "none",
    "nan",
    "nil",
    "-",
    "--",
    "---",
    "unknown",
    "unk",
    "unspecified",
    "not available",
    "tbd",
    "?",
})

# Multi-word legal suffixes (checked longest-first at tail of normalized name)
MULTI_LEGAL_SUFFIXES: tuple[tuple[str, ...], ...] = (
    ("public", "limited", "company"),
    ("limited", "liability", "company"),
    ("limited", "liability", "partnership"),
    ("sp", "z", "o", "o"),
    ("sdn", "bhd"),
    ("pty", "ltd"),
    ("pvt", "ltd"),
    ("co", "ltd"),
    ("company", "limited"),
    ("co", "inc"),
    ("private", "limited"),
    ("limited", "partnership"),
    ("s", "a", "r", "l"),
    ("s", "r", "l"),
    ("s", "p", "a"),
    ("s", "a"),
    ("l", "l", "c"),
    ("l", "l", "p"),
    ("l", "p"),
)

SINGLE_LEGAL_SUFFIXES = frozenset({
    "ltd",
    "limited",
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "llc",
    "llp",
    "lp",
    "pllc",
    "plc",
    "gmbh",
    "ag",
    "kg",
    "ohg",
    "sarl",
    "sas",
    "sa",
    "bv",
    "nv",
    "pty",
    "pvt",
    "ab",
    "oy",
    "oyj",
    "as",
    "asa",
    "aps",
    "srl",
    "spa",
    "lda",
    "kk",
    "co",
    "company",
    "pc",
    "pa",
    "bhd",
    "se",
    "kft",
    "zrt",
    "doo",
    "ooo",
    "jsc",
    "pjsc",
})

LEGAL_FORM_CANON = {
    "limited": "ltd",
    "ltd": "ltd",
    "co ltd": "ltd",
    "company limited": "ltd",
    "pty ltd": "pty_ltd",
    "pvt ltd": "pvt_ltd",
    "private limited": "pvt_ltd",
    "incorporated": "inc",
    "inc": "inc",
    "co inc": "inc",
    "corporation": "corp",
    "corp": "corp",
    "limited liability company": "llc",
    "l l c": "llc",
    "llc": "llc",
    "limited liability partnership": "llp",
    "l l p": "llp",
    "llp": "llp",
    "limited partnership": "lp",
    "l p": "lp",
    "lp": "lp",
    "public limited company": "plc",
    "plc": "plc",
    "company": "co",
    "co": "co",
    "s a": "sa",
    "sa": "sa",
    "s a r l": "sarl",
    "sarl": "sarl",
    "s r l": "srl",
    "srl": "srl",
    "s p a": "spa",
    "spa": "spa",
}

NAME_ABBREV_MAP: dict[str, str] = {
    "intl": "international",
    "int": "international",
    "natl": "national",
    "nat": "national",
    "fed": "federal",
    "tech": "technology",
    "techs": "technologies",
    "sys": "systems",
    "syst": "systems",
    "svc": "service",
    "svcs": "services",
    "serv": "services",
    "mfg": "manufacturing",
    "mfr": "manufacturing",
    "assoc": "associates",
    "assn": "association",
    "mgmt": "management",
    "mgt": "management",
    "ent": "enterprises",
    "ents": "enterprises",
    "grp": "group",
    "hldg": "holding",
    "hldgs": "holdings",
    "ind": "industries",
    "inds": "industries",
    "comm": "communications",
    "comms": "communications",
    "soln": "solution",
    "solns": "solutions",
    "dev": "development",
    "med": "medical",
    "fin": "financial",
    "ins": "insurance",
    "prop": "properties",
    "props": "properties",
    "dist": "distribution",
    "trans": "transport",
    "elec": "electric",
    "eng": "engineering",
    "engr": "engineering",
    "mktg": "marketing",
    "dept": "department",
    "bros": "brothers",
    "chem": "chemical",
    "pharm": "pharmaceuticals",
    "biotech": "biotechnology",
    "aero": "aerospace",
    "auto": "automotive",
    "constr": "construction",
    "consult": "consulting",
    "log": "logistics",
    "univ": "university",
    "inst": "institute",
    "hosp": "hospital",
    "telecomm": "telecommunications",
    "telecom": "telecommunications",
    "equip": "equipment",
    "prod": "products",
    "prods": "products",
    "inv": "investments",
    "invs": "investments",
    "cap": "capital",
    "ptr": "partners",
    "ptrs": "partners",
    "res": "resources",
    "env": "environmental",
    "agri": "agricultural",
    "gen": "general",
    "amer": "american",
    "eur": "european",
    "ctr": "center",
    "cntr": "center",
    "st": "saint",
    "mt": "mount",
    "ft": "fort",
}

NAME_STOPWORDS = frozenset({"the", "of", "for", "and", "in", "at", "by", "on", "to", "a", "an"})

DIRECTIONAL_MODIFIERS = frozenset({
    "north", "south", "east", "west",
    "northern", "southern", "eastern", "western",
    "northeast", "northwest", "southeast", "southwest",
    "central", "upper", "lower",
})

ORDINAL_NUMERIC_MODIFIERS = frozenset({
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
    "i", "ii", "iii", "iv", "v", "vi",
    "first", "second", "third", "fourth", "fifth",
    "one", "two", "three", "four", "five",
    "alpha", "beta", "gamma", "delta",
})

REGION_MODIFIERS = frozenset({
    "uk", "us", "usa", "eu", "europe", "asia", "apac", "emea", "latam",
    "americas", "america", "canada", "india", "australia", "germany",
    "france", "china", "japan", "singapore", "ireland", "brazil", "mexico",
})

SOFT_ENTITY_MODIFIERS = frozenset({
    "holdings", "holding", "ventures", "capital", "partners", "labs",
    "retail", "wholesale", "financial", "properties", "logistics",
    "healthcare", "energy", "digital", "media", "consulting",
    "manufacturing", "distribution", "investments", "technologies",
})

ALL_MODIFIERS = (
    DIRECTIONAL_MODIFIERS
    | ORDINAL_NUMERIC_MODIFIERS
    | REGION_MODIFIERS
    | SOFT_ENTITY_MODIFIERS
)

ADDRESS_ABBREV_MAP: dict[str, str] = {
    "st": "street",
    "str": "street",
    "ave": "avenue",
    "av": "avenue",
    "rd": "road",
    "blvd": "boulevard",
    "dr": "drive",
    "ln": "lane",
    "ct": "court",
    "pl": "place",
    "sq": "square",
    "pkwy": "parkway",
    "hwy": "highway",
    "ter": "terrace",
    "terr": "terrace",
    "cir": "circle",
    "trl": "trail",
    "way": "way",
    "ste": "suite",
    "apt": "apartment",
    "fl": "floor",
    "flr": "floor",
    "bldg": "building",
    "rm": "room",
    "dept": "department",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
    "ne": "northeast",
    "nw": "northwest",
    "se": "southeast",
    "sw": "southwest",
    "mt": "mount",
    "ft": "fort",
}

COUNTRY_ALIASES: dict[str, str] = {
    "us": "usa",
    "u s": "usa",
    "u s a": "usa",
    "united states": "usa",
    "united states of america": "usa",
    "usa": "usa",
    "uk": "uk",
    "u k": "uk",
    "gb": "uk",
    "gbr": "uk",
    "great britain": "uk",
    "united kingdom": "uk",
    "england": "uk",
    "scotland": "uk",
    "wales": "uk",
    "ca": "canada",
    "can": "canada",
    "canada": "canada",
    "de": "germany",
    "deu": "germany",
    "deutschland": "germany",
    "germany": "germany",
    "fr": "france",
    "fra": "france",
    "france": "france",
    "in": "india",
    "ind": "india",
    "india": "india",
    "au": "australia",
    "aus": "australia",
    "australia": "australia",
    "sg": "singapore",
    "sgp": "singapore",
    "singapore": "singapore",
    "nl": "netherlands",
    "nld": "netherlands",
    "netherlands": "netherlands",
    "ch": "switzerland",
    "che": "switzerland",
    "switzerland": "switzerland",
    "ie": "ireland",
    "irl": "ireland",
    "ireland": "ireland",
}

STATE_ALIASES: dict[str, str] = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar",
    "california": "ca", "colorado": "co", "connecticut": "ct", "delaware": "de",
    "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms",
    "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut",
    "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
}

_DOT_ACRONYM_RE = re.compile(r"\b(?:[a-zA-Z]\.){2,}[a-zA-Z]?\.?")
_POSSESSIVE_RE = re.compile(r"['’]s\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PO_BOX_RE = re.compile(r"\bp\.?\s*o\.?\s*box\b")
_STREET_NUM_RE = re.compile(r"\b(\d{1,6}[a-z]?)\b")
_UK_POSTCODE_RE = re.compile(r"\b([a-z]{1,2}\d[a-z\d]?\s*\d[a-z]{2})\b")
_US_ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")

_MONTH_ABBR = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DMY_MON_RE = re.compile(r"^(\d{1,2})[\s-]+([a-z]{3,9})[\s,-]+(\d{2,4})$", re.IGNORECASE)
_MON_DY_RE = re.compile(r"^([a-z]{3,9})[\s.]+(\d{1,2})(?:st|nd|rd|th)?[\s,]+(\d{2,4})$", re.IGNORECASE)

_DATE_TEXT_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%Y%m%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%d-%B-%Y",
    "%d %B %Y",
    "%b %d %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%B %d, %Y",
    "%d-%b-%y",
    "%d %b %y",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
)

_NUMERIC_SLASH_RE = re.compile(r"^(\d{1,4})[/.-](\d{1,2})[/.-](\d{1,4})$")


def clean_raw_value(value: str | None) -> str:
    """Return stripped text or empty string if value represents missing data."""
    if value is None:
        return ""
    stripped = value.strip()
    if stripped.lower() in MISSING_MARKERS:
        return ""
    return stripped


def ascii_fold(text: str) -> str:
    """Fold Unicode accents/diacritics and normalize punctuation into ASCII lowercase."""
    if not text:
        return ""
    if text.isascii():
        return text.lower()
    normalized = unicodedata.normalize("NFKD", text)
    ascii_chars = [ch for ch in normalized if unicodedata.category(ch) != "Mn"]
    return "".join(ascii_chars).lower()


def compute_trigrams(text: str) -> frozenset[str]:
    """Return padded character 3-grams for fast string similarity filtering."""
    if not text:
        return frozenset()
    padded = f"  {text} "
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def normalize_company_name(raw_name: str) -> tuple[str, str, str, tuple[str, ...], str, frozenset[str]]:
    """
    Normalize a company name into core name, full normalized name, legal form,
    canonical tokens, acronym, and distinguishing modifiers.
    """
    cleaned = clean_raw_value(raw_name)
    if not cleaned:
        return "", "", "", (), "", frozenset()

    text = ascii_fold(cleaned)
    if "&" in text:
        text = text.replace("&", " and ")
    if "+" in text:
        text = text.replace("+", " and ")
    if "." in text:
        text = _DOT_ACRONYM_RE.sub(lambda m: m.group(0).replace(".", ""), text)
    if "'" in text or "’" in text:
        text = _POSSESSIVE_RE.sub("s", text)
        text = text.replace("'", "").replace("’", "")
    text = _NON_ALNUM_RE.sub(" ", text).strip()

    if not text:
        return "", "", "", (), "", frozenset()

    raw_tokens = text.split()

    # Strip leading "the"
    if len(raw_tokens) > 1 and raw_tokens[0] == "the":
        raw_tokens = raw_tokens[1:]

    # Extract trailing legal entity form (may repeat e.g. "Co., Ltd.")
    extracted_legal: list[str] = []
    work_tokens = list(raw_tokens)
    changed = True
    while changed and len(work_tokens) > 1:
        changed = False
        for pattern in MULTI_LEGAL_SUFFIXES:
            plen = len(pattern)
            if len(work_tokens) > plen and tuple(work_tokens[-plen:]) == pattern:
                extracted_legal.append(" ".join(pattern))
                work_tokens = work_tokens[:-plen]
                changed = True
                break
        if not changed and len(work_tokens) > 1 and work_tokens[-1] in SINGLE_LEGAL_SUFFIXES:
            extracted_legal.append(work_tokens.pop())
            changed = True

    legal_form = ""
    if extracted_legal:
        first_legal = extracted_legal[0]
        legal_form = LEGAL_FORM_CANON.get(first_legal, first_legal.replace(" ", "_"))

    # Expand business abbreviations (keep trailing "st" cautious only if preceded by word)
    expanded_tokens: list[str] = []
    for idx, tok in enumerate(work_tokens):
        if tok == "st" and idx == len(work_tokens) - 1:
            expanded = "saint"
        else:
            expanded = NAME_ABBREV_MAP.get(tok, tok)
        expanded_tokens.append(expanded)

    # Guard against empty core name if every token was a legal suffix
    if not expanded_tokens:
        expanded_tokens = [NAME_ABBREV_MAP.get(t, t) for t in raw_tokens]

    full_expanded = [NAME_ABBREV_MAP.get(t, t) for t in raw_tokens]
    full_name_norm = " ".join(full_expanded)

    # Remove connective stopwords from core token sequence if multiple tokens remain
    core_tokens = [t for t in expanded_tokens if t not in NAME_STOPWORDS]
    if not core_tokens:
        core_tokens = list(expanded_tokens)

    # Merge single-letter consecutive tokens e.g. "i b m" -> "ibm",
    # and collapse common hyphenated/split tech compounds (e.g. "bio tech" -> "biotechnology")
    merged_tokens: list[str] = []
    buf: list[str] = []
    for tok in core_tokens:
        if len(tok) == 1 and tok.isalpha():
            buf.append(tok)
        else:
            if len(buf) >= 2:
                merged_tokens.append("".join(buf))
            elif buf:
                merged_tokens.extend(buf)
            buf = []
            merged_tokens.append(tok)
    if len(buf) >= 2:
        merged_tokens.append("".join(buf))
    elif buf:
        merged_tokens.extend(buf)

    compound_pairs = {
        ("bio", "technology"): "biotechnology",
        ("fin", "technology"): "fintech",
        ("med", "technology"): "medtech",
        ("info", "technology"): "infotech",
        ("e", "commerce"): "ecommerce",
    }
    collapsed_tokens: list[str] = []
    i = 0
    n_toks = len(merged_tokens)
    while i < n_toks:
        if i + 1 < n_toks and (merged_tokens[i], merged_tokens[i + 1]) in compound_pairs:
            collapsed_tokens.append(compound_pairs[(merged_tokens[i], merged_tokens[i + 1])])
            i += 2
        else:
            collapsed_tokens.append(merged_tokens[i])
            i += 1
    merged_tokens = collapsed_tokens

    core_name = " ".join(merged_tokens)
    acronym = "".join(t[0] for t in merged_tokens if t) if len(merged_tokens) >= 2 else ""
    modifiers = frozenset(t for t in merged_tokens if t in ALL_MODIFIERS)

    return core_name, full_name_norm, legal_form, tuple(merged_tokens), acronym, modifiers


def normalize_reg_number(raw_reg: str) -> tuple[str, str]:
    """Normalize a registration/tax identifier."""
    cleaned = clean_raw_value(raw_reg)
    if not cleaned:
        return "", ""
    alnum = re.sub(r"[^A-Za-z0-9]+", "", ascii_fold(cleaned)).upper()
    if not alnum:
        return "", ""
    stripped = alnum.lstrip("0") or alnum
    return alnum, stripped


def normalize_postcode(raw_postcode: str) -> tuple[str, str]:
    """Normalize postal/ZIP code and extract coarse prefix."""
    cleaned = clean_raw_value(raw_postcode)
    if not cleaned:
        return "", ""
    norm = re.sub(r"[^a-z0-9]+", "", ascii_fold(cleaned))
    if not norm:
        return "", ""
    if norm.isdigit() and len(norm) >= 5:
        return norm, norm[:5]
    if len(norm) >= 5:
        return norm, norm[:-3]
    return norm, norm


def normalize_country(raw_country: str) -> str:
    """Normalize country name or ISO code."""
    cleaned = clean_raw_value(raw_country)
    if not cleaned:
        return ""
    norm = _MULTI_SPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", ascii_fold(cleaned))).strip()
    return COUNTRY_ALIASES.get(norm, norm)


def normalize_state(raw_state: str) -> str:
    """Normalize state/province name or code."""
    cleaned = clean_raw_value(raw_state)
    if not cleaned:
        return ""
    norm = _MULTI_SPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", ascii_fold(cleaned))).strip()
    return STATE_ALIASES.get(norm, norm)


def normalize_address(
    raw_address: str,
    raw_city: str = "",
    raw_state: str = "",
    raw_postcode: str = "",
    raw_country: str = "",
) -> tuple[str, frozenset[str], str, str, str, str, str, str]:
    """Normalize address fields and extract street number, postcode, city, state, country."""
    addr_clean = clean_raw_value(raw_address)
    city_clean = clean_raw_value(raw_city)
    state_norm = normalize_state(raw_state)
    pc_norm, pc_prefix = normalize_postcode(raw_postcode)
    country_norm = normalize_country(raw_country)

    city_norm = _MULTI_SPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", ascii_fold(city_clean))).strip()

    if not addr_clean and not city_norm and not state_norm and not pc_norm and not country_norm:
        return "", frozenset(), "", "", "", city_norm, state_norm, country_norm

    addr_text = ascii_fold(addr_clean)
    if "box" in addr_text:
        addr_text = _PO_BOX_RE.sub("pobox", addr_text)
    addr_text = _NON_ALNUM_RE.sub(" ", addr_text).strip()

    # Extract postcode from inline address if separate postcode column is absent
    if not pc_norm and addr_text:
        uk_match = _UK_POSTCODE_RE.search(addr_text)
        if uk_match:
            pc_norm, pc_prefix = normalize_postcode(uk_match.group(1))
        else:
            us_match = _US_ZIP_RE.search(addr_text)
            if us_match:
                pc_norm, pc_prefix = normalize_postcode(us_match.group(1))

    tokens = [ADDRESS_ABBREV_MAP.get(tok, tok) for tok in addr_text.split()]

    street_num = ""
    for tok in tokens:
        if tok == pc_norm or tok == pc_prefix:
            continue
        if _STREET_NUM_RE.fullmatch(tok):
            street_num = tok
            break

    combined_parts = list(tokens)
    if city_norm:
        combined_parts.extend(city_norm.split())
    if state_norm:
        combined_parts.append(state_norm)
    if pc_prefix:
        combined_parts.append(pc_prefix)
    elif pc_norm:
        combined_parts.append(pc_norm)

    addr_tokens = frozenset(t for t in combined_parts if t and t != country_norm)
    addr_norm = " ".join(tokens)

    return addr_norm, addr_tokens, street_num, pc_norm, pc_prefix, city_norm, state_norm, country_norm


def parse_date_flexible(raw_date: str) -> tuple[tuple[int, int, int] | None, tuple[int, int, int] | None, int | None]:
    """
    Parse dates in diverse formats (ISO, US, UK, text months, timestamps).
    Returns (primary_ymd, alternate_ambiguous_ymd, year).
    """
    cleaned = clean_raw_value(raw_date)
    if not cleaned:
        return None, None, None

    # Trim ISO time/timezone suffix if present
    candidate = cleaned.strip()
    if len(candidate) > 10 and ("T" in candidate or " " in candidate):
        date_head = re.split(r"[T ]", candidate, maxsplit=1)[0]
        if re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", date_head):
            candidate = date_head

    # Numeric delimited formats handled explicitly to detect DD/MM vs MM/DD ambiguity
    m = _NUMERIC_SLASH_RE.fullmatch(candidate)
    if m:
        p1, p2, p3 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if len(m.group(1)) == 4 and 1800 <= p1 <= 2100:
            # YYYY-MM-DD (or YYYY-DD-MM if p2 > 12)
            if 1 <= p2 <= 12 and 1 <= p3 <= 31:
                return (p1, p2, p3), None, p1
            if 1 <= p3 <= 12 and 1 <= p2 <= 31:
                return (p1, p3, p2), None, p1
        elif len(m.group(3)) in (2, 4):
            year = p3 if len(m.group(3)) == 4 else (2000 + p3 if p3 <= 30 else 1900 + p3)
            if 1800 <= year <= 2100:
                if p1 > 12 and 1 <= p2 <= 12 and 1 <= p1 <= 31:
                    return (year, p2, p1), None, year
                if p2 > 12 and 1 <= p1 <= 12 and 1 <= p2 <= 31:
                    return (year, p1, p2), None, year
                if 1 <= p1 <= 12 and 1 <= p2 <= 12:
                    primary = (year, p1, p2)
                    alt = (year, p2, p1) if p1 != p2 else None
                    return primary, alt, year

    # Fast named-month regex paths before general strptime loop
    m_dmy = _DMY_MON_RE.fullmatch(candidate)
    if m_dmy:
        day_s, mon_s, yr_s = m_dmy.groups()
        mon = _MONTH_ABBR.get(mon_s.lower())
        if mon:
            day = int(day_s)
            yr = int(yr_s)
            if len(yr_s) == 2:
                yr = 2000 + yr if yr <= 30 else 1900 + yr
            if 1800 <= yr <= 2100 and 1 <= day <= 31:
                return (yr, mon, day), None, yr

    m_mdy = _MON_DY_RE.fullmatch(candidate)
    if m_mdy:
        mon_s, day_s, yr_s = m_mdy.groups()
        mon = _MONTH_ABBR.get(mon_s.lower())
        if mon:
            day = int(day_s)
            yr = int(yr_s)
            if len(yr_s) == 2:
                yr = 2000 + yr if yr <= 30 else 1900 + yr
            if 1800 <= yr <= 2100 and 1 <= day <= 31:
                return (yr, mon, day), None, yr

    # Named-month and standard formats fallback
    cleaned_no_ordinal = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", candidate, flags=re.IGNORECASE)
    for fmt in _DATE_TEXT_FORMATS:
        try:
            dt = datetime.strptime(cleaned_no_ordinal, fmt)
            if 1800 <= dt.year <= 2100:
                return (dt.year, dt.month, dt.day), None, dt.year
        except ValueError:
            continue

    # Fallback: extract isolated 4-digit year
    ym = re.search(r"\b(1[89]\d{2}|20\d{2})\b", cleaned)
    if ym:
        year = int(ym.group(1))
        return None, None, year

    return None, None, None


def normalize_fields(
    idx: int,
    record_id: str,
    raw_name: str,
    alt_name: str = "",
    reg_raw: str = "",
    addr_raw: str = "",
    city_raw: str = "",
    state_raw: str = "",
    postcode_raw: str = "",
    country_raw: str = "",
    date_raw: str = "",
) -> NormalizedRecord:
    """Normalize extracted field strings into a compact NormalizedRecord."""
    if not clean_raw_value(raw_name) and alt_name:
        raw_name = alt_name

    core_name, full_name_norm, legal_form, tokens, acronym, modifiers = normalize_company_name(raw_name)
    sorted_core_name = " ".join(sorted(tokens)) if tokens else core_name
    trigrams = compute_trigrams(core_name)

    reg_number, reg_stripped = normalize_reg_number(reg_raw)
    (
        address_norm,
        addr_tokens,
        street_num,
        postcode,
        postcode_prefix,
        city,
        state,
        country,
    ) = normalize_address(addr_raw, city_raw, state_raw, postcode_raw, country_raw)

    date_ymd, date_alt_ymd, year = parse_date_flexible(date_raw)

    return NormalizedRecord(
        idx=idx,
        record_id=record_id,
        raw_name=raw_name.strip(),
        core_name=core_name,
        sorted_core_name=sorted_core_name,
        full_name_norm=full_name_norm,
        legal_form=legal_form,
        acronym=acronym,
        tokens=tokens,
        token_set=frozenset(tokens),
        token_idf_sum=0.0,
        trigrams=trigrams,
        modifiers=modifiers,
        reg_number=reg_number,
        reg_number_stripped=reg_stripped,
        address_norm=address_norm,
        addr_tokens=addr_tokens,
        street_num=street_num,
        postcode=postcode,
        postcode_prefix=postcode_prefix,
        city=city,
        state=state,
        country=country,
        date_ymd=date_ymd,
        date_alt_ymd=date_alt_ymd,
        year=year,
    )


def normalize_row(idx: int, row: dict[str, str], mapping: ColumnMapping) -> NormalizedRecord:
    """Normalize a raw CSV row dictionary into a compact NormalizedRecord."""
    return normalize_fields(
        idx=idx,
        record_id=(row.get(mapping.record_id) or "").strip(),
        raw_name=row.get(mapping.name) or "",
        alt_name=(row.get(mapping.alt_name, "") if mapping.alt_name else ""),
        reg_raw=(row.get(mapping.reg_number, "") if mapping.reg_number else ""),
        addr_raw=(row.get(mapping.address, "") if mapping.address else ""),
        city_raw=(row.get(mapping.city, "") if mapping.city else ""),
        state_raw=(row.get(mapping.state, "") if mapping.state else ""),
        postcode_raw=(row.get(mapping.postcode, "") if mapping.postcode else ""),
        country_raw=(row.get(mapping.country, "") if mapping.country else ""),
        date_raw=(row.get(mapping.date, "") if mapping.date else ""),
    )
