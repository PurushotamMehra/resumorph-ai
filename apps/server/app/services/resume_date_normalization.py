import re

MONTHS = {
    "01": "Jan",
    "02": "Feb",
    "03": "Mar",
    "04": "Apr",
    "05": "May",
    "06": "Jun",
    "07": "Jul",
    "08": "Aug",
    "09": "Sep",
    "10": "Oct",
    "11": "Nov",
    "12": "Dec",
}

MONTH_NAMES = {
    "jan": "Jan",
    "january": "Jan",
    "feb": "Feb",
    "february": "Feb",
    "mar": "Mar",
    "march": "Mar",
    "apr": "Apr",
    "april": "Apr",
    "may": "May",
    "jun": "Jun",
    "june": "Jun",
    "jul": "Jul",
    "july": "Jul",
    "aug": "Aug",
    "august": "Aug",
    "sep": "Sep",
    "sept": "Sep",
    "september": "Sep",
    "oct": "Oct",
    "october": "Oct",
    "nov": "Nov",
    "november": "Nov",
    "dec": "Dec",
    "december": "Dec",
}

MACHINE_DATE_PATTERN = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])\b")


def normalize_resume_date(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = re.sub(r"\s+", " ", value.strip())
    if not stripped:
        return None
    if stripped.casefold() in {"present", "current", "now"}:
        return "Present"
    machine = re.fullmatch(r"(20\d{2})-(0[1-9]|1[0-2])", stripped)
    if machine:
        return f"{MONTHS[machine.group(2)]} {machine.group(1)}"
    readable = re.fullmatch(r"([A-Za-z]{3,9})\.?\s+(20\d{2})", stripped)
    if readable:
        month = MONTH_NAMES.get(readable.group(1).casefold())
        if month:
            return f"{month} {readable.group(2)}"
    return stripped


def normalize_date_range(start: str | None, end: str | None, separator: str) -> str:
    clean_start = normalize_resume_date(start)
    clean_end = normalize_resume_date(end)
    if clean_start and clean_end:
        return f"{clean_start} {separator} {clean_end}"
    return clean_start or clean_end or ""


def normalize_machine_dates_in_text(text: str) -> str:
    return MACHINE_DATE_PATTERN.sub(
        lambda m: f"{MONTHS[m.group(2)]} {m.group(1)}", text
    )


def has_machine_date(text: str) -> bool:
    return bool(MACHINE_DATE_PATTERN.search(text))
