"""Maintenance short-text normalisation.

Work orders and fault reports are written by technicians in a hurry:
"pmp p-102 trppd hi vib, chkd brg temp 85c, repl seal". Off-the-shelf
retrievers fail on this text because almost none of the tokens match the
vocabulary of a manual. Expanding abbreviations before indexing is usually
worth more than upgrading the embedding model, which is exactly the
ablation the paper reports.

Extend ABBREVIATIONS as you read your corpus. Keep it a plain dict so the
change is one line and the ablation stays interpretable.
"""

from __future__ import annotations

import re

ABBREVIATIONS: dict[str, str] = {
    "pmp": "pump",
    "mtr": "motor",
    "brg": "bearing",
    "vib": "vibration",
    "tmp": "temperature",
    "temp": "temperature",
    "press": "pressure",
    "psi": "pounds per square inch",
    "trppd": "tripped",
    "trp": "trip",
    "chkd": "checked",
    "chk": "check",
    "repl": "replaced",
    "rpl": "replaced",
    "insp": "inspected",
    "lkg": "leaking",
    "lk": "leak",
    "hi": "high",
    "lo": "low",
    "alm": "alarm",
    "flt": "fault",
    "brkr": "breaker",
    "xfmr": "transformer",
    "swgr": "switchgear",
    "vlv": "valve",
    "gskt": "gasket",
    "sol": "solenoid",
    "cb": "circuit breaker",
    "oc": "overcurrent",
    "pm": "preventive maintenance",
    "cm": "corrective maintenance",
    "wo": "work order",
    "sop": "standard operating procedure",
    "oem": "original equipment manufacturer",
    "rtu": "remote terminal unit",
    "vfd": "variable frequency drive",
    "hv": "high voltage",
    "lv": "low voltage",
}

# Asset tags such as P-102, TX-3B, CB-11A. Masked so the retriever matches on
# the described symptom rather than memorising one specific tag.
ASSET_TAG = re.compile(r"\b([A-Z]{1,3})-?(\d{1,4})([A-Z]?)\b")

# 85c, 85 degc, 3.5mm/s, 400kv, 12 bar
UNIT = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*"
    r"(deg\s?c|degc|c|f|mm/s|mm|kv|v|kw|kva|a|bar|psi|rpm|hz|nm)\b",
    re.IGNORECASE,
)

UNIT_NAMES = {
    "c": "degrees celsius",
    "degc": "degrees celsius",
    "deg c": "degrees celsius",
    "f": "degrees fahrenheit",
    "mm/s": "millimetres per second",
    "mm": "millimetres",
    "kv": "kilovolts",
    "v": "volts",
    "kw": "kilowatts",
    "kva": "kilovolt amperes",
    "a": "amperes",
    "bar": "bar",
    "psi": "pounds per square inch",
    "rpm": "revolutions per minute",
    "hz": "hertz",
    "nm": "newton metres",
}


def expand_abbreviations(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        expansion = ABBREVIATIONS.get(token.lower())
        return expansion if expansion else token

    return re.sub(r"\b[a-zA-Z]{1,6}\b", replace, text)


def normalise_units(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        value, unit = match.group(1), match.group(2).lower().replace("deg ", "deg")
        return f"{value} {UNIT_NAMES.get(unit, unit)}"

    return UNIT.sub(replace, text)


def mask_asset_tags(text: str, keep_class: bool = True) -> str:
    """Replace P-102 with '<ASSET:P>' (or '<ASSET>' if keep_class is False)."""

    def replace(match: re.Match[str]) -> str:
        return f"<ASSET:{match.group(1)}>" if keep_class else "<ASSET>"

    return ASSET_TAG.sub(replace, text)


def normalise(text: str, mask_tags: bool = True) -> str:
    """Full normalisation pipeline applied before indexing and before query encoding."""
    out = text.strip()
    out = normalise_units(out)
    if mask_tags:
        out = mask_asset_tags(out)
    out = expand_abbreviations(out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


if __name__ == "__main__":  # quick manual check: python -m src.normalise
    sample = "pmp P-102 trppd hi vib 8.2mm/s, chkd brg temp 85c, repl seal per SOP"
    print("raw:       ", sample)
    print("normalised:", normalise(sample))
