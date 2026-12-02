from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from decimal import Decimal

_TOKEN_RE = re.compile(r"\w+|\s+|[^\w\s]+")

_NONZERO_DIGITS: dict[str, int] = {
    "satu": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
    "enam": 6,
    "tujuh": 7,
    "delapan": 8,
    "sembilan": 9,
}

_DIGITS: dict[str, int] = {"nol": 0, **_NONZERO_DIGITS}

_UNITS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("mili", "liter"), "ml"),
    (("mililiter",), "ml"),
    (("ml",), "ml"),
    (("kilogram",), "kg"),
    (("kg",), "kg"),
    (("sentimeter",), "cm"),
    (("centimeter",), "cm"),
    (("cm",), "cm"),
    (("gram",), "gr"),
    (("gr",), "gr"),
    (("liter",), "L"),
)

_BEFORE_COUNTER_WORDS: frozenset[str] = frozenset(
    {
        "pcs",
        "pis",
        "pack",
        "pak",
        "box",
        "cup",
        "botol",
        "gulung",
        "porsi",
        "lembar",
        "buah",
        "jam",
        "hari",
        "bulan",
        "tahun",
        "beli",
        "gratis",
    }
)
_AFTER_COUNTER_WORDS: frozenset[str] = frozenset(
    {"jam", "beli", "gratis", "tanggal", "nomor", "no", "minimal", "maksimal", "isi"}
)

_ACRONYMS: dict[str, str] = {
    "cod": "COD",
    "wa": "WA",
    "po": "PO",
    "dp": "DP",
    "vip": "VIP",
}

_NONWORD_PHRASE_CORRECTIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("tuh", "juribu"), "tujuh ribu"),
    (("tuh", "ciribu"), "tujuh ribu"),
    (("di", "cuba"), "dicoba"),
    (("kudang", "garam"), "gudang garam"),
)

_NONWORD_WORD_CORRECTIONS: dict[str, str] = {
    "pendera": "bendera",
    "puku": "buku",
    "punggos": "bungkus",
    "punggus": "bungkus",
    "bungus": "bungkus",
    "kudang": "gudang",
    "kudanggaran": "gudang garam",
    "dicuba": "dicoba",
    "nampelas": "enam belas",
}

_NONWORD_LOOKUP: dict[str, str] = {
    **{" ".join(phrase): repl for phrase, repl in _NONWORD_PHRASE_CORRECTIONS},
    **_NONWORD_WORD_CORRECTIONS,
}

_NONWORD_RE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        [
            *[r"[ \t]+".join(re.escape(part) for part in phrase) for phrase, _ in _NONWORD_PHRASE_CORRECTIONS],
            *[re.escape(word) for word in _NONWORD_WORD_CORRECTIONS],
        ]
    )
    + r")(?!\w)",
    re.IGNORECASE,
)


def _preserve_case(src: str, replacement: str) -> str:
    if src == src.upper() and src != src.lower():
        return replacement.upper()
    src_words = src.split()
    rep_words = replacement.split()
    if len(src_words) == len(rep_words):
        return " ".join(
            (rw[0].upper() + rw[1:]) if sw[0].isupper() else rw
            for sw, rw in zip(src_words, rep_words)
        )
    if src[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _correct_nonwords(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        key = " ".join(raw.lower().split())
        return _preserve_case(raw, _NONWORD_LOOKUP[key])

    return _NONWORD_RE.sub(_replace, text)


@dataclass(frozen=True)
class _ParsedNumber:
    value: Decimal
    frac_digits: str | None
    end_idx: int


def _is_ascii_digits(word: str) -> bool:
    return word.isascii() and word.isdigit()


def _parse_sub_thousand(words: list[str], idx: int) -> tuple[int, int] | None:
    if idx >= len(words):
        return None
    if _is_ascii_digits(words[idx]):
        return int(words[idx]), idx + 1
    if words[idx] == "nol":
        return 0, idx + 1

    total = 0
    pos = idx

    if words[pos] == "seratus":
        total += 100
        pos += 1
    elif words[pos] in _NONZERO_DIGITS and pos + 1 < len(words) and words[pos + 1] == "ratus":
        total += _NONZERO_DIGITS[words[pos]] * 100
        pos += 2

    if pos < len(words):
        cur = words[pos]
        if cur == "sepuluh":
            total += 10
            pos += 1
        elif cur == "sebelas":
            total += 11
            pos += 1
        elif cur in _NONZERO_DIGITS:
            digit = _NONZERO_DIGITS[cur]
            if pos + 1 < len(words) and words[pos + 1] == "belas":
                total += 10 + digit
                pos += 2
            elif pos + 1 < len(words) and words[pos + 1] == "puluh":
                total += digit * 10
                pos += 2
                if (
                    pos < len(words)
                    and words[pos] in _NONZERO_DIGITS
                    and (pos + 1 >= len(words) or words[pos + 1] not in ("belas", "puluh", "ratus"))
                ):
                    total += _NONZERO_DIGITS[words[pos]]
                    pos += 1
            else:
                total += digit
                pos += 1

    if pos == idx:
        return None
    return total, pos


def _parse_fractional(words: list[str], idx: int) -> tuple[str, int] | None:
    if idx >= len(words):
        return None

    pos = idx
    parts: list[str] = []
    while pos < len(words) and words[pos] == "nol":
        parts.append("0")
        pos += 1

    if pos < len(words):
        cur = words[pos]
        nxt = words[pos + 1] if pos + 1 < len(words) else ""
        if _is_ascii_digits(cur):
            parts.append(cur)
            pos += 1
        elif cur in ("sepuluh", "sebelas", "seratus") or nxt in ("belas", "puluh", "ratus"):
            sub = _parse_sub_thousand(words, pos)
            if sub is not None:
                parts.append(str(sub[0]))
                pos = sub[1]
        else:
            while pos < len(words) and words[pos] in _DIGITS:
                parts.append(str(_DIGITS[words[pos]]))
                pos += 1

    if not parts:
        return None
    return "".join(parts), pos


def _parse_scaled_group(words: list[str], idx: int, scale_word: str) -> tuple[Decimal, bool, int] | None:
    sub = _parse_sub_thousand(words, idx)
    if sub is None:
        return None
    int_val, pos = sub
    if pos < len(words) and words[pos] == "koma":
        frac = _parse_fractional(words, pos + 1)
        if frac is not None and frac[1] < len(words) and words[frac[1]] == scale_word:
            return Decimal(f"{int_val}.{frac[0]}"), True, frac[1] + 1
    if int_val > 0 and pos < len(words) and words[pos] == scale_word:
        return Decimal(int_val), False, pos + 1
    return None


def _parse_number(words: list[str], idx: int) -> _ParsedNumber | None:
    total = Decimal(0)
    pos = idx
    matched = False

    if pos < len(words) and words[pos] == "sejuta":
        total += Decimal(1_000_000)
        pos += 1
        matched = True
    else:
        scaled = _parse_scaled_group(words, pos, "juta")
        if scaled is not None:
            val, is_decimal, pos = scaled
            total += val * Decimal(1_000_000)
            if is_decimal:
                return _ParsedNumber(value=total, frac_digits=None, end_idx=pos)
            matched = True

    if pos < len(words) and words[pos] == "seribu":
        total += Decimal(1_000)
        pos += 1
        matched = True
    else:
        scaled = _parse_scaled_group(words, pos, "ribu")
        if scaled is not None:
            val, is_decimal, end_pos = scaled
            if not (is_decimal and matched):
                total += val * Decimal(1_000)
                pos = end_pos
                if is_decimal:
                    return _ParsedNumber(value=total, frac_digits=None, end_idx=pos)
                matched = True

    sub = _parse_sub_thousand(words, pos)
    if sub is not None and not (matched and (sub[0] == 0 or sub[0] >= 1000)):
        total += Decimal(sub[0])
        pos = sub[1]
        matched = True

    if not matched:
        return None

    if pos < len(words) and words[pos] == "koma":
        frac = _parse_fractional(words, pos + 1)
        if frac is not None:
            frac_digits, frac_end = frac
            return _ParsedNumber(
                value=Decimal(f"{int(total)}.{frac_digits}"),
                frac_digits=frac_digits,
                end_idx=frac_end,
            )

    return _ParsedNumber(value=total, frac_digits=None, end_idx=pos)


def _format_number(num: _ParsedNumber) -> str:
    if num.frac_digits is not None:
        return f"{int(num.value)},{num.frac_digits}"
    if num.value == num.value.to_integral_value():
        return str(int(num.value))
    return format(num.value.normalize(), "f").replace(".", ",")


def _format_rupiah(num: _ParsedNumber) -> str:
    if num.frac_digits is not None:
        grouped = f"{int(num.value):,}".replace(",", ".")
        return f"Rp {grouped},{num.frac_digits}"
    if num.value == num.value.to_integral_value():
        grouped = f"{int(num.value):,}".replace(",", ".")
        return f"Rp {grouped}"
    int_part, frac_part = format(num.value.normalize(), "f").split(".")
    grouped = f"{int(int_part):,}".replace(",", ".")
    return f"Rp {grouped},{frac_part}"


def _match_unit(words: list[str], idx: int) -> tuple[str, int] | None:
    for unit_words, suffix in _UNITS:
        end = idx + len(unit_words)
        if end <= len(words) and tuple(words[idx:end]) == unit_words:
            return suffix, end
    return None


def _is_horizontal_space(token: str) -> bool:
    return bool(token) and token.isspace() and "\n" not in token and "\r" not in token


def _parse_spoken_digits_before_persen(words: list[str], idx: int) -> tuple[int, int] | None:
    pos = idx
    digits: list[str] = []
    while pos < len(words) and words[pos] in _DIGITS:
        digits.append(str(_DIGITS[words[pos]]))
        pos += 1
    if 2 <= len(digits) <= 3 and pos < len(words) and words[pos] == "persen":
        return int("".join(digits)), pos + 1
    return None


def _normalize_word_run(tokens: list[str], word_indices: list[int]) -> list[str]:
    words = [tokens[i].lower() for i in word_indices]
    out: list[str] = []
    w = 0
    n = len(words)
    prev_unconverted_digit = False

    while w < n:
        parsed = _parse_number(words, w)
        if parsed is not None:
            end_w = parsed.end_idx
            next_word = words[end_w] if end_w < n else ""
            prev_word = words[w - 1] if w > 0 else ""

            if next_word == "rupiah":
                out.append(_format_rupiah(parsed))
                w = end_w + 1
                prev_unconverted_digit = False
                if w < n:
                    out.append(tokens[word_indices[w - 1] + 1])
                continue

            if next_word == "persen":
                out.append(f"{_format_number(parsed)}%")
                w = end_w + 1
                prev_unconverted_digit = False
                if w < n:
                    out.append(tokens[word_indices[w - 1] + 1])
                continue

            if not prev_unconverted_digit:
                spoken_persen = _parse_spoken_digits_before_persen(words, w)
                if spoken_persen is not None:
                    val, next_w = spoken_persen
                    out.append(f"{val}%")
                    w = next_w
                    prev_unconverted_digit = False
                    if w < n:
                        out.append(tokens[word_indices[w - 1] + 1])
                    continue

            unit_match = _match_unit(words, end_w)
            if unit_match is not None:
                suffix, unit_end = unit_match
                out.append(f"{_format_number(parsed)}{suffix}")
                w = unit_end
                prev_unconverted_digit = False
                if w < n:
                    out.append(tokens[word_indices[w - 1] + 1])
                continue

            is_standalone_ascii_digits = end_w == w + 1 and _is_ascii_digits(words[w])
            if not is_standalone_ascii_digits and (
                next_word in _BEFORE_COUNTER_WORDS or prev_word in _AFTER_COUNTER_WORDS
            ):
                out.append(_format_number(parsed))
                w = end_w
                prev_unconverted_digit = False
                if w < n:
                    out.append(tokens[word_indices[w - 1] + 1])
                continue

        raw_word = tokens[word_indices[w]]
        out.append(_ACRONYMS.get(words[w], raw_word))
        prev_unconverted_digit = words[w] in _DIGITS
        w += 1
        if w < n:
            out.append(tokens[word_indices[w - 1] + 1])

    return out


def normalize_id_itn(text: str) -> str:
    if not text:
        return text

    text = _correct_nonwords(text)
    tokens = _TOKEN_RE.findall(text)
    result: list[str] = []
    i = 0
    total_tokens = len(tokens)

    while i < total_tokens:
        if tokens[i].isalnum():
            word_indices = [i]
            j = i
            while j + 2 < total_tokens and _is_horizontal_space(tokens[j + 1]) and tokens[j + 2].isalnum():
                j += 2
                word_indices.append(j)
            result.extend(_normalize_word_run(tokens, word_indices))
            i = j + 1
        else:
            result.append(tokens[i])
            i += 1

    return "".join(result)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    text = " ".join(args) if args else sys.stdin.read()
    sys.stdout.write(normalize_id_itn(text))
    if args:
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
