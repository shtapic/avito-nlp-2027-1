"""Find possible prices without changing the spelling of the source text."""

from dataclasses import dataclass, replace
import math
import re


THOUSANDS = r"тысяч[а-яё]*|тысч?|тыщ[а-яё]*|тисяч[а-яё]*|тысич|тычис|тыч|тис|тым|тсч|тыр|тч|ты|косар[а-яё]*|кос[а-яё]*|штук[а-яё]*|[кk]|т"
MILLIONS = r"мил[л]?и?он[а-яё]*|мильон[а-яё]*|мил|миль|млн|мл|лямон[а-яё]*|лям[а-яё]*|лимон[а-яё]*|мульт[а-яё]*|м|л|[кk]{2}"
CURRENCY = r"₽|\$|€|рубл[а-яё]*|руб|ру|рр?|рэ|рт|лу[рp]|доллар[а-яё]*|дирхам[а-яё]*|usd|eur"
THOUSAND_RUBLES = r"т\.?\s*(?:₽|рубл[а-яё]*|руб|р)"
SPACE = r"[ \t\u00a0\u202f\u001d]"
NUMBER = rf"\d+(?:{SPACE}+\d{{3}}(?!\d))*(?:[.,:]\d+)*"
NUMBER_RE = re.compile(rf"(?<!\d){NUMBER}")
UNIT_RE = re.compile(
    rf"(?P<gap>{SPACE}*)(?P<unit>{THOUSAND_RUBLES}|{MILLIONS}|{THOUSANDS}|{CURRENCY})(?=$|[^\w]|\d)",
    re.I,
)
CURRENCY_RE = re.compile(rf"(?:{CURRENCY})\Z", re.I)
MILLION_RE = re.compile(rf"(?:{MILLIONS})\Z", re.I)
THOUSAND_RE = re.compile(rf"(?:{THOUSAND_RUBLES}|{THOUSANDS})\Z", re.I)
TAIL_RE = re.compile(
    rf"(?:{SPACE}*(?:/|\+)\s*(?:мес(?:яц)?|час|сутки|м[²2]|кв|ку|счетчики|счётчики|коммуналка|ндс|кг)\b"
    rf"|{SPACE}+(?:в\s+месяц|за\s+(?:месяц|квадрат|час)|нал(?:ичными)?|ндс)\b|@)",
    re.I,
)
RANGE_RE = re.compile(rf"(?P<left>{NUMBER})(?P<link>\s*[-–—]\s*|\s+(?:до|или)\s+)(?P<right>{NUMBER})")
CASUAL_DIGITS_RE = re.compile(rf"(?<!\d)(?P<first>\d{{1,3}}){SPACE}+(?:ооо|ooo)\b", re.I)
GROUPED_RE = re.compile(rf"(?<=\d){SPACE}+(?=\d)")


WORD_VALUES = {
    "ноль": 0, "один": 1, "одно": 1, "одна": 1, "одну": 1, "одного": 1,
    "единичку": 1, "два": 2, "две": 2, "двух": 2, "пару": 2, "пара": 2,
    "три": 3, "трех": 3, "трём": 3, "четыре": 4, "четырех": 4, "пять": 5,
    "пяти": 5, "пятерку": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10,
    "десяти": 10, "десятку": 10, "десятка": 10, "одиннадцать": 11,
    "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "пятнадцати": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "двадцати": 20, "тридцать": 30,
    "тридцати": 30, "сорок": 40, "сорока": 40, "пятьдесят": 50, "пятьсят": 50,
    "пятидесяти": 50, "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90, "сто": 100, "ста": 100, "двести": 200, "двухсот": 200,
    "триста": 300, "трехсот": 300, "четыреста": 400, "четырехсот": 400,
    "пятьсот": 500, "пятисот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900, "полтора": 1.5, "полторы": 1.5,
    "полутора": 1.5, "полтинник": 50, "полтос": 50, "сотня": 100, "сотню": 100,
    "сотка": 100, "сотку": 100, "двестиписят": 250, "полмиллиона": 500000,
}
WORD_TOKEN_RE = re.compile(r"[а-яё]+", re.I)
WORD_SCALES_RE = re.compile(r"тыс[а-яё]*|тыщ[а-яё]*|мил[а-яё]*|млн|лям[а-яё]*|лимон[а-яё]*|косар[а-яё]*|сотен|сотни", re.I)


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int
    value: float
    scale: int = 1
    currency: bool = False
    shape: str = "number"


def numeric_value(text):
    compact = re.sub(r"[\s\x1d]", "", text)
    pieces = re.split(r"[.,:]", compact)
    if len(pieces) == 1 or all(len(piece) == 3 for piece in pieces[1:]):
        result = float("".join(pieces))
    else:
        result = float(pieces[0] + "." + "".join(pieces[1:]))
    return min(result, 1e14) if math.isfinite(result) else 1e14


def unit_multiplier(unit):
    unit = unit.casefold().rstrip(".")
    if MILLION_RE.fullmatch(unit):
        return 1_000_000
    if THOUSAND_RE.fullmatch(unit):
        return 1_000
    if unit in {"сотен", "сотни"}:
        return 100
    return 1


def refinish(text, span):
    tail = TAIL_RE.match(text, span.end)
    if tail:
        yield replace(span, end=tail.end())
    if span.end < len(text) and text[span.end] in ".\x1d\n" and (span.currency or span.scale > 1):
        yield replace(span, end=span.end + 1)


def with_units(text, span):
    yield span
    yield from refinish(text, span)
    match = UNIT_RE.match(text, span.end)
    if not match:
        return
    unit = match.group("unit")
    multiplier = unit_multiplier(unit)
    aliased = unit.casefold() in {"т", "р"} and match.end() + 1 < len(text)
    if aliased and text[match.end()] == "." and text[match.end() + 1].isalpha():
        multiplier = unit_multiplier(unit)
    marked = replace(
        span, end=match.end(), value=span.value * multiplier,
        scale=multiplier, currency=multiplier == 1 or bool(re.search(r"[₽р]", unit, re.I)),
    )
    yield marked
    yield from refinish(text, marked)
    end = marked.end + (marked.end < len(text) and text[marked.end] == ".")
    if multiplier > 1:
        currency = UNIT_RE.match(text, end)
        if currency and CURRENCY_RE.fullmatch(currency.group("unit")):
            combined = replace(marked, end=currency.end(), currency=True)
            yield combined
            yield from refinish(text, combined)
        next_amount = re.match(rf"{SPACE}*{NUMBER}", text[end:])
        if next_amount:
            following = next_amount.group().strip()
            amount = numeric_value(following)
            if amount < multiplier:
                if multiplier == 1_000_000 and 10 <= amount < 1000 and len(following) <= 3:
                    amount *= 1_000
                composite = replace(marked, end=end + next_amount.end(), value=marked.value + amount)
                yield composite
                remainder_unit = UNIT_RE.match(text, composite.end)
                if remainder_unit:
                    yield replace(composite, end=remainder_unit.end())


def number_spans(text):
    for match in NUMBER_RE.finditer(text):
        raw = match.group()
        base = Span(match.start(), match.end(), numeric_value(raw))
        yield from with_units(text, base)
        if GROUPED_RE.search(raw):
            parts = list(re.finditer(r"\d+(?:[.,:]\d+)*", raw))
            for part in (parts[0], parts[-1]):
                yield from with_units(text, Span(base.start + part.start(), base.start + part.end(), numeric_value(part.group())))
        if base.start and text[base.start - 1] in "₽$€":
            yield replace(base, start=base.start - 1, currency=True)
        extension = re.match(r"-(?:к[ауи]|ю)(?=$|\W)", text[base.end:], re.I)
        if extension:
            yield replace(base, end=base.end + extension.end(), scale=1_000, value=base.value * 1_000)
    for match in RANGE_RE.finditer(text):
        right_start, right_end = match.span("right")
        for right in with_units(text, Span(right_start, right_end, numeric_value(match.group("right")))):
            yield replace(right, shape="range_right")
            yield replace(right, start=match.start(), shape="range_whole")
    for match in CASUAL_DIGITS_RE.finditer(text):
        yield from with_units(text, Span(match.start(), match.end(), float(match.group("first")) * 1_000))


def amount_token(token):
    folded = token.casefold().replace("ё", "е")
    if folded in WORD_VALUES:
        return WORD_VALUES[folded], 1
    if WORD_SCALES_RE.fullmatch(folded):
        scale = unit_multiplier(folded)
        if scale > 1:
            return 0, scale
    return None


def word_spans(text):
    tokens = list(WORD_TOKEN_RE.finditer(text))
    values = [amount_token(token.group()) for token in tokens]
    for index, word in enumerate(tokens):
        if values[index] is None:
            continue
        running_total = 0
        unscaled = 0
        max_scale = 1
        for end in range(index, min(index + 6, len(tokens))):
            if values[end] is None or (end > index and not text[tokens[end - 1].end():tokens[end].start()].isspace()):
                break
            value, scale = values[end]
            if scale > 1:
                running_total += (unscaled or 1) * scale
                max_scale = max(max_scale, scale)
                unscaled = 0
            else:
                unscaled += value
            trailing_value = unscaled * 1000 if max_scale == 1_000_000 and 10 <= unscaled < 1000 else unscaled
            span = Span(word.start(), tokens[end].end(), running_total + trailing_value, max_scale, shape="word")
            yield span
            for extended in with_units(text, span):
                if extended.end != span.end and extended.value < 1e14:
                    yield replace(extended, scale=max(span.scale, extended.scale))
            if scale > 1:
                mixed = re.match(rf"(?:{SPACE}+(?:за{SPACE}+)?)?{NUMBER}", text[span.end:])
                if mixed:
                    tail = re.search(NUMBER, mixed.group())
                    tail_value = numeric_value(tail.group())
                    if scale == 1_000_000 and 10 <= tail_value < 1000:
                        tail_value *= 1_000
                    mixed_value = tail_value * scale if span.value == scale and scale == 1_000 else span.value + tail_value
                    yield replace(span, end=span.end + mixed.end(), value=mixed_value)


def candidates(text):
    """Return unique character spans for the message in source order."""
    by_offset = {}
    for span in (*number_spans(text), *word_spans(text)):
        key = span.start, span.end
        current = by_offset.get(key)
        if current is None or span.shape == "range_right":
            by_offset[key] = span
    return sorted(by_offset.values(), key=lambda span: (span.start, span.end))
