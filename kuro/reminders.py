"""Wecker: „Kuro, erinnere mich in 30 Minuten …“.

Das Sprachmodell ruft das Werkzeug ``create_reminder`` auf. Hier wird der
Aufruf geprüft, die Fälligkeit berechnet und der Text für Bestätigung und
Zustellung gebaut. Gespeichert wird im :class:`kuro.memory.MemoryStore`.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from kuro.llm import chat_tool

MAX_PER_USER = 3
MAX_DAYS = 7
MAX_TEXT = 200
#: Wie spät eine Erinnerung zugestellt werden darf, bevor sie als „verspätet“ gilt.
LATE_AFTER_SECONDS = 5 * 60

REMINDER_TOOL = chat_tool(
    "create_reminder",
    "Eine ausdrücklich gewünschte Erinnerung stellen. Kuro schreibt der Person "
    "zur gewünschten Zeit eine private Nachricht (DM).",
    {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "text": {
                "type": "string",
                "minLength": 1,
                "maxLength": MAX_TEXT,
                "description": "Woran erinnert werden soll, kurz, z. B. „Spülmaschine ausräumen“.",
            },
            "minutes_from_now": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_DAYS * 24 * 60,
                "description": "Für relative Angaben wie „in 30 Minuten“ oder „in 2 Stunden“.",
            },
            "at": {
                "type": "string",
                "description": "Für feste Zeitpunkte wie „um 18 Uhr“ oder „morgen früh“: "
                               "Ortszeit im Format JJJJ-MM-TT HH:MM.",
            },
        },
        "required": ["text"],
    },
)


@dataclass
class ReminderRequest:
    """Vom Modell gewünschte Erinnerung, noch nicht gespeichert."""

    text: str
    minutes_from_now: int | None = None
    at: str | None = None


_AT_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")


def parse_request(data: Any) -> ReminderRequest:
    if not isinstance(data, dict):
        raise ValueError("Ungültige Angaben für die Erinnerung.")
    text = re.sub(r"\s+", " ", str(data.get("text") or "")).strip()
    if not text:
        raise ValueError("Woran soll ich dich erinnern?")
    if len(text) > MAX_TEXT:
        raise ValueError(f"Der Text ist zu lang (höchstens {MAX_TEXT} Zeichen).")
    minutes = data.get("minutes_from_now")
    at = data.get("at")
    if minutes in ("", None):
        minutes = None
    if at in ("", None):
        at = None
    if (minutes is None) == (at is None):
        raise ValueError("Ich brauche genau eine Zeitangabe: in wie vielen Minuten oder um wann.")
    if isinstance(minutes, str) and minutes.strip().isdigit():
        minutes = int(minutes.strip())
    if minutes is not None:
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or int(minutes) != minutes:
            raise ValueError("Die Minuten müssen eine ganze Zahl sein.")
        minutes = int(minutes)
    return ReminderRequest(text=text, minutes_from_now=minutes, at=str(at) if at else None)


def resolve_due(request: ReminderRequest, now: datetime) -> datetime:
    """Fälligkeit als zeitzonenbewusster Zeitpunkt in der Zeitzone von ``now``."""
    if request.minutes_from_now is not None:
        due = now + timedelta(minutes=request.minutes_from_now)
    else:
        due = None
        for fmt in _AT_FORMATS:
            try:
                due = datetime.strptime(request.at.strip(), fmt).replace(tzinfo=now.tzinfo)
                break
            except ValueError:
                continue
        if due is None:
            raise ValueError("Die Uhrzeit verstehe ich nicht.")
    if due <= now:
        raise ValueError("Der Zeitpunkt liegt schon in der Vergangenheit.")
    if due - now > timedelta(days=MAX_DAYS):
        raise ValueError(f"So weit kann ich nicht vorausplanen, höchstens {MAX_DAYS} Tage.")
    return due


def format_when(due: datetime, now: datetime) -> str:
    """„in 30 Minuten (um 12:22 Uhr)“, „morgen um 08:00 Uhr“, „am 30.11. um 09:00 Uhr“."""
    clock = f"{due:%H:%M} Uhr"
    minutes = round((due - now).total_seconds() / 60)
    if minutes < 60:
        return f"in {minutes} Minute{'n' if minutes != 1 else ''} (um {clock})"
    days = (due.date() - now.date()).days
    if days == 0:
        return f"heute um {clock}"
    if days == 1:
        return f"morgen um {clock}"
    if days == 2:
        return f"übermorgen um {clock}"
    return f"am {due:%d.%m.} um {clock}"


_CONFIRMATIONS = (
    "*kritzelt es mit der Kralle auf einen Zettel* Notiert, nya~ Ich stupse dich {when} per DM an: „{text}“.",
    "*zieht einen Zettel hinters Ohr* Abgemacht, {when} kriegst du von mir eine DM: „{text}“. Hmpf, auf mich ist Verlass.",
    "*nickt und tippt sich an die Schläfe* Gemerkt! {when_cap} schreib ich dir per DM: „{text}“. Miau.",
)

_DELIVERIES = (
    "{mention} Nya~ Erinnerung! ⏰ **{text}** *stupst dich an* Los, los!",
    "{mention} *zupft dich am Ärmel* Hey du, du wolltest: **{text}** ⏰ Ich hab's nicht vergessen, hmpf.",
    "{mention} Miau! ⏰ Es ist so weit: **{text}** *schaut dich erwartungsvoll an*",
)


def confirmation_text(text: str, when: str) -> str:
    template = random.choice(_CONFIRMATIONS)
    return template.format(text=text, when=when, when_cap=when[:1].upper() + when[1:])


def delivery_text(mention: str, text: str, late_seconds: float = 0) -> str:
    message = random.choice(_DELIVERIES).format(mention=mention, text=text)
    if late_seconds > LATE_AFTER_SECONDS:
        message += "\n-# Etwas verspätet, ich war kurz nicht da. Entschuldige, nya."
    return message


# -- Rückfallebene ohne Werkzeug ----------------------------------------------
#
# Manche Modelle antworten „Erledigt!“, ohne create_reminder aufzurufen. Dann
# erkennt der Bot einfache deutsche Formulierungen selbst.

TRIGGER = re.compile(
    r"\b(?:erinner(?:e|n|st)?|wecke?)\s+(?:mich|uns)\b"
    r"|\b(?:mich|uns)\b[^.!?\n]{0,80}?\b(?:erinner(?:n|e)?|wecken)\b"
    r"|\berinnerung\b[^.!?\n]{0,40}?\b(?:stell|setz|mach|erstell)"
    r"|\b(?:stell|setz|mach|erstell)\w*\b[^.!?\n]{0,40}?\berinnerung\b"
    r"|\b(?:sag|gib)\s+mir\b[^.!?\n]{0,80}?\bbescheid\b"
    r"|\bremind\s+me\b",
    re.IGNORECASE,
)
# Wörter, die nur zur Bitte gehören und nicht zum Inhalt der Erinnerung.
# Grober Vorfilter: Nur wenn die aktuelle Nachricht danach klingt, bekommt das
# Modell das Werkzeug create_reminder überhaupt angeboten. So kann eine alte
# Bitte im Verlauf keine neue Erinnerung auslösen.
INTENT = re.compile(
    r"erinner|\bweck|wecker|bescheid|denk\w*\s+(?:\w+\s+){0,2}dran|\bremind|\btimer\b|\balarm",
    re.IGNORECASE,
)

# Gleicher Text und so nah beieinander gilt als dieselbe Erinnerung.
DUPLICATE_WINDOW_SECONDS = 3 * 3600


def wants_reminder(text: str) -> bool:
    return bool(INTENT.search(text or ""))


def _normalized(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def find_duplicate(pending, text: str, due_at: float):
    """Liefert eine schon offene, gleiche Erinnerung oder None."""
    wanted = _normalized(text)
    for item in pending:
        if _normalized(item["text"]) == wanted and abs(item["due_at"] - due_at) <= DUPLICATE_WINDOW_SECONDS:
            return item
    return None


_REQUEST_WORDS = (
    re.compile(r"\b(?:kannst|könntest|koenntest|würdest|wuerdest|magst)\s+du\b", re.IGNORECASE),
    re.compile(r"\b(?:stell|setz|mach|erstell)\w*\s+(?:mir\s+)?(?:eine\s+|ne\s+)?erinnerung\b", re.IGNORECASE),
    re.compile(r"\b(?:erinner\w*|wecke?n?|bescheid)\b", re.IGNORECASE),
    re.compile(r"\b(?:sag|gib)\s+mir\b", re.IGNORECASE),
    re.compile(r"\b(?:mich|uns)\b", re.IGNORECASE),
)

_NUMBER_WORDS = {
    "ein": 1, "eine": 1, "einer": 1, "einem": 1, "einen": 1, "zwei": 2, "drei": 3, "vier": 4,
    "fünf": 5, "fuenf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9, "zehn": 10,
    "elf": 11, "zwölf": 12, "zwoelf": 12, "fünfzehn": 15, "fuenfzehn": 15, "zwanzig": 20,
    "dreißig": 30, "dreissig": 30, "vierzig": 40, "fünfzig": 50, "fuenfzig": 50,
}
_UNITS = {"min": 1, "minute": 1, "minuten": 1, "std": 60, "stunde": 60, "stunden": 60,
          "tag": 1440, "tage": 1440, "tagen": 1440}

_RELATIVE = re.compile(
    r"\bin\s+(?:(?P<half>einer\s+halben\s+stunde|einer\s+viertelstunde|einer\s+viertel\s+stunde|"
    r"(?:ein|einer)einhalb\s+stunden|anderthalb\s+stunden|einer\s+dreiviertelstunde)"
    r"|(?P<num>\d+(?:[.,]5)?|[a-zäöüß]+)\s+(?P<unit>min(?:uten?)?\.?|std\.?|stunden?|tag(?:e|en)?))\b",
    re.IGNORECASE,
)
_ABSOLUTE = re.compile(
    r"\b(?:(?P<day>heute|morgen|übermorgen|uebermorgen)\s+)?(?:(?:früh|frueh|abend|abends|"
    r"mittag|nachmittag)\s+)?um\s+(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?\s*(?:uhr)?\b",
    re.IGNORECASE,
)
_MORNING = re.compile(r"\b(?P<day>morgen|übermorgen|uebermorgen)\s+(?:früh|frueh)\b", re.IGNORECASE)
_FILLER = re.compile(
    r"^(?:[\s,.:;!?\-–—]|bitte\b|bite\b|mal\b|doch\b|kuro\b|daran\b|dran\b|an\b|dass\b|das\b|zu\b|noch\b)+|"
    r"(?:[\s,.:;!?\-–—]|bitte\b|bite\b|mal\b|daran\b|dran\b|an\b|zu\b)+$",
    re.IGNORECASE,
)

_HALF_MINUTES = {"einer halben stunde": 30, "einer viertelstunde": 15, "einer viertel stunde": 15,
                 "einer dreiviertelstunde": 45}


def _number(word: str) -> float | None:
    word = word.lower().replace(",", ".")
    try:
        return float(word)
    except ValueError:
        return _NUMBER_WORDS.get(word)


def parse_natural(text: str, now: datetime) -> ReminderRequest | None:
    """Erkennt „erinnere mich in 30 Minuten an X“ ohne Sprachmodell. Sonst ``None``."""
    if not text or not TRIGGER.search(text):
        return None
    rest = text
    for pattern in _REQUEST_WORDS:
        rest = pattern.sub(" ", rest, count=1)
    minutes = None
    at = None
    match = _RELATIVE.search(rest)
    if match:
        if match.group("half"):
            phrase = re.sub(r"\s+", " ", match.group("half").lower())
            minutes = _HALF_MINUTES.get(phrase, 90)
        else:
            number = _number(match.group("num"))
            unit = _UNITS.get(match.group("unit").lower().rstrip("."))
            if number is None or unit is None:
                return None
            minutes = int(round(number * unit))
    else:
        match = _ABSOLUTE.search(rest)
        if match:
            hour, minute = int(match.group("h")), int(match.group("m") or 0)
            if hour > 23 or minute > 59:
                return None
            due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            day = (match.group("day") or "").lower()
            if day == "morgen":
                due += timedelta(days=1)
            elif day in ("übermorgen", "uebermorgen"):
                due += timedelta(days=2)
            elif due <= now:
                due += timedelta(days=1)
            at = f"{due:%Y-%m-%d %H:%M}"
        else:
            match = _MORNING.search(rest)
            if not match:
                return None
            days = 1 if match.group("day").lower() == "morgen" else 2
            at = f"{(now + timedelta(days=days)):%Y-%m-%d} 08:00"
    content = (rest[:match.start()] + " " + rest[match.end():]).strip()
    content = re.sub(r"<@!?\d+>|@kuro\b", " ", content, flags=re.IGNORECASE)
    content = re.sub(r"\s+", " ", content).strip()
    for _ in range(3):
        content = _FILLER.sub("", content).strip()
    if not content:
        return None
    if len(content) > MAX_TEXT:
        content = content[: MAX_TEXT - 1].rstrip() + "…"
    return ReminderRequest(text=content, minutes_from_now=minutes, at=at)
