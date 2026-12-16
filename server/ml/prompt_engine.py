import os
import re
from dataclasses import dataclass, field
from enum import Enum


class Intent(str, Enum):
    TRIM = "trim"
    REMOVE = "remove"
    PAINT = "paint"
    SEPARATE = "separate"
    CONVERT = "convert"
    ISOLATE = "isolate"
    FADE = "fade"
    NORMALIZE = "normalize"
    GAIN = "gain"
    REMOVE_SILENCE = "remove_silence"
    REMOVE_FILLERS = "remove_fillers"
    MOOD = "mood"
    SPEED = "speed"
    REVERB = "reverb"
    ADD_INSTRUMENT = "add_instrument"
    COMBINE = "combine"
    BOOST = "boost"
    MIX = "mix"
    ENHANCE_VOCALS = "enhance_vocals"
    STYLE = "style"
    MIX_STEM = "mix_stem"
    POLISH = "polish"
    REVERSE = "reverse"
    REPEAT = "repeat"
    TRANSPOSE = "transpose"
    CLASSIFY = "classify"
    SPLIT_SPEAKERS = "split_speakers"
    KEEP_SPEAKER = "keep_speaker"
    REMOVE_SPEAKER = "remove_speaker"
    CHAPTERS = "chapters"
    UNKNOWN = "unknown"


# Canonical instrument catalog shown in the Guide / Mix Lab.
# key -> (display name, family, one-line how-it-sounds)
INSTRUMENT_CATALOG: dict[str, tuple[str, str, str]] = {
    "vocals": ("Vocals", "voice", "Lead vocal / speech presence"),
    "drums": ("Drums", "rhythm", "Kick + snare + hats, beat-synced"),
    "bass": ("Bass guitar", "bass", "Plucky electric bass line in key"),
    "808": ("808 bass", "bass", "Deep sliding sub for trap / hip-hop"),
    "guitar": ("Guitar", "strings", "Strummed triad in key, 8th-note groove"),
    "piano": ("Piano", "keys", "Warm keys triad with bar pulse"),
    "keys": ("Keys / Organ", "keys", "Warm organ-style pad with pulse"),
    "organ": ("Organ", "keys", "Sustained organ chords"),
    "strings": ("Strings", "orchestral", "Sustained section, slow bowed swell"),
    "violin": ("Violin", "orchestral", "Legato lead line with vibrato"),
    "cello": ("Cello", "orchestral", "Low legato counter-line"),
    "brass": ("Brass section", "orchestral", "Stabby section hits on beats"),
    "trumpet": ("Trumpet", "orchestral", "Bright lead stabs"),
    "sax": ("Saxophone", "orchestral", "Breathy lead with vibrato"),
    "flute": ("Flute", "orchestral", "Airy lead line, soft attack"),
    "harp": ("Harp", "orchestral", "Glissando arpeggios"),
    "marimba": ("Marimba", "percussion", "Sunny mallet plucks, offbeat"),
    "choir": ("Choir pad", "voice", "Soft vocal-style pad"),
    "synth": ("Warm synth", "synth", "Pad + gentle arp"),
    "supersaw": ("Supersaw lead", "synth", "Stacked-saw festival lead"),
    "square_lead": ("Square lead", "synth", "Chiptune / synthwave square lead"),
    "pluck": ("Pluck", "synth", "Short tropical-style pluck"),
    "pad": ("Pad", "synth", "Slow-attack warm pad"),
    "arp": ("Arp", "synth", "16th-note arpeggiator in key"),
    "acid": ("Acid bass", "synth", "Resonant squelchy 303-style bassline"),
    "reese": ("Reese bass", "synth", "Detuned DnB / dubstep reese"),
    "tropical": ("Tropical synth", "edm", "Marimba-like sunny pluck"),
    "future": ("Future bass", "edm", "Supersaw chords with sidechain pump"),
    "dubstep": ("Dubstep wobble", "edm", "LFO wobble bass, half-time"),
    "edm": ("Big-room EDM", "edm", "Festival stab on every beat + sub pulse"),
    "house": ("House", "edm", "Four-on-the-floor + offbeat hats"),
    "deep_house": ("Deep house", "edm", "Warm Rhodes-ish chords, low-slung groove"),
    "techno": ("Techno", "edm", "Driving 4/4 + rolling sub + dark stab"),
    "trance": ("Trance", "edm", "Uplifting gated supersaw + rolling bass"),
    "trap": ("Trap", "edm", "Half-time 808 + fast hats + dark bell"),
    "dnb": ("Drum & bass", "edm", "Fast breakbeat + reese sub"),
    "hardstyle": ("Hardstyle", "edm", "Punchy distorted kick + screech lead"),
    "phonk": ("Phonk", "edm", "Cowbell lead + Memphis 808 + hats"),
    "synthwave": ("Synthwave", "edm", "Retro square/saw pad + gated drums"),
    "garage": ("UK garage", "edm", "Shuffled 2-step drums + warpy sub"),
    "amapiano": ("Amapiano", "edm", "Shaker groove + log-drum bassline"),
    "afro_house": ("Afro house", "edm", "Syncopated percussion + deep groove"),
    "jungle": ("Jungle", "edm", "Chopped Amen break + heavy sub"),
    "grime": ("Grime", "edm", "Half-time eski beat + deep sub"),
    "lofi_keys": ("Lo-fi keys", "edm", "Dusty Rhodes + soft half-time drums"),
    "other": ("FX / Pad", "fx", "Generic texture layer"),
}

# Synth oscillator / timbre waves users can name ("add a supersaw", "square wave bass").
WAVE_KEYWORDS: dict[str, list[str]] = {
    "supersaw": ["supersaw", "super saw", "stacked saw", "festival lead"],
    "saw": ["saw wave", "sawtooth", "saw bass", "saw lead"],
    "square": ["square wave", "square lead", "square bass", "chiptune"],
    "triangle": ["triangle wave", "triangle lead", "triangle bass"],
    "sine": ["sine wave", "sine lead", "sine bass", "sub sine"],
    "fm": ["fm synth", "fm bass", "fm lead", "fm electric piano", "dx7"],
    "wavetable": ["wavetable", "morphing synth", "serum"],
    "acid": ["acid", "303", "tb-303", "squelch"],
    "reese": ["reese", "reese bass", "detuned bass"],
    "hoover": ["hoover", "hoover lead", "dominator"],
    "pluck": ["pluck", "plucked synth", "pluck bass"],
    "808": ["808", "eight-oh-eight", "sub bass", "sub-bass", "slide bass"],
    "pad": ["pad", "atmosphere pad", "ambient pad"],
    "arp": ["arp", "arpeggio", "arpeggiator", "sequenced synth"],
}

# Demucs 4-stem names — the mixer works on these; everything else folds into "other".
MIX_STEMS = ("vocals", "drums", "bass", "other")


@dataclass
class PromptPlan:
    intent: Intent
    params: dict = field(default_factory=dict)
    raw_prompt: str = ""


def parse_timestamp(text: str) -> float | None:
    match = re.match(r"(\d+):(\d{2})(?:\.(\d+))?", text)
    if match:
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        ms = int(match.group(3) or "0")
        return minutes * 60 + seconds + ms / 10 ** len(match.group(3) or "0")
    match = re.match(r"(\d+(?:\.\d+)?)s?", text)
    if match:
        return float(match.group(1))
    return None


def extract_time_range(prompt: str) -> tuple[float | None, float | None]:
    patterns = [
        r"from\s+(\d+:\d{2}(?:\.\d+)?)\s+to\s+(\d+:\d{2}(?:\.\d+)?)",
        r"between\s+(\d+:\d{2}(?:\.\d+)?)\s+and\s+(\d+:\d{2}(?:\.\d+)?)",
        r"(\d+:\d{2}(?:\.\d+)?)\s*[-–]\s*(\d+:\d{2}(?:\.\d+)?)",
        r"from\s+(\d+:\d{2}(?:\.\d+)?)",
        r"at\s+(\d+:\d{2}(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            groups = match.groups()
            start = parse_timestamp(groups[0])
            end = parse_timestamp(groups[1]) if len(groups) > 1 and groups[1] else None
            return start, end
    return None, None


_INSTRUMENT_KEYWORDS = {
    "vocals": ["vocal", "voice", "singer", "singing", "speech", "acapella", "choir lead"],
    "drums": ["drum", "kick", "snare", "hi-hat", "hihat", "cymbal", "percussion", "breakbeat", "break beat"],
    "bass": ["bass guitar", "bassline", "bass line", "electric bass", "bass"],
    "808": ["808", "eight-oh-eight", "sub bass", "sub-bass", "slide bass", "trap bass"],
    "guitar": ["guitar", "acoustic guitar", "electric guitar", "strum", "ukulele", "banjo"],
    "piano": ["piano", "rhodes", "electric piano", "grand piano"],
    "keys": ["keys", "keyboard"],
    "organ": ["organ", "hammond", "church organ"],
    "strings": ["strings", "orchestra", "string section"],
    "violin": ["violin", "fiddle", "viola"],
    "cello": ["cello"],
    "brass": ["brass", "brass section", "horns", "horn section"],
    "trumpet": ["trumpet"],
    "sax": ["sax", "saxophone"],
    "flute": ["flute", "piccolo"],
    "harp": ["harp", "glissando"],
    "marimba": ["marimba", "mallet", "kalimba", "xylophone"],
    "choir": ["choir", "choir pad", "vocal pad", "ahh pad", "ooh pad"],
    "synth": ["synth", "synthesizer", "synth lead", "synthwave lead"],
    "supersaw": ["supersaw", "super saw", "stacked saw", "festival lead"],
    "square_lead": ["square lead", "square wave", "chiptune", "8-bit", "8bit"],
    "pluck": ["pluck", "plucked synth", "pluck synth", "pluck bass", "tropical pluck"],
    "pad": ["pad", "atmosphere pad", "ambient pad", "warm pad", "synth pad"],
    "arp": ["arp", "arpeggio", "arpeggiator", "sequenced synth"],
    "acid": ["acid", "303", "tb-303", "squelch", "acid bass"],
    "reese": ["reese", "reese bass", "detuned bass"],
    "tropical": ["tropical synth", "tropical edm synth", "marimba synth", "tropical"],
    "future": ["future synth", "futuristic synth", "future bass synth", "futuristic edm synth", "futuristic", "future bass"],
    "dubstep": ["dubstep", "wobble", "wobble bass", "dubstep bass", "riddim", "brostep"],
    "edm": ["edm synth", "edm lead", "big room", "bigroom", "festival lead", "edm stab", "edm"],
    "house": ["house synth", "house bass", "house drums", "house music", "house", "tech house", "french house"],
    "deep_house": ["deep house"],
    "techno": ["techno", "peak-time techno", "melodic techno", "rolling techno"],
    "trance": ["trance", "uplifting trance", "psytrance", "psy-trance"],
    "trap": ["trap synth", "trap drums", "trap hats", "trap edm", "hybrid trap", "trap"],
    "dnb": ["drum and bass", "drum & bass", "dnb", "liquid dnb"],
    "hardstyle": ["hardstyle", "hard style", "rawstyle"],
    "phonk": ["phonk", "drift phonk", "house phonk", "cowbell"],
    "synthwave": ["synthwave", "retrowave", "outrun", "synth-wave", "retro synth"],
    "garage": ["uk garage", "garage", "2-step", "2step", "two-step", "two step", "speed garage", "garage drums", "garage beat"],
    "amapiano": ["amapiano", "amapiano", "log drum", "logdrum", "amapiano beat"],
    "afro_house": ["afro house", "afrohouse", "afro-house", "afro house beat"],
    "jungle": ["jungle", "jungle drums", "amen break"],
    "grime": ["grime", "grime beat", "eskibeat", "eski beat", "eski"],
    "lofi_keys": ["lofi", "lo-fi", "chillhop", "lofi keys", "dusty keys"],
    "other": ["fx", "effects", "riser", "downlifter", "impact", "sfx"],
}


_QUALIFIED_KINDS = (
    "tropical", "future", "dubstep", "edm", "deep_house", "afro_house", "house", "techno",
    "trance", "trap", "dnb", "hardstyle", "phonk", "synthwave",
    "garage", "amapiano", "jungle", "grime",
    "808", "acid", "reese", "choir",
    "supersaw", "square_lead", "pluck", "pad", "arp",
)


def extract_wave(prompt: str) -> str | None:
    """Named oscillator/timbre wave, e.g. 'supersaw', 'square', 'acid', '808'."""
    lower = normalize_prompt(prompt)
    for wave, kws in WAVE_KEYWORDS.items():
        for kw in kws:
            if kw in lower:
                return wave
    return None


_GROOVE_KINDS = {"tropical", "future", "dubstep", "edm", "house", "deep_house",
                 "techno", "trance", "trap", "dnb", "hardstyle", "phonk", "synthwave",
                 "garage", "amapiano", "afro_house", "jungle", "grime"}


def extract_instrument(prompt: str) -> str | None:
    lower = normalize_prompt(prompt)
    # "base guitar" = user's spelling of bass; word-boundary so "based" is safe
    if re.search(r"\bbase\b", lower):
        return "bass"
    # "techno drums" / "hardstyle kick" = drums played with that groove, not a synth kit
    # (word boundaries so "what" doesn't match "hat")
    if re.search(r"\b(drum|drums|kick|snare|hat|hats|hihat|hi-hat|cymbal|percussion|rim|rimshot|clap|ride|crash|shaker)\b", lower):
        others = [s for s in extract_instruments(prompt) if s not in _GROOVE_KINDS and s != "drums"]
        if not others:
            return "drums"
    # qualified synth/EDM kinds first — "tropical synth" is tropical, not generic synth
    for stem in _QUALIFIED_KINDS:
        for kw in _INSTRUMENT_KEYWORDS.get(stem, []):
            if kw in lower:
                return stem
    if "tropical" in lower:
        return "tropical"
    if "futuristic" in lower or "future bass" in lower or "future synth" in lower:
        return "future"
    if "dubstep" in lower or "wobble" in lower or "riddim" in lower:
        return "dubstep"
    if re.search(r"\bedm\b", lower) or "big room" in lower or "bigroom" in lower:
        # "edm drums" alone still means drums, but bare "add edm" means the edm kit
        if "drum" not in lower or "synth" in lower:
            return "edm"
    for stem, keywords in _INSTRUMENT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return stem
    return None


def extract_instruments(prompt: str) -> list[str]:
    """All instruments mentioned, in canonical order, de-duplicated."""
    lower = normalize_prompt(prompt)
    found: list[str] = []
    if re.search(r"\bbase\b", lower):
        found.append("bass")
    # compound names are one instrument — don't double-count their parts
    guitar_scan = re.sub(r"\b(?:bass|base) guitar\b", " ", lower)
    other_scan = re.sub(r"\bsynth pad\b", "synth", lower)
    # "reese bass" / "acid bassline" / "808" are synth subs, not bass guitar
    bass_scan = re.sub(
        r"\b(?:reese|acid|fm|trap|sub|slide|pluck|saw|square|808|synth)\s*bass(?:line| line)?", " ", lower
    )
    # "synthwave" / "house" kits contain "synth" as a substring — not a warm synth
    synth_scan = re.sub(
        r"\b(?:tropical|future|futuristic|dubstep|edm|big(?:-| )?room|house|techno|trance|trap|dnb|jungle|hardstyle|phonk|synthwave|retrowave|outrun|garage|amapiano|afro(?:-| )?house|grime)\b", " ", lower
    )
    # "amapiano" contains the substring "piano" — not an acoustic piano
    piano_scan = re.sub(r"amapiano", " ", lower)
    for stem, keywords in _INSTRUMENT_KEYWORDS.items():
        if stem in found:
            continue
        if stem == "guitar":
            scan = guitar_scan
        elif stem == "other":
            scan = other_scan
        elif stem == "bass":
            scan = bass_scan
        elif stem == "synth":
            scan = synth_scan
        elif stem == "piano":
            scan = piano_scan
        else:
            scan = lower
        for kw in keywords:
            if kw in scan:
                found.append(stem)
                break
    # "choir pad" is one instrument (choir); "tropical pluck" is tropical;
    # "synth pad" is one warm pad, not synth + pad;
    # "synthwave pad" is the retro kit (its layer already is pad + arp)
    if "choir" in found and "pad" in found and "choir pad" in lower:
        found.remove("pad")
    if "tropical" in found and "pluck" in found and "tropical pluck" in lower:
        found.remove("pluck")
    if "synth" in found and "pad" in found and "synth pad" in lower:
        found.remove("synth")
    if "synthwave" in found and "pad" in found and "synthwave pad" in lower:
        found.remove("pad")
    # "tropical synth" is one instrument (tropical), not tropical+synth
    if "synth" in found and any(k in found for k in _QUALIFIED_KINDS):
        synth_tokens = len(re.findall(r"synth", lower))
        qual_tokens = len(
            re.findall(r"(?:tropical|future|futuristic|dubstep|edm|big(?:-| )?room|house|techno|trance|trap|dnb|jungle|hardstyle|phonk|synthwave|garage|amapiano|afro(?:-| )?house|grime)(?:\s+(?:edm|bass))?\s+synth", lower)
        )
        if synth_tokens <= qual_tokens:
            found.remove("synth")
    # "deep house" / "afro house" are one kind each, not house + deep_house
    if "house" in found and "deep_house" in found:
        found.remove("house")
    if "house" in found and "afro_house" in found:
        found.remove("house")
    return found


def extract_target_bpm(prompt: str) -> float | None:
    """Target tempo like '128 bpm', '128bpm', 'tempo 128', 'to 128 bpm'."""
    lower = normalize_prompt(prompt)
    m = re.search(r"(\d{2,3}(?:\.\d+)?)\s*bpm\b", lower)
    if m:
        try:
            bpm = float(m.group(1))
            if 40.0 <= bpm <= 220.0:
                return bpm
        except ValueError:
            pass
    m = re.search(r"\bbpm\s*(?:to|of|at|=|:)?\s*(\d{2,3}(?:\.\d+)?)\b", lower)
    if m:
        try:
            bpm = float(m.group(1))
            if 40.0 <= bpm <= 220.0:
                return bpm
        except ValueError:
            pass
    m = re.search(r"\btempo\s+(?:of\s+|to\s+|at\s+)?(\d{2,3}(?:\.\d+)?)\b", lower)
    if m:
        try:
            bpm = float(m.group(1))
            if 40.0 <= bpm <= 220.0:
                return bpm
        except ValueError:
            pass
    return None


def _mix_stem_of(instrument: str) -> str:
    """Fold any instrument onto a Demucs mixer stem."""
    if instrument in MIX_STEMS:
        return instrument
    return "other"


def extract_chords(prompt: str) -> list[str] | None:
    """Named chord progression in a prompt, as display names ("Am", "C/G").

    Returns None when the prompt has no chord progression, so ordinary
    instrument requests stay on the existing path.
    """
    try:
        from server.ml.chords import parse_progression

        chords = parse_progression(prompt)
    except Exception:
        return None
    return [chord.name for chord in chords] if chords else None


_ADD_VERB_RE = re.compile(r"\b(?:add|play|layer|put|bring|insert|create|generate)\b")


def extract_added_instrument(prompt: str) -> str | None:
    """Instrument that follows the add/play verb, not a later reference.

    "add drums ... below the voice" must add drums, not treat the voice as the
    target. This mirrors how people actually phrase layered requests.
    """
    lower = normalize_prompt(prompt)
    match = _ADD_VERB_RE.search(lower)
    if not match:
        return None
    tail = lower[match.end(): match.end() + 80]
    # Stop at the first clause boundary so a later reference ("below the
    # voice", "with reverb") cannot become the target.
    tail = re.split(
        r"\b(?:from|at|in|with|on|under|below|behind|and|but|then)\b|[,;:]",
        tail,
        maxsplit=1,
    )[0]
    return extract_instrument(tail)


def extract_mix_gains(prompt: str) -> dict[str, float]:
    """Parse per-stem level wishes like 'drums louder, vocals quieter' or
    'vocals -3dB drums +6dB' or 'prioritize drums over vocals'.

    Returns {mix_stem: gain_db} clamped to [-12, +12]. Empty if nothing found.
    """
    lower = normalize_prompt(prompt)
    mentioned = extract_instruments(prompt)
    if not mentioned:
        return {}
    gains: dict[str, float] = {}

    # explicit per-instrument dB: "drums +6db", "vocals: -3 db", "bass at -4dB"
    # (trailing s? so "drums +6dB" matches kw "drum")
    for inst in mentioned:
        kws = _INSTRUMENT_KEYWORDS.get(inst, [inst])
        for kw in sorted(kws, key=len, reverse=True):
            m = re.search(rf"{re.escape(kw)}s?\s*(?:at|to|by)?\s*([+-]?\d+(?:\.\d+)?)\s*db\b", lower)
            if m:
                try:
                    gains[_mix_stem_of(inst)] = max(-12.0, min(12.0, float(m.group(1))))
                    break
                except ValueError:
                    pass
        else:
            continue
        continue
    if gains:
        return gains

    # "X louder ... Y quieter / lower / softer / down" in one prompt
    louder = {"louder", "up", "higher", "forward", "prominent", "punchier", "stronger"}
    quieter = {"quieter", "quiet", "down", "lower", "softer", "back", "buried", "muted", "reduce"}
    # split on "and", ",", "but", "while", "over", "vs"
    chunks = re.split(r"\s+(?:and|but|while|whereas)\s+|,|;|\s+over\s+|\s+vs\.?\s+", lower)
    for chunk in chunks:
        chunk_insts: list[str] = []
        for inst in mentioned:
            if any(kw in chunk for kw in _INSTRUMENT_KEYWORDS.get(inst, [])):
                chunk_insts.append(inst)
        if not chunk_insts:
            continue
        is_up = any(w in chunk for w in ("louder", "turn it up", "turn up", "raise", "increase", "boost", "bring up", "push up", "more "))
        is_up = is_up or ("up" in chunk and "turn" in chunk) or "louder" in chunk
        is_down = any(w in chunk for w in ("quieter", "quiet", "turn down", "lower", "reduce", "softer", "sit back", "push back", "less "))
        # bare direction words
        if not is_up and not is_down:
            if any(w in chunk for w in louder):
                is_up = True
            if any(w in chunk for w in quieter):
                is_down = True
        if is_up and not is_down:
            for inst in chunk_insts:
                gains[_mix_stem_of(inst)] = 6.0
        elif is_down and not is_up:
            for inst in chunk_insts:
                gains[_mix_stem_of(inst)] = -6.0
    if gains:
        return gains

    # "prioritize drums" / "feature the vocals" / "bring drums forward"
    # only the head (before over/vs/and) gets boosted; the tail gets dipped
    m = re.search(r"(?:priorit(?:ize|ise)|feature|spotlight|bring\s+\w+\s+forward|push\s+\w+\s+forward)\s+(?:the\s+)?([a-z &,\-]+)", lower)
    if m:
        tail = m.group(1)
        head = re.split(r"\s+over\s+|\s+vs\.?\s+|\s+and\s+|,", tail)[0]
        for inst in mentioned:
            if any(kw in head for kw in _INSTRUMENT_KEYWORDS.get(inst, [])):
                gains[_mix_stem_of(inst)] = 6.0
        # de-prioritize the rest mentioned alongside ("over vocals" tail)
        rest = [i for i in mentioned if _mix_stem_of(i) not in gains]
        for inst in rest:
            gains.setdefault(_mix_stem_of(inst), -3.0)
        if gains:
            return gains
    return gains


_FILLER_PATTERN = re.compile(r"(?<![a-z])(um+|uh+|ah+|er+)s?(?![a-z])")


# --- Casual / conversational prompt normalisation -----------------------------
# Measured on 20 everyday phrasings: 5 fell through to Intent.UNKNOWN, almost
# all because of wording rather than missing capability -- "kill the hiss",
# "take out the ums", "can u make it cinematic". Matching here is phrase-based,
# so the vocabulary gap, not the logic, is the failure mode.
#
# This maps casual wording onto the canonical terms the keyword tables already
# use. It deliberately does NOT expand contractions: the tables carry literal
# forms like "cant hear the voice" alongside "can't hear the voice", and
# rewriting "cant" to "can not" would silently break them. Both spellings stay
# listed instead.
_CASUAL_TERMS = [
    # politeness / filler that carries no intent
    (r"\b(please|pls|plz|kindly|thanks|thank you|thx)\b", " "),
    # NB: "just" is NOT filler. "just the vocals" means *only* the vocals and
    # the tables rely on it; stripping it dropped "just the vocals no music"
    # from ISOLATE to UNKNOWN.
    (r"\b(hey|ok|okay|so|well|now|really|actually|perhaps)\b", " "),
    # text-speak
    (r"\bu\b", "you"),
    (r"\bpls\b", " "),
    (r"\bwanna\b", "want to"),
    (r"\bgonna\b", "going to"),
    (r"\bgotta\b", "got to"),
    (r"\bcuz\b", "because"),
    (r"\bsounds?\s+good\b", " "),
    # casual verbs -> canonical ones the keyword tables already match
    (r"\bget rid of\b", "remove"),
    (r"\btake out\b", "remove"),
    (r"\bdo away with\b", "remove"),
    (r"\b(clean out|clear out)\b", "remove"),
    (r"\b(kill|nuke|wipe|scrub)\b", "remove"),
    (r"\bmute(d)?\b", "remove"),
    (r"\bbury\b", "remove"),
    (r"\b(lift|bring up|bring forward|push up)\b", "boost"),
    (r"\b(turn up|volume up|make it louder|much louder)\b", "boost"),
    (r"\b(turn down|volume down|quieter)\b", "reduce"),
    (r"\b(speed up|quicker|faster)\b", "speed"),
    (r"\b(slow down|slower)\b", "slow"),
    (r"\b(chop|chopped)\b", "cut"),
    (r"\b(blend in|mix in|layer in)\b", "add"),
    (r"\bduet with\b", "combine"),
    (r"\bmix (it )?with\b", "combine"),
]


def normalize_prompt(prompt: str) -> str:
    """Lowercase and rewrite casual wording into the canonical vocabulary.

    Applied at every site that previously did ``prompt.lower()`` so intent,
    instrument, time-range and duration extraction all see the same normalised
    text.
    """
    lower = prompt.lower()
    for pattern, repl in _CASUAL_TERMS:
        lower = re.sub(pattern, repl, lower)
    return re.sub(r"\s+", " ", lower).strip()


STYLE_KEYWORDS = {
    # deep_house first: "deep house" contains the substring "house"
    "deep_house": ["deep house", "deep-house", "deep_house", "deep house style"],
    "house": ["house music", "house style", "four-on-the-floor", "four on the floor", "french house"],
    "techno": ["techno style", "melodic techno", "peak-time techno", "techno groove"],
    "trance": ["trance style", "uplifting trance", "psytrance", "psy-trance"],
    "trap": ["trap style", "trap edm", "hybrid trap"],
    "dnb": ["drum and bass style", "drum & bass", "dnb style", "jungle style"],
    "hardstyle": ["hardstyle", "hard style", "rawstyle"],
    "phonk": ["phonk style", "drift phonk"],
    "synthwave": ["synthwave", "retrowave", "outrun style", "synth-wave"],
    "garage": ["uk garage", "garage style", "2-step", "2step", "speed garage"],
    "amapiano": ["amapiano", "amapiano style", "log drum"],
    "afro_house": ["afro house", "afrohouse", "afro-house"],
    "jungle": ["jungle style", "amen break"],
    "grime": ["grime", "eskibeat", "eski beat"],
    "tropical": ["tropical", "tropical edm", "tropical house", "summer edm"],
    "edm": ["edm style", "edm drop", "festival edm", "big room", "bigroom", "big-room"],
    "futuristic": ["futuristic", "futuristic edm", "future bass", "future-bass", "future edm"],
    "dubstep": ["dubstep", "dubstep style", "wobble", "riddim", "brostep"],
    "lofi": ["lo-fi", "lofi", "chillhop"],
    "acoustic": ["acoustic style", "unplugged"],
}

# People describe a *feeling* far more often than a genre ("make it
# cinematic", "make it heavier"). These route to the nearest existing
# treatment rather than failing to Intent.UNKNOWN. The UI says "treated as X",
# so the substitution stays visible and is not passed off as a conversion.
#
# Kept as a separate table and merged below: defining these keys inside
# STYLE_KEYWORDS itself would silently overwrite the real style words.
STYLE_FEELING_WORDS = {
    "lofi": ["mellow", "laid back", "chill", "chilled out", "drowsy"],
    "futuristic": ["cinematic", "epic", "trailer", "widescreen", "huge", "spacious"],
    "acoustic": ["raw", "natural", "organic", "stripped back"],
    # NOTE: "dark"/"brighter"/"energetic" are deliberately absent -- they belong to
    # MOOD, and STYLE is matched *before* MOOD, so "dark" as a substring swallowed
    # "make it darker" and turned a mood request into a style conversion.
    "techno": ["industrial", "mechanical", "driving"],
    "house": ["groovy", "sunny", "upbeat", "happy", "bouncy"],
    "trap": ["aggressive", "hard hitting", "punchy", "trap heavy"],
    "dubstep": ["heavy", "dirty", "monster", "wobble heavy"],
    "trance": ["euphoric", "emotional", "dreamy", "floaty", "uplifting"],
}

for _style, _feelings in STYLE_FEELING_WORDS.items():
    if _style in STYLE_KEYWORDS:
        STYLE_KEYWORDS[_style] = STYLE_KEYWORDS[_style] + _feelings

ENHANCE_KEYWORDS = [
    "make voices clearer", "voices clearer", "enhance vocal", "clear vocal",
    "remove background noise", "remove disturbances", "denoise", "de-noise",
    "clean up voice", "vocal clarity", "reduce hiss", "remove hiss",
    # voice-audibility phrasing ("make her voice audible", "voice more clear")
    "make voice", "make her voice", "make his voice", "make the voice",
    "voice clear", "voices clear", "vocal clear", "speech clear",
    "voice audible", "vocal audible", "voices audible", "more audible",
    "cant hear the voice", "can't hear the voice", "cannot hear the voice",
    "hear her", "hear him", "hear the voice", "hear the vocal",
    "background noise", "background hiss", "background sound",
    "muffled", "muffle", "crisp vocal", "crisp voice",
    "clean up the voice", "clean the voice", "clean the vocal",
    "clean up vocals", "clean vocals", "clean up vocal",
    "clear up the voice", "clear up voice",
    "make me louder", "make myself", "hear me", "my voice",
    # sudden real-world disturbances (horns, drills, traffic, sirens)
    "car horn", "horn noise", "honk", "honking",
    "drill", "drilling", "construction", "traffic", "siren",
    "disturbance", "disturbances", "background disturbances",
    "unwanted sound", "unwanted sounds", "unnecessary noise",
    "popping", "plosive", "mic pop", "click", "bang", "clatter",
    "interruptions",
]

# Drum-piece keywords for selective adds ("add only snare", "kick drum").
_DRUM_PART_KEYWORDS: dict[str, list[str]] = {
    "kick": ["kick", "bass drum", "kick drum"],
    "snare": ["snare", "snare drum", "rim", "rimshot", "rim shot", "clap"],
    "hats": ["hat", "hi-hat", "hihat", "high hat", "cymbal", "ride", "crash",
             "shaker", "open hat", "closed hat"],
}


def _mentions_noise(prompt: str) -> bool:
    """True when the request names a real noise/disturbance to clean up.

    Guards the substring trap in ENHANCE_KEYWORDS: "phonk" (a real EDM style)
    contains "honk", so without this a phonk request is read as "remove the car
    horn" and hijacks the intent.
    """
    lower = normalize_prompt(prompt)
    if "phonk" in lower:
        return False
    return any(k in lower for k in ENHANCE_KEYWORDS)


def voice_flags(prompt: str) -> dict:
    """Shared vocal-clarity params: aggression, audibility lift, mix-denoise."""
    lower = normalize_prompt(prompt)
    voice_words = ("vocal", "voice", "voices", "speech", "speak", "sing",
                   "dialogue", "podcast", "singer", "vocalist", "narrat")
    noise_words = ("noise", "hiss", "disturbance", "denoise", "de-noise",
                   "hum", "buzz", "background", "horn", "honk", "drill",
                   "construction", "traffic", "siren", "crowd", "chatter",
                   "wind", "pop", "click", "bang", "clatter", "rumble")
    music_words = ("drum", "kick", "snare", "hat", "bass", "guitar", "piano", "keys",
                    "synth", "mix", "song", "track", "beat", "instrument", "stem",
                    "accompaniment", "band", "singer")

    return {
        "aggressive": bool(re.search(
            r"\b(very|really|super|extremely|heavily|completely|totally|a lot|all( the)? (background )?noise|much noise|horn|honk|drill|construction|siren|traffic)\b", lower)),
        "level_boost": bool(re.search(
            r"audible|can'?t hear|cannot hear|loud and clear|bring .*voice (up|forward|out)|voice.*(louder|up front)|make me |myself|my voice|hear me\b|stand out|up front|more prominent", lower)),
        "denoise_mix": (any(k in lower for k in noise_words)
                        and not any(k in lower for k in voice_words)),
        # Accompaniment present -> the voice sits in a mix and Demucs stem
        # separation is the right tool. Bare voice/noise complaints -> spectral
        # processing, because Demucs is trained on music and measurably made
        # speech SNR worse (-5 to -7 dB).
        "music_context": any(k in lower for k in music_words),
    }


def extract_drum_parts(prompt: str) -> list[str] | None:
    """Which drum pieces to synthesize. None = full kit.

    - "add drums" (no specific piece named) -> None (full kit)
    - "add only snare" / "just the kick drum" -> ["snare"] / ["kick"]
    - "add kick and snare" -> ["kick", "snare"]
    - "add drums without hats" -> ["kick", "snare"]
    """
    lower = normalize_prompt(prompt)
    if not re.search(r"\b(drum|drums|kick|snare|hat|hihat|hi-hat|cymbal|percussion|rim|rimshot|clap|ride|crash|shaker)\b", lower):
        return None
    found: list[str] = []
    for part, kws in _DRUM_PART_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}s?\b", lower):
                found.append(part)
                break
    if not found:
        return None  # generic "drums"/"percussion" -> full kit
    # exclusions: "drums without hats", "no cymbals", "except the kick"
    excluded = set()
    for part, kws in _DRUM_PART_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"(?:without|except|minus|no)\s+(?:the\s+)?{re.escape(kw)}s?\b", lower):
                excluded.add(part)
    found = [p for p in found if p not in excluded]
    if not found:
        return None
    # "kick drum" alone (singular, no plural "drums"/"hats"/"snares") = kick only.
    # But "kick drums" / "drums" plural with no other piece = full kit.
    if len(found) == 1 and re.search(r"\bdrums\b", lower):
        others_named = any(
            kw in lower
            for part, kws in _DRUM_PART_KEYWORDS.items() if part != found[0]
            for kw in kws
        )
        if not others_named:
            return None
    return found


def extract_groove(prompt: str) -> str:
    lower = normalize_prompt(prompt)
    if any(k in lower for k in ["hardstyle", "rawstyle", "reverse bass"]):
        return "hardstyle"
    if any(k in lower for k in ["uk garage", "speed garage", "2-step", "2step", "two-step", "two step"]) or re.search(r"\bgarage\b", lower):
        return "garage"
    if "amapiano" in lower or "log drum" in lower or "logdrum" in lower:
        return "amapiano"
    if any(k in lower for k in ["afro house", "afrohouse", "afro-house"]):
        return "afro_house"
    if any(k in lower for k in ["grime", "eskibeat", "eski"]):
        return "grime"
    if (any(k in lower for k in ["jungle", "amen break"])
            or re.search(r"\bamen\b", lower)):
        return "jungle"
    if any(k in lower for k in ["drum and bass", "drum & bass", "dnb"]):
        return "dnb"
    if any(k in lower for k in ["trap edm", "hybrid trap"]) or ("trap" in lower and any(w in lower for w in ("drum", "kick", "snare", "hat", "cymbal", "percussion", "808"))):
        return "trap"
    if any(k in lower for k in ["psytrance", "psy-trance", "uplifting trance", "trance"]):
        return "trance"
    if "techno" in lower:
        return "techno"
    if "deep house" in lower or "deep-house" in lower:
        return "deep_house"
    if "tech house" in lower or "french house" in lower:
        return "tech_house"
    if re.search(r"\bhouse\b", lower):
        return "house"
    if any(k in lower for k in ["synthwave", "retrowave", "outrun"]):
        return "synthwave"
    if "phonk" in lower:
        return "phonk"
    if any(k in lower for k in ["dubstep", "wobble", "riddim", "brostep"]):
        return "dubstep"
    if any(k in lower for k in ["futuristic", "future bass", "future-bass", "future edm"]):
        return "future"
    if any(k in lower for k in ["tropical edm", "tropical house", "tropical"]):
        return "tropical"
    if any(k in lower for k in ["big room", "bigroom", "big-room", "festival edm"]):
        return "big_room"
    if re.search(r"\bedm\b", lower):
        return "big_room"
    if any(k in lower for k in ["swing", "shuffled", "shuffle"]):
        return "swing"
    if any(k in lower for k in ["four-on-the-floor", "four on the floor", "house groove", "four to the floor"]):
        return "four_on_floor"
    if any(k in lower for k in ["syncopat", "funky", "groovy", "offbeat groove"]):
        return "funky"
    if any(k in lower for k in ["half-time", "half time", "halftime", "laid back", "laid-back"]):
        return "half_time"
    if any(k in lower for k in ["double-time", "double time", "doubletime", "driving", "energetic groove"]):
        return "double_time"
    return "default"


def extract_style(prompt: str) -> str | None:
    lower = normalize_prompt(prompt)
    for style, keys in STYLE_KEYWORDS.items():
        if any(k in lower for k in keys):
            return style
    # generic "convert ... into X style" capture
    m = re.search(r"(?:into|to|as)\s+(?:a\s+)?([a-z\- ]+?)\s*style", lower)
    if m:
        return m.group(1).strip().replace(" ", "_")[:32]
    return None


# Transient mechanical noise words: clicks, clanks, knocks, crackle. These are
# impulsive bursts, not stationary hiss, and need declarative declick repair.
_DECLICK_RE = re.compile(
    r"\b(clicks?|clicking|clickity|clickety|clanks?|clanking|clack|clacks|clacking|"
    r"clatter|knocks?|knocking|crackle|crackles|crackling|pops?|popping|"
    r"ticks?|ticking|thumps?|thumping|declick|de-click)\b"
)


def classify_intent(prompt: str) -> Intent:
    lower = normalize_prompt(prompt)

    # --- transient clicks / clanks / knocks -----------------------------------
    # "remove the clickity clanking sound" is transient noise removal, not
    # voice clarity: it used to land in ENHANCE_VOCALS with denoise off and
    # changed nothing. A named time range still goes to inpainting.
    _declick_word = bool(_DECLICK_RE.search(lower))
    _remove_verb = bool(re.search(
        r"\b(remove|delete|drop|get rid of|cut|kill|clean|clear|fix|without|less|"
        r"reduce|no more|declick|de-click)\b",
        lower,
    ))
    if _declick_word and (_remove_verb or "declick" in lower):
        if not re.search(r"\b(paint|inpaint|replace)\b", lower):
            t_start, _t_end = extract_time_range(prompt)
            if t_start is not None:
                return Intent.PAINT
            return Intent.POLISH

    # --- multi-effect polish -------------------------------------------------
    # "clean up the recording, add a little reverb, adjust the volume and
    # reduce background noise" is several jobs, not one. Detect it before the
    # single-purpose noise/reverb/normalize branches so none of them wins and
    # silently drops the rest.
    _noise = bool(re.search(r"\b(noise|noisy|hiss|hum|denoise|de-noise|background\s+(?:noise|sound|hum))\b", lower))
    _reverb = bool(re.search(r"\b(reverb|room|hall|space|ambien|cathedral)\b", lower))
    _level = bool(re.search(r"\b(volume|level|normaliz|normalis|loudness|louder|quieter|quiet)\b", lower))
    _polish_word = bool(re.search(r"\b(perfect|polish|radio[- ]ready|release[- ]ready|clean\s+up|cleanup|clean\s+(?:the\s+)?(?:audio|voice|vocals?|speech|recording|mix|track|song)|master(?:ing)?)\b", lower))
    _paint_request = bool(re.search(r"\b(paint|inpaint|cough|sneeze|click|pop|thump)\b", lower))
    if not _paint_request and (_polish_word or sum([_noise, _reverb, _level]) >= 2):
        return Intent.POLISH

    # import-your-own-stem: "mix my uploaded stem", "import a stem", "blend this stem in"
    # (must run before SEPARATE so "stems" doesn't hijack it)
    if "stem" in lower and any(
        w in lower for w in ["import", "my stem", "my own", "own stem", "uploaded", "mix in", "blend", "mix my", "mix this", "add my stem", "second file", "other track", "another track"]
    ):
        return Intent.MIX_STEM

    # A second *file* is the common case and people rarely say "stem".
    # "combine these two files", "merge with the second recording",
    # "match it with my other track" all mean MIX_STEM. Requires an explicit
    # second-file cue so it cannot swallow plain instrument COMBINE.
    if re.search(
        r"\b(second|other|another|2nd|backing|these)\b.*\b(two|track|file|recording|song|take|audio|clip)\b",
        lower,
    ) or re.search(
        r"\b(combine|merge|blend|match|jam|layer)\b.*\b(with|and|together)\b.*\b(track|file|recording|song|take|audio|clip)\b",
        lower,
    ):
        return Intent.MIX_STEM

    # "jam this in" / "jam the loop with the track" -- bringing in a second file.
    # Also ahead of MIX, because "jam" should not be read as a level change.
    if re.search(r"\bjam\b", lower):
        return Intent.MIX_STEM

    # music / EDM style classification question ("what genre is this?",
    # "what edm style is this?", "classify this track"). Runs before STYLE
    # (conversion) and SPEED so questions don't become edits.
    _classify_q = (
        "what genre" in lower or "which genre" in lower or "what style" in lower
        or "which style" in lower or "what kind of music" in lower
        or "what type of music" in lower or "what edm" in lower
        or "which edm" in lower or "what subgenre" in lower or "which subgenre" in lower
        or "classify" in lower or "identify the genre" in lower or "identify the style" in lower
        or "genre is this" in lower or "style is this" in lower
        or "what bpm" in lower or "what tempo" in lower or "which bpm" in lower
        or "which tempo" in lower or "detect bpm" in lower or "detect tempo" in lower
        or "how fast is" in lower or "how many bpm" in lower
    )
    if _classify_q:
        return Intent.CLASSIFY
    # "is this house or techno?" — style identification question
    if re.search(r"\bis this\b.*\b(house|techno|trance|trap|dnb|dubstep|phonk|synthwave|garage|amapiano|edm|jungle|grime|hiphop|pop|rock|jazz)\b", lower) and "?" in prompt:
        return Intent.CLASSIFY

    # Speaker operations, checked before the generic separate/isolate/remove
    # branches — "split by speaker" would otherwise be swallowed by SEPARATE.
    if re.search(r"\b(split|separate|export)\b[^.]{0,30}\b(speakers?|voices?)\b", lower) \
            or re.search(r"\b(speakers?|voices?)\b[^.]{0,30}\b(split|separate|export)\b", lower):
        return Intent.SPLIT_SPEAKERS
    if re.search(r"\b(chapters?|section markers?|table of contents)\b", lower):
        return Intent.CHAPTERS
    # Keep/remove require the word "speaker": "remove background noise from her
    # voice" is a voice cleanup, not a speaker selection.
    if re.search(r"\b(keep|only|just|extract|isolate)\b[^.]{0,30}\bspeakers?\b", lower):
        return Intent.KEEP_SPEAKER
    if re.search(r"\b(remove|delete|drop|get rid of|cut|mute|kill)\b[^.]{0,30}\bspeakers?\b", lower):
        return Intent.REMOVE_SPEAKER

    # "keep only the vocal / leave me just the voice" must be read as ISOLATE,
    # and it has to be checked BEFORE the generic REMOVE branch -- otherwise
    # "remove all instruments and keep the voice" removed the *voice* instead,
    # which is the opposite of what was asked.
    if re.search(r"\b(remove|strip|kill|get rid of|mute)\b[^.]{0,40}\b(instruments?|music|accompaniment|backing)\b", lower) \
            and re.search(r"\b(keep|leave|only|just|want)\b[^.]{0,30}\b(voice|vocal|vocals|singer|singing)\b", lower):
        return Intent.ISOLATE

    if _mentions_noise(prompt):
        return Intent.ENHANCE_VOCALS
    # stem mixer ("drums louder, vocals quieter", "balance the mix", "prioritize drums"):
    # needs 2+ stems, or 1 stem + an explicit mix/balance/prioritize word.
    # Runs before GAIN/BOOST so "vocals -3dB drums +6dB" mixes instead of mastering.
    _gains = extract_mix_gains(prompt)
    _mix_words = ("balance", "rebalance", "prioritiz", "prioritise", "feature the",
                  "bring forward", "push forward", "sit back", " fader", "levels",
                  " in the mix", "of the mix", "stem mix")
    if _gains and (len(_gains) >= 2 or any(w in lower for w in _mix_words) or "mix" in lower):
        return Intent.MIX
    # precise gain knob ("set gain +3dB", "volume to 80%") beats the fuzzy BOOST
    if re.search(r"[+-]?\d+(?:\.\d+)?\s*db\b", lower) or re.search(r"\bgain\b", lower):
        return Intent.GAIN
    if any(
        w in lower
        for w in ["set volume", "volume to ", "increase volume", "reduce volume", "lower the volume", "raise the volume", "turn the volume up", "turn the volume down", "make it quieter"]
    ):
        return Intent.GAIN
    style = extract_style(prompt)
    # \bstyle\b so "hardstyle" doesn't count as the word "style"
    if style and (any(w in lower for w in ["convert", "make it", "turn into", "remix"]) or re.search(r"\bstyle\b", lower)):
        return Intent.STYLE

    if any(
        w in lower
        for w in ["cant hear", "can't hear", "cannot hear", "too quiet", "too soft", "louder", "turn it up", "turn up the", "bring up the", "pump up", "boost the", "boost "]
    ) or re.search(r"\b(boost|lift|amplify|raise|turn ?up)\b", lower):
        # The whole-word arm exists because normalise_prompt rewrites
        # "make it louder" to a bare "boost", which matches neither "boost "
        # nor "boost the" -- that silently broke one of the most common
        # phrasings in the product.
        return Intent.BOOST

    # combine first: "add both drums and bass" must beat the single-add branch
    mentioned = extract_instruments(prompt)
    if "combin" in lower or "comebin" in lower:
        if mentioned:
            return Intent.COMBINE
    if (
        any(w in lower for w in ["both", "together", "merge", "mix them", "layer them"])
        and len(mentioned) >= 2
    ):
        return Intent.COMBINE

    if any(w in lower for w in ["add ", "generate", "create", "insert", "layer", "synthesize"]):
        # "add bass / synth / drums" must be checked before remove/isolate
        # "add techno drums" = drums with a techno groove (single add), not a combine
        _groove_kinds = _GROOVE_KINDS
        _explicit_combine = any(w in lower for w in ["both", "together", "combine", "comebin", "merge", " and ", "layer them", "mix them"])
        _percussive = any(w in lower for w in ("drum", "kick", "snare", "hat", "cymbal", "percussion", "breakbeat", "break beat"))
        if len(mentioned) >= 2:
            if not (set(mentioned) <= ({"drums"} | _groove_kinds) and _percussive and not _explicit_combine):
                return Intent.COMBINE
            # else: fall through to single ADD (drums + groove kind)
        if extract_instrument(prompt):
            return Intent.ADD_INSTRUMENT
        if extract_wave(prompt):
            return Intent.ADD_INSTRUMENT
        if any(k in lower for k in ["bass", "drum", "synth", "guitar", "piano", "keys", "pad", "strings", "tropical", "future", "futuristic", "dubstep", "wobble", "edm", "big room", "bigroom", "lead", "pluck", "supersaw", "riddim", "808", "acid", "reese", "techno", "trance", "trap", "hardstyle", "phonk", "synthwave", "dnb", "house", "garage", "amapiano", "afro", "jungle", "grime", "brass", "sax", "trumpet", "flute", "violin", "cello", "harp", "marimba", "choir", "organ", "arp", "square"]):
            return Intent.ADD_INSTRUMENT
    if any(w in lower for w in ["trim", "cut", "crop", "shorten"]):
        # "cut the pauses" / "trim the ums" are cleanup, not a region trim —
        # let the remove branch handle them.
        if not any(s in lower for s in ("pause", "gap", "silence", "filler", "ums", "ahs", "uhs")):
            return Intent.TRIM
    if any(w in lower for w in ["inpaint", "fill smoothly", "seamless", "paint over", "fill the gap", "clean up the", "remove the cough", "fix that"]):
        return Intent.PAINT
    if any(w in lower for w in ["remove", "delete", "drop", "get rid of", "cut out", "cut", "trim"]):
        has_filler = "filler" in lower or _FILLER_PATTERN.search(lower)
        has_silence = any(w in lower for w in ["silence", "silent", "pause", "gap", "quiet part"])
        if has_filler or has_silence:
            return Intent.REMOVE_FILLERS if has_filler else Intent.REMOVE_SILENCE
        return Intent.REMOVE
    if any(w in lower for w in ["separate", "split", "stems", "stem"]):
        return Intent.SEPARATE
    if any(w in lower for w in ["convert", "export", "change format", "to mp3", "to wav", "to flac", "to aac", "to ogg"]):
        return Intent.CONVERT
    if any(w in lower for w in ["isolate", "keep only", "only the", "just the", "extract"]):
        return Intent.ISOLATE
    if any(w in lower for w in ["fade"]):
        return Intent.FADE
    if any(w in lower for w in ["normalize", "volume", "loudness", "level"]):
        return Intent.NORMALIZE
    if any(w in lower for w in ["darker", "brighter", "energetic", "calm", "mood", "feel"]) or re.search(r"\btone\b", lower):
        return Intent.MOOD
    if any(w in lower for w in ["speed", "tempo", "bpm", "ramp"]) or re.search(
        r"\b(fast|faster|slow|slower|speed ?up|speed ?down)\b", lower
    ):
        return Intent.SPEED
    if any(w in lower for w in ["reverb", "echo", "delay", "space"]):
        return Intent.REVERB
    if re.search(r"\breverse[sd]?\b", lower) or re.search(r"\bbackwards\b", lower):
        if "reverse bass" not in lower:
            return Intent.REVERSE
    if re.search(r"\b(loop|loops|looping|repeat|repeats)\b", lower):
        return Intent.REPEAT
    if (re.search(r"\btranspose\b", lower) or re.search(r"\bsemitones?\b", lower)
            or re.search(r"\bpitch\b", lower)
            or re.search(r"\btune\s+(it\s+)?(up|down|higher|lower)\b", lower)):
        return Intent.TRANSPOSE
    return Intent.UNKNOWN


def extract_format(prompt: str) -> str | None:
    formats = ["mp3", "wav", "flac", "aac", "ogg", "m4a"]
    lower = normalize_prompt(prompt)
    for fmt in formats:
        # word boundary so "synthwave" doesn't match "wav"
        if re.search(rf"\b{re.escape(fmt)}\b", lower):
            return fmt
    return None


def extract_duration_seconds(prompt: str) -> float | None:
    # `(?<![\d.])` stops "0.5 seconds" from being read as "5 seconds".
    match = re.search(r"(?<![\d.])(\d+)\s*sec(?:ond)?s?", prompt, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(r"(\d+)\s*min(?:ute)?s?", prompt, re.IGNORECASE)
    if match:
        return float(match.group(1)) * 60
    return None


def suggest_alternatives(prompt: str, limit: int = 3) -> list[str]:
    """Concrete follow-up prompts when a request falls through to UNKNOWN.

    A vague ask like "make it sound better" is not a parsing failure, it is an
    under-specified one. Rather than a dead end, offer the nearest things this
    engine can actually do, chosen from whatever the prompt *did* mention.
    """
    lower = normalize_prompt(prompt)
    out: list[str] = []

    def add(*items: str) -> None:
        for i in items:
            if i not in out:
                out.append(i)

    # Prefer the topic the user actually raised.
    if any(w in lower for w in ("voice", "vocal", "speech", "podcast", "talk", "she", "he", "speaker")):
        add("Make her voice clear and audible", "Remove background noise", "Normalize all speakers to the same volume")
    if any(w in lower for w in ("noise", "hiss", "hum", "static", "room", "background", "echo", "reverb")):
        add("Remove background noise", "Make the voice clearer and louder", "Remove room noise")
    if any(w in lower for w in ("quiet", "loud", "volume", "boost", "turn up", "turn down", "soft")):
        add("Boost the vocals", "Normalize the volume", "Turn it up")
    if any(w in lower for w in ("beat", "drum", "kick", "snare", "groove", "rhythm")):
        add("Add drums that match the track", "Give me the drums as a stem")
    if any(w in lower for w in ("music", "instrument", "guitar", "piano", "bass", "synth")):
        add("Add a bass line", "Keep only the vocals", "Give me the drums as a separate stem")
    if any(w in lower for w in ("short", "shorten", "trim", "cut", "long", "length", "intro", "outro")):
        add("Trim from 0:00 to 0:30", "Remove the first 10 seconds", "Make a highlight reel from the best parts")
    if any(w in lower for w in ("better", "good", "improve", "nicer", "clean", "clear", "fix")):
        add("Make this section sound darker", "Clean up the vocals", "Add drums that match the track")

    # Nothing matched: offer the three most common real jobs.
    if not out:
        add(
            "Trim from 0:00 to 0:30",
            "Remove background noise",
            "Add drums that match the track",
        )
    return out[:limit]


def regex_plan_from_prompt(prompt: str) -> PromptPlan:
    intent = classify_intent(prompt)
    chord_names = extract_chords(prompt)
    if chord_names:
        lower_chords = normalize_prompt(prompt)
        if (
            re.search(r"\b(add|play|strum|layer|put|bring|include|use|with|make)\b", lower_chords)
            or "chord" in lower_chords
        ):
            intent = Intent.ADD_INSTRUMENT
    # "add drums from 30 seconds" is a single timed add, even when the prompt
    # also names the vocal as a level reference ("below the voice").
    if re.search(
        r"\b(add|play|layer)\b.*\b(?:from|at|starting(?:\s+at)?)\s+(?:\d+:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds?))\b",
        normalize_prompt(prompt),
    ):
        intent = Intent.ADD_INSTRUMENT
    # "combine" needs two instruments; "add drums from 30 s" is a single add.
    if intent == Intent.COMBINE and len(extract_instruments(prompt)) <= 1:
        intent = Intent.ADD_INSTRUMENT
    start, end = extract_time_range(prompt)
    instrument = extract_instrument(prompt)
    fmt = extract_format(prompt)
    duration = extract_duration_seconds(prompt)

    params: dict = {}

    if start is not None:
        params["start"] = start
    if end is not None:
        params["end"] = end
    if instrument:
        params["instrument"] = instrument
    if fmt:
        params["format"] = fmt
    if duration:
        params["duration"] = duration

    if intent == Intent.CLASSIFY:
        # identification question is read-only — drop edit params that leak
        # in from generic extraction (timestamps, instruments, formats).
        return PromptPlan(intent=intent, params={}, raw_prompt=prompt)

    if intent == Intent.MOOD:
        lower = normalize_prompt(prompt)
        if "dark" in lower:
            params["mood"] = "dark"
        elif "bright" in lower:
            params["mood"] = "bright"
        elif "energetic" in lower or "energy" in lower:
            params["mood"] = "energetic"
        elif "calm" in lower or "chill" in lower:
            params["mood"] = "calm"

    if intent == Intent.POLISH:
        lower = normalize_prompt(prompt)
        wants_reverb = bool(re.search(r"\b(reverb|room|hall|space|ambien|cathedral)\b", lower))
        wants_level = bool(re.search(r"\b(volume|level|normaliz|normalis|loudness|louder|quieter|quiet)\b", lower))
        clean_word = bool(re.search(r"\b(clean\s+up|cleanup|noise|hiss|hum|denoise|de-noise)\b", lower))
        polish_word = bool(re.search(r"\b(perfect|polish|radio[- ]ready|release[- ]ready|master(?:ing)?)\b", lower))
        params["denoise"] = bool(clean_word or polish_word or not (wants_reverb or wants_level))
        params["denoise_strength"] = 1.5 if re.search(r"\b(strong|heavy|aggressive|very noisy)\b", lower) else 1.0
        declick_requested = bool(_DECLICK_RE.search(lower))
        params["declick"] = declick_requested
        if declick_requested:
            params["declick_strength"] = (
                1.5 if re.search(r"\b(strong|heavy|aggressive|very|loud)\b", lower) else 1.0
            )
        if wants_reverb:
            little = bool(re.search(r"\b(a little|light|subtle|slight|hint)\b", lower))
            big = bool(re.search(r"\b(lots?|heavy|big|huge|wash|cathedral|hall)\b", lower))
            params["reverb_mix"] = 0.12 if little else (0.32 if big else 0.2)
            params["reverb_seconds"] = 1.2 if little else (2.8 if big else 1.8)
        else:
            params["reverb_mix"] = 0.0
            params["reverb_seconds"] = 0.0
        params["normalize"] = bool(wants_level or polish_word)
        if declick_requested and not wants_reverb and not wants_level and not polish_word:
            # Click / clank removal is a repair, not a remaster: keep reverb,
            # normalisation and extra denoise off unless the prompt asks.
            params["denoise"] = bool(clean_word)
            params["reverb_mix"] = 0.0
            params["reverb_seconds"] = 0.0
            params["normalize"] = False

    if intent == Intent.FADE:
        lower = normalize_prompt(prompt)
        params["fade_in"] = bool(
            re.search(r"fade[\s-]*in\b", lower) or ("fade" in lower and re.search(r"\bin\b", lower))
        )
        params["fade_out"] = bool(
            re.search(r"fade[\s-]*out\b", lower) or ("fade" in lower and re.search(r"\bout\b", lower))
        )
        # "fade in 2.5s and fade out 1s" / "3s fade out" — per-side durations
        m_in = re.search(r"fade[\s-]*in[^\d]*(\d+(?:\.\d+)?)\s*s", lower) or re.search(
            r"(\d+(?:\.\d+)?)\s*s\w*\s+fade[\s-]*in", lower
        )
        m_out = re.search(r"fade[\s-]*out[^\d]*(\d+(?:\.\d+)?)\s*s", lower) or re.search(
            r"(\d+(?:\.\d+)?)\s*s\w*\s+fade[\s-]*out", lower
        )
        if m_in:
            params["fade_in_dur"] = float(m_in.group(1))
        if m_out:
            params["fade_out_dur"] = float(m_out.group(1))
        # "fade out slowly" with no number means a longer, gentler fade.
        if params.get("fade_out") and not params.get("fade_out_dur") and re.search(r"\bslow(?:ly)?\b|\blong\b", lower):
            params["fade_out_dur"] = 4.0
        if params.get("fade_in") and not params.get("fade_in_dur") and re.search(r"\bslow(?:ly)?\b|\blong\b", lower):
            params["fade_in_dur"] = 4.0

    if intent == Intent.GAIN:
        import math

        lower = normalize_prompt(prompt)
        m_db = re.search(r"([+-]?\d+(?:\.\d+)?)\s*db\b", lower)
        m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", lower)
        if m_db:
            params["gain_db"] = max(-24.0, min(24.0, float(m_db.group(1))))
        elif m_pct:
            pct = max(1.0, float(m_pct.group(1)))
            params["gain_db"] = round(20 * math.log10(pct / 100.0), 1)
        elif any(w in lower for w in ["up", "raise", "increase", "louder"]):
            params["gain_db"] = 3.0
        elif any(w in lower for w in ["down", "lower", "reduce", "quieter"]):
            params["gain_db"] = -3.0
        else:
            params["gain_db"] = 0.0

    if intent == Intent.SPEED:
        lower = normalize_prompt(prompt)
        target_bpm = extract_target_bpm(prompt)
        if target_bpm:
            params["target_bpm"] = target_bpm
        factor = 1.0
        explicit_factor = False
        vague_factor = 1.0
        # Explicit forms first: "2x faster", "speed up 1.05x", "1.5 times",
        # then bare "1.05x", then the direction-only fallbacks.
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times)\s*(?:as\s*)?(fast|faster|slow|slower)", lower)
        if m:
            num = float(m.group(1))
            factor = num if m.group(2).startswith("fast") else 1 / num
            explicit_factor = True
        if not explicit_factor:
            # "speed (up/down) (to/by) 1.05x" — the number follows the verb.
            m = re.search(r"\bspeed\b[^0-9]{0,12}(\d+(?:\.\d+)?)\s*(?:x|times)?\b", lower)
            if m and float(m.group(1)) > 0:
                factor = float(m.group(1))
                explicit_factor = True
        if not explicit_factor:
            # Bare multiplier: "1.05x", "1.5 times".
            m = re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times)\b", lower)
            if m and float(m.group(1)) > 0:
                factor = float(m.group(1))
                explicit_factor = True
        if not explicit_factor and re.search(r"\b(twice|double)\b", lower):
            factor = 2.0
            explicit_factor = True
        if not explicit_factor and re.search(r"\bhalf\b", lower):
            factor = 0.5
            explicit_factor = True
        if not explicit_factor:
            if re.search(r"\b(slow|slower|slow ?down|speed ?down)\b", lower):
                vague_factor = 0.75
            elif re.search(r"\b(fast|faster|speed ?up)\b", lower):
                vague_factor = 1.5
            elif re.search(r"\bspeed\b", lower):
                vague_factor = 1.5
        mentions_tempo = "bpm" in lower or "tempo" in lower
        if explicit_factor:
            params["speed_factor"] = min(4.0, max(0.25, factor))
        elif target_bpm:
            # exact BPM wins — vague direction words add no stretch
            pass
        elif mentions_tempo:
            # BPM-targeted tempo change without a number: ask the user for
            # the BPM instead of silently applying a default stretch.
            params["needs_bpm"] = True
        elif vague_factor != 1.0:
            params["speed_factor"] = vague_factor

    if intent in (Intent.REMOVE_FILLERS, Intent.REMOVE_SILENCE):
        # Acoustic pause bounds: "cut pauses over 0.5s" / "maximum pause 1.5s".
        # `REMOVE_SILENCE` was missing this branch, so the threshold never
        # reached `_remove_silence` and every gap was cut.
        lower = normalize_prompt(prompt)
        m = re.search(r"(?:maximum|max|up to)\s*(?:a\s*)?(?:pause|gap)?\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*(?:s|sec|second)", lower)
        if m:
            params["max_pause"] = float(m.group(1))
        else:
            # Search for the bound itself, not "<noun> over": prompts list the
            # nouns first ("pauses and silences longer than 0.5 seconds").
            m2 = re.search(r"(?:longer than|over|above|more than)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|second)", lower)
            if m2:
                params["max_pause"] = float(m2.group(1))
        m3 = re.search(r"(?:shorter than|under|below|less than)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|second)", lower)
        if m3:
            params["min_pause"] = float(m3.group(1))

    if intent in (Intent.KEEP_SPEAKER, Intent.REMOVE_SPEAKER, Intent.SPLIT_SPEAKERS):
        # "speaker 2" / "the second speaker" / "both speakers"
        m = re.search(r"\bspeaker\s*#?\s*(\d+)\b", normalize_prompt(prompt))
        if not m:
            m = re.search(r"\b(third|second|fourth|first)\s+(?:speaker|voice)\b", normalize_prompt(prompt))
            if m:
                words = {"first": 1, "second": 2, "third": 3, "fourth": 4}
                params["speaker_index"] = words[m.group(1)]
        elif m:
            params["speaker_index"] = int(m.group(1))
        if re.search(r"\b(all|every|each|both)\s+(?:of the\s+)?(?:the\s+)?speakers?\b", normalize_prompt(prompt)):
            params["all_speakers"] = True

    if intent == Intent.REVERB:
        params["reverb_amount"] = 0.5

    if intent == Intent.REVERSE:
        # region already in start/end when given; absent = whole track
        pass

    if intent == Intent.REPEAT:
        lower = normalize_prompt(prompt)
        m = re.search(r"(\d+)\s*(?:x|times)\b", lower)
        if m:
            params["times"] = max(2, min(8, int(m.group(1))))
        else:
            params["times"] = 2

    if intent == Intent.TRANSPOSE:
        lower = normalize_prompt(prompt)
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*semitones?\b", lower)
        if m:
            semi = float(m.group(1))
            # unsigned number ("down 3 semitones") takes direction from words
            if not m.group(1).startswith(("+", "-")):
                if re.search(r"\b(down|lower|drop|decrease)\b", lower):
                    semi = -abs(semi)
                elif re.search(r"\b(up|higher|raise|increase)\b", lower):
                    semi = abs(semi)
        else:
            m2 = re.search(r"(?:pitch|transpose|tune)(?:\s+it)?\s+(up|down|higher|lower)\b", lower)
            if m2:
                semi = 2.0 if m2.group(1) in ("up", "higher") else -2.0
            elif re.search(r"\b(higher|up)\b", lower):
                semi = 2.0
            elif re.search(r"\b(lower|down)\b", lower):
                semi = -2.0
            else:
                semi = 2.0
        params["semitones"] = max(-12.0, min(12.0, semi))

    if intent == Intent.ADD_INSTRUMENT:
        added_instrument = extract_added_instrument(prompt)
        if added_instrument:
            params["instrument"] = added_instrument
        m_start = re.search(
            r"\b(?:from|at|starting(?:\s+at)?)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b",
            normalize_prompt(prompt),
        )
        if m_start:
            params["start_seconds"] = float(m_start.group(1))
        if "start_seconds" not in params and params.get("start") is not None:
            try:
                params["start_seconds"] = float(params["start"])
            except (TypeError, ValueError):
                pass
        if chord_names:
            lower = normalize_prompt(prompt)
            if "piano" in lower or "keys" in lower or "keyboard" in lower:
                params["instrument"] = "piano"
            elif "guitar" in lower or "strum" in lower or "ukulele" in lower or "banjo" in lower:
                params["instrument"] = "guitar"
            else:
                params["instrument"] = params.get("instrument") or "guitar"
            params["chords"] = chord_names
            params["groove"] = extract_groove(prompt)
            m_bpm = re.search(r"(\d{2,3})\s*bpm", lower)
            if m_bpm:
                params["target_bpm"] = float(m_bpm.group(1))
            return PromptPlan(intent=Intent.ADD_INSTRUMENT, params=params, raw_prompt=prompt)
        # ensure we have an instrument even if keyword was "synth" mapped to keys
        if not params.get("instrument"):
            lower = normalize_prompt(prompt)
            wave = extract_wave(prompt)
            if wave == "808":
                params["instrument"] = "808"
            elif wave in ("supersaw",):
                params["instrument"] = "supersaw"
            elif wave in ("acid",):
                params["instrument"] = "acid"
            elif wave in ("reese",):
                params["instrument"] = "reese"
            elif wave in ("pluck",):
                params["instrument"] = "pluck"
            elif wave in ("pad",):
                params["instrument"] = "pad"
            elif wave in ("arp",):
                params["instrument"] = "arp"
            elif wave in ("square",):
                params["instrument"] = "square_lead"
            elif "hardstyle" in lower:
                params["instrument"] = "hardstyle"
            elif "phonk" in lower:
                params["instrument"] = "phonk"
            elif "synthwave" in lower or "retrowave" in lower or "outrun" in lower:
                params["instrument"] = "synthwave"
            elif "dnb" in lower or "drum and bass" in lower or "drum & bass" in lower:
                params["instrument"] = "dnb"
            elif "jungle" in lower or re.search(r"\bamen\b", lower):
                params["instrument"] = "jungle"
            elif "grime" in lower or "eski" in lower:
                params["instrument"] = "grime"
            elif "amapiano" in lower or "log drum" in lower or "logdrum" in lower:
                params["instrument"] = "amapiano"
            elif "afro house" in lower or "afrohouse" in lower or "afro-house" in lower:
                params["instrument"] = "afro_house"
            elif "garage" in lower or "2-step" in lower or "2step" in lower:
                params["instrument"] = "garage"
            elif re.search(r"\btrap\b", lower):
                params["instrument"] = "trap"
            elif "trance" in lower or "psytrance" in lower:
                params["instrument"] = "trance"
            elif "techno" in lower:
                params["instrument"] = "techno"
            elif "deep house" in lower:
                params["instrument"] = "deep_house"
            elif "house" in lower:
                params["instrument"] = "house"
            elif "dubstep" in lower or "wobble" in lower or "riddim" in lower:
                params["instrument"] = "dubstep"
            elif "tropical" in lower:
                params["instrument"] = "tropical"
            elif "futur" in lower:
                params["instrument"] = "future"
            elif "big room" in lower or "bigroom" in lower or ("edm" in lower and "style" not in lower):
                params["instrument"] = "edm"
            elif "synth" in lower or "supersaw" in lower or "lead" in lower or "pluck" in lower:
                params["instrument"] = "synth"
            elif "pad" in lower:
                params["instrument"] = "keys"
            elif "bass" in lower:
                params["instrument"] = "bass"
            elif "drum" in lower:
                params["instrument"] = "drums"
            elif "guitar" in lower:
                params["instrument"] = "guitar"
            else:
                params["instrument"] = "other"
        wave = extract_wave(prompt)
        if wave:
            params["wave"] = wave
        params["groove"] = extract_groove(prompt)
        m_bpm = re.search(r"(\d{2,3})\s*bpm", normalize_prompt(prompt))
        if m_bpm:
            params["target_bpm"] = float(m_bpm.group(1))
        # selective drum pieces ("add only snare", "add a kick drum")
        if params.get("instrument") == "drums":
            parts = extract_drum_parts(prompt)
            if parts:
                params["drum_parts"] = parts
        # combined request from the other direction: clarify the voice first
        # (reachable via the LLM path; the regex classifier already prefers
        # ENHANCE_VOCALS when enhance keywords are present)
        if _mentions_noise(prompt):
            params["also_enhance"] = True
            params.update(voice_flags(prompt))

    if intent == Intent.STYLE:
        style = extract_style(prompt)
        if style:
            params["style"] = style
        params["groove"] = extract_groove(prompt)

    if intent == Intent.ENHANCE_VOCALS:
        lower = normalize_prompt(prompt)
        params["denoise"] = any(k in lower for k in ["noise", "hiss", "disturbance", "denoise", "clean", "audible", "clear", "hear", "crisp", "muffl", "horn", "honk", "drill", "siren", "traffic", "construction"])
        params["clarity"] = True
        params.update(voice_flags(prompt))
        # Combined request ("add drums + make the voice clear"): voice first,
        # then layer the instrument quietly so the voice stays on top.
        # NB: voice words ("voice"/"vocal") name the enhance target, not the
        # thing to add — so skip them when picking the added instrument.
        if any(w in lower for w in ["add ", "generate", "create", "insert", "layer", "synthesize"]):
            mentioned = extract_instruments(prompt)
            add_inst = next((i for i in mentioned if i not in ("vocals", "choir")), None)
            if add_inst is None:
                single = extract_instrument(prompt)
                add_inst = single if single not in ("vocals", None) else None
            if add_inst and add_inst != "vocals":
                params["add_instrument"] = add_inst
                params["add_groove"] = extract_groove(prompt)
                if add_inst == "drums":
                    parts = extract_drum_parts(prompt)
                    if parts:
                        params["drum_parts"] = parts
                wave = extract_wave(prompt)
                if wave:
                    params["add_wave"] = wave
                m_bpm = re.search(r"(\d{2,3})\s*bpm", lower)
                if m_bpm:
                    params["add_target_bpm"] = float(m_bpm.group(1))

    if intent == Intent.COMBINE:
        params["instruments"] = extract_instruments(prompt) or ["drums", "bass"]
        # keep only generatable layers (drop vocals etc. that can't be synthesized)
        generatable = set(INSTRUMENT_CATALOG.keys()) - {"vocals"}
        params["instruments"] = [i for i in params["instruments"] if i in generatable] or ["drums", "bass"]
        wave = extract_wave(prompt)
        if wave:
            params["wave"] = wave
        params["groove"] = extract_groove(prompt)
        m_bpm = re.search(r"(\d{2,3})\s*bpm", normalize_prompt(prompt))
        if m_bpm:
            params["target_bpm"] = float(m_bpm.group(1))
        # selective drum piece inside a combo ("add snare and bass")
        if params["instruments"] == ["drums"]:
            parts = extract_drum_parts(prompt)
            if parts:
                params["drum_parts"] = parts
        # voice-clarity half of the combo ("...and clean up the voice"):
        # clarify first, then layer (voice-first chaining in execute_plan)
        if _mentions_noise(prompt):
            params["also_enhance"] = True
            params.update(voice_flags(prompt))
            params["denoise"] = True
            params["clarity"] = True

    if intent == Intent.MIX:
        gains = extract_mix_gains(prompt)
        # Mix Lab sliders send explicit JSON-ish "vocals -3dB drums +6dB" — trust it.
        # Fallback: prioritize the named instrument, dip the rest slightly.
        if not gains and instrument:
            gains = {_mix_stem_of(instrument): 6.0}
        params["gains_db"] = gains or {"drums": 6.0, "vocals": -3.0}
        params["groove"] = extract_groove(prompt)

    if intent == Intent.MIX_STEM:
        # stem file is supplied via API (stem_path); prompt may carry mix level
        m = re.search(r"(\d{1,3})\s*%", prompt)
        if m:
            params["stem_level"] = min(100, max(5, int(m.group(1)))) / 100.0
        if "quiet" in normalize_prompt(prompt) or "background" in normalize_prompt(prompt):
            params.setdefault("stem_level", 0.35)
        params["groove"] = extract_groove(prompt)

    if intent == Intent.BOOST:
        params["target"] = extract_instrument(prompt) or "other"

    return PromptPlan(intent=intent, params=params, raw_prompt=prompt)


def plan_from_prompt(prompt: str) -> PromptPlan:
    """LLM-first prompt parsing with a deterministic regex fallback.

    When the environment enables it (``USE_LLM=1``), a configured LLM parses
    the prompt into a structured plan. Otherwise (or on failure) the regex
    engine is used so the pipeline keeps working offline.
    """
    if os.environ.get("USE_LLM") == "1":
        from server.ml.llm.prompt_llm import llm_plan_from_prompt

        plan = llm_plan_from_prompt(prompt)
        if plan is not None:
            return plan
    return regex_plan_from_prompt(prompt)
