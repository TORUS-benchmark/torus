"""Resolve a model's reply to one of the lettered options.

A model is shown the options as letters (A, B, ...) and should reply with a single letter. Real
models rarely stop there, so the reply is read in this order, and the first rule that fires wins:

  1. a bare letter                      "C", "c", "(C)", "C."
  2. exactly one option's text          "Bells ring twice."
  3. a leading letter, then more text   "E. So, what do you think?", "C) Mid-distance ...", "A because ..."
  4. an answer marker, then the choice  "answer: C", "the answer is B", "Answer: Bells ring twice"
  5. a bare index                       "2" (1-based position in the presented order)
  6. exactly one option's text inside a longer or truncated reply

Two traps shape the rules. Option texts can themselves begin with "A " or "E " ("A plucked string
...", "E minor chord ..."), so a letter only counts when it is set off by punctuation, a line break,
or a word like "because", and option TEXT is always tried before a letter that follows a marker.
And a reply that matches several options (a truncated reply that is a prefix of two of them) is
ambiguous: it resolves to nothing rather than to whichever option happens to come first.

Returns (letter, how) with how in {letter, text, index, invalid}. An unresolved reply is scored as
wrong by the caller, never dropped.
"""
import re

# tokens some models leave around a reply: "</s>", "<|im_end|>", "<eos>"
_SPECIAL = re.compile(r"</s>|<\|[^<>|]{1,30}\|>|<(?:eos|pad|bos|s)>", re.I)
# what may follow a letter for it to be a choice and not the first word of a sentence
_AFTER_UPPER = (r"(?=\s*(?:[.):,;\]]|$|\n)"
                r"|\s+(?:because|since|as|so|is\s+(?:the\s+)?(?:correct|best|right))\b)")
_AFTER_LOWER = r"(?=\s*(?:[.):\]]|$|\n))"
_OPEN = r"[\s(\[*\"'`]*"
_MARKER = r"\b(?:answer|option|choice)\b\s*(?:is\b)?\s*[:=\-]?"


def _norm(text):
    """Lowercase, collapse whitespace, drop a trailing period: the surface option texts compare on."""
    return re.sub(r"\s+", " ", (text or "").strip().lower().rstrip("."))


def _letter_at_start(text, letters):
    """The option letter that `text` starts with, if it is set off as a choice; else None."""
    upper = "".join(letters)
    m = re.match(_OPEN + "([" + upper + "])" + _AFTER_UPPER, text)
    if not m:
        m = re.match(_OPEN + "([" + upper.lower() + "])" + _AFTER_LOWER, text)
    return m.group(1).upper() if m else None


def _unique_text(text, lettered, min_partial=12):
    """The one option whose text `text` states: the option text appears inside `text`, or `text`
    (long enough to mean something) is a piece of the option text. None when zero or several match."""
    t = _norm(text)
    if not t:
        return None
    hits = [L for L, x in lettered
            if _norm(x) and (_norm(x) in t or (len(t) > min_partial and t in _norm(x)))]
    return hits[0] if len(hits) == 1 else None


def resolve(reply, lettered):
    """lettered = [(letter, option_text), ...] as presented to the model."""
    letters = [L for L, _ in lettered]
    s = _SPECIAL.sub(" ", reply or "").strip()
    if not s:
        return None, "invalid"
    core = s.strip(" ()[].:#*\"'`").strip()

    # 1. the reply IS a single option letter
    if len(core) == 1 and core.upper() in letters:
        return core.upper(), "letter"
    # 2. the reply is exactly an option's text
    exact = [L for L, x in lettered if _norm(s) == _norm(x)]
    if len(exact) == 1:
        return exact[0], "text"
    # 3. the reply leads with an option letter, then keeps talking
    lead = _letter_at_start(s, letters)
    if lead:
        return lead, "letter"
    # 4. an answer marker: what directly follows it is the choice. Option text is tried first, so
    #    "Answer: A plucked string ..." is the option that says so, not the letter A.
    not_a = "".join(L for L in letters if L != "A")
    for m in re.finditer(_MARKER, s, re.I):
        tail = s[m.end():].strip(" \"'`*")
        by_text = _unique_text(tail, lettered)
        if by_text:
            return by_text, "text"
        by_letter = _letter_at_start(tail, letters)
        if not by_letter and not_a:            # "option D because", "option B and not C"
            m2 = re.match(_OPEN + "([" + not_a + r"])(?![A-Za-z])", tail)
            by_letter = m2.group(1) if m2 else None
        if by_letter:
            return by_letter, "letter"
    # 5. a bare index into the presented order (1-based, or 0 for the first)
    m = re.fullmatch(r"#?(\d+)", core)
    if m:
        i = int(m.group(1))
        for cand in (i - 1, i):
            if 0 <= cand < len(lettered):
                return lettered[cand][0], "index"
    # 6. exactly one option's text inside a longer reply, or a truncated piece of exactly one
    by_text = _unique_text(s, lettered)
    if by_text:
        return by_text, "text"
    return None, "invalid"
