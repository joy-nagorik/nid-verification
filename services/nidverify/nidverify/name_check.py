"""Does a Bangla name sound like its English spelling? An NID prints the holder's name in both scripts.

Both names are reduced to a coarse skeleton of consonant classes (ক and খ are one class, as are চ ছ শ ষ স, and so
on), with the vowels kept only as marks between them. Equal skeletons: "match". A different consonant: "mismatch",
which an OCR error in the Bangla name usually causes, since the English capitals are read far more reliably. The
same consonants but a vowel that the English spelling cannot have: "vowel".

The check is deliberately loose, so that the many legitimate spellings pass (Mohammad / মোঃ, Hossain / হোসেন,
Joynal / জয়নাল). It therefore cannot see a wrong ি for ী, a lost া, or letters swapped inside one class. Use it
to flag a name for a person to check or to choose between two readings; never to rewrite a name.
"""

from __future__ import annotations

import re
import unicodedata

NUKTA, HASANTA = "\u09bc", "\u09cd"

# ---- Bangla consonant -> class
BN_CONS = {
    "ক": "K", "খ": "K", "গ": "G", "ঘ": "G", "ঙ": "N",
    "চ": "S", "ছ": "S", "জ": "J", "ঝ": "J", "ঞ": "N",
    "ট": "T", "ঠ": "T", "ড": "D", "ঢ": "D", "ণ": "N",
    "ত": "T", "থ": "T", "দ": "D", "ধ": "D", "ন": "N",
    "প": "P", "ফ": "F", "ব": "B", "ভ": "B", "ম": "M",
    "য": "J", "র": "R", "ল": "L", "শ": "S", "ষ": "S", "স": "S",
    "হ": "", "ৎ": "T",
}
BN_I = set("িীইঈ")                 # needs an English I/E/Y
BN_FRONT = BN_I | set("েএৈঐ")      # satisfies an English I/Y  (+ য়, ্য, ৃ added in code as "y")
BN_U = set("ুূউঊ")                 # needs an English U/O/W
BN_VOWELS = set("অআইঈউঊএঐওঔািীুূেৈোৌ\u09d7")
KEEP_BA_AFTER = set("মবরল")        # ম্ব ব্ব র্ব ল্ব: the ব is pronounced

EN_MULTI = [  # longest first
    ("KSH", "K"), ("KKH", "K"), ("CHH", "S"), ("NGH", "NG"),
    ("CH", "S"), ("SH", "S"), ("KH", "K"), ("GH", "G"), ("TH", "T"), ("DH", "D"), ("PH", "F"),
    ("BH", "B"), ("JH", "J"), ("ZH", "J"), ("RH", "R"), ("CK", "K"), ("NG", "N"),
]
EN_SINGLE = {"B": "B", "D": "D", "F": "F", "G": "G", "J": "J", "K": "K", "L": "L", "M": "M", "N": "N",
             "P": "P", "Q": "K", "R": "R", "S": "S", "T": "T", "V": "B", "X": "K", "Z": "J"}

# ---- whole-token equivalences (looked up after punctuation is removed)
ATOMS_EN = {
    "#MD": "MD MOHD MUHD MOHAMMAD MOHAMMED MUHAMMAD MUHAMMED MOHAMMOD MOHAMAD MOHAMED MUHAMMOD MAHAMMAD MOHAMMUD",
    "#MST": "MST MOST MOSA MOSS MSS MOSAMMAT MOSAMMOT MOSAMMAD MOSAMMOD MOSSAMMAT MUSAMMAT MOSAMAT MOSAMMET MOSAMMATH MOSAMMOTH",
    "#MIA": "MIA MIAH MEAH MEA MIYA MIYAH MIAN MIHA",
    "#BHUIYAN": "BHUIYAN BHUYAN BHUIYA BHUIAN BHUYIAN BHUYA BHOOIYAN BHUIYAH VUIYAN BHUNIYA",
    "#DR": "DR DOCTOR",
}
ATOMS_BN = {
    "#MD": "মোঃ মো মুঃ মোহাঃ মুহাঃ মোহাম্মদ মুহাম্মদ মোহাম্মাদ মুহাম্মাদ মোহম্মদ মুহম্মদ মহম্মদ মোহাম্মেদ মোহাম্মদঃ",
    "#MST": "মোছাঃ মোসাঃ মোছা মোসা মোছাম্মৎ মোসাম্মৎ মোছাম্মত মোসাম্মত মোছাম্মদ মোসাম্মদ মোসাম্মাৎ মোছাম্মাৎ মুসাম্মৎ মোসাম্মাত মোছাঃম্মৎ মোচ্ছাঃ",
    "#MIA": "মিয়া মিঞা মিয়াঁ মিঁয়া মিয়াহ মিঞাঁ",
    "#BHUIYAN": "ভূঁইয়া ভূইয়া ভুঁইয়া ভুইয়া ভূঞা ভূঁঞা ভূঁইয়াঁ ভূঁঞাঁ ভূইঁয়া ভুঞা",
    "#DR": "ডাঃ ডা ডাক্তার",
}
LETTER_NAMES = {  # Bangla spelling of a Latin initial
    "এ": "A", "বি": "B", "সি": "C", "ডি": "D", "ই": "E", "এফ": "F", "জি": "G", "এইচ": "H", "আই": "I", "জে": "J",
    "কে": "K", "এল": "L", "এম": "M", "এন": "N", "ও": "O", "পি": "P", "কিউ": "Q", "আর": "R", "এস": "S", "টি": "T",
    "ইউ": "U", "ভি": "V", "ডব্লিউ": "W", "ডাব্লিউ": "W", "এক্স": "X", "ওয়াই": "Y", "জেড": "Z",
}
ABD = ("A", "ABD", "ABDUL", "ABDUR", "ABDUS", "ABDUZ", "ABDUT", "ABDUN", "ABDUSH", "ABU", "ABUL")

def nfc(s): return unicodedata.normalize("NFC", s)
_A_EN = {w: k for k, ws in ATOMS_EN.items() for w in ws.split()}
_A_BN = {nfc(w): k for k, ws in ATOMS_BN.items() for w in ws.split()}
_LETTERS = {nfc(k): v for k, v in LETTER_NAMES.items()}

_EN_SPLIT = re.compile(r"[^A-Z']+")
_BN_SPLIT = re.compile("[^\u0980-\u09ff\u200c\u200d]+")
_VISARGA_COLON = re.compile("(?<=[\u0980-\u09ff])\\s*[:：]")

def en_tokens(name: str) -> list[str]:
    return [t.replace("'", "") for t in _EN_SPLIT.split(name.upper()) if t.replace("'", "")]

def bn_tokens(name: str) -> list[str]:
    text = _VISARGA_COLON.sub("\u0983", nfc(name)).replace("\u200c", "").replace("\u200d", "")
    return [t for t in _BN_SPLIT.split(text) if t]

def en_scan(word: str):
    """[(class, vowels-before)], trailing vowels. Vowel marks: i (I, Y), e (E), u (U, O, W), a (A)."""
    out, pending, i = [], set(), 0
    while i < len(word):
        for graph, code in EN_MULTI:
            if word.startswith(graph, i):
                for c in code:
                    out.append((c, pending)); pending = set()
                i += len(graph); break
        else:
            c = word[i]; i += 1
            if c in "IY": pending.add("i")
            elif c == "E": pending.add("e")
            elif c in "UOW": pending.add("u")
            elif c == "A": pending.add("a")
            elif c == "H": pass
            elif c == "C":
                out.append(("S" if word[i:i + 1] in ("E", "I", "Y") else "K", pending)); pending = set()
            elif c in EN_SINGLE:
                out.append((EN_SINGLE[c], pending)); pending = set()
    return out, pending

def bn_scan(word: str):
    """Same shape. Vowel marks: i (ি ী ই ঈ), y (other front: ে এ ৈ ঐ য় ্য ৃ), u (ু ূ উ ঊ), o (ো ও ৌ ঔ), a."""
    out, pending = [], set()
    chars, i, prev_cons, joined = list(word), 0, None, False
    while i < len(chars):
        c = chars[i]; nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if c == HASANTA:
            joined = True; i += 1; continue
        if c in BN_CONS:
            was_joined, joined = joined, False
            if nxt == NUKTA:
                i += 1
                if c == "য":                       # য়: a glide
                    pending.add("y"); i += 1; prev_cons = None; continue
                code = "R" if c in "ডঢ" else BN_CONS[c]
            elif c == "য" and was_joined:          # য-ফলা
                pending.add("y"); i += 1; continue
            elif c == "ব" and was_joined and prev_cons not in KEEP_BA_AFTER:   # silent ব-ফলা
                i += 1; continue
            elif c == "ক" and chars[i + 1:i + 3] == [HASANTA, "ষ"]:
                code = "K"; i += 2
            elif c == "জ" and chars[i + 1:i + 3] == [HASANTA, "ঞ"]:
                code = "G"; i += 2
            elif c == "ঙ":
                code = "N"
                if chars[i + 1:i + 3] == [HASANTA, "গ"]: i += 2
            else:
                code = BN_CONS[c]
            if code:
                out.append((code, pending)); pending = set()
            prev_cons = c; i += 1; continue
        joined = False
        if c == "\u0982":                           # ং
            out.append(("N", pending)); pending = set()
            if nxt == "গ": i += 1
        elif c in "ঋৃ":
            out.append(("R", pending)); pending = {"y"}
        elif c in BN_I: pending.add("i")
        elif c in BN_FRONT: pending.add("y")
        elif c in BN_U: pending.add("u")
        elif c in "োওৌঔ": pending.add("o")
        elif c in BN_VOWELS: pending.add("a")
        i += 1
    return out, pending

def _symbols(tokens, scan, atoms, bangla: bool):
    """One list of symbols for the whole name, and the vowel marks before each symbol and after the last."""
    syms, slots, carry, skip = [], [], set(), False
    def push(sym, vowels, unchecked=False):
        nonlocal carry
        if syms and sym == syms[-1] and not sym.startswith(("#", "@")):
            carry |= vowels                         # doubled consonant: its vowels go to the next slot
            return
        slots.append(None if unchecked else carry | vowels); syms.append(sym); carry = set()
    for tok in tokens:
        if tok in atoms:
            push(atoms[tok], set(), True); skip = True; carry = set(); continue
        if bangla and tok in _LETTERS:
            push("@" + _LETTERS[tok], set(), True); skip = True; carry = set(); continue
        if not bangla and len(tok) == 1:
            push("@" + tok, set(), True); skip = True; carry = set(); continue
        seq, tail = scan(tok)
        for n, (code, vowels) in enumerate(seq):
            push(code, vowels, unchecked=skip and n == 0); skip = False
        carry |= tail
    slots.append(None if skip else carry)
    return syms, slots

def _expand_initials(en: list[str], bn_syms: list[str]) -> list[str]:
    """"SM" / "AKM" written as one English token when the Bangla side spells the letters out."""
    want = "".join(s[1:] for s in bn_syms if s.startswith("@"))
    out = []
    for tok in en:
        if 2 <= len(tok) <= 4 and tok not in _A_EN and want and tok in want:
            out.extend(tok)
        else:
            out.append(tok)
    return out

def distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        prev = row
    return prev[len(b)]

def cross_check(name_en: str, name_bn: str) -> tuple[str, str]:
    """("match" | "vowel" | "mismatch" | "skip", detail)."""
    bn = bn_tokens(name_bn)
    if not bn or not en_tokens(name_en): return "skip", "a name is missing"
    en = en_tokens(name_en)
    # আঃ stands for Abdul / Abdur / Abdus, printed in English in full or as "A."
    for n, tok in enumerate(bn):
        if tok == "আ\u0983":
            hit = next((m for m, e in enumerate(en) if e == "A" or e.startswith("ABD")), None)
            if hit is None: return "mismatch", "Bangla has আঃ, English has no A. / Abdul"
            en[hit], bn[n] = "#ABD", "#ABD"
    unknown = [t for t in bn if t.endswith("\u0983") and t not in _A_BN]
    if unknown: return "skip", "abbreviation not in the table: " + " ".join(unknown)
    b_syms, b_slots = _symbols(bn, bn_scan, {**_A_BN, "#ABD": "#ABD"}, True)
    en = _expand_initials(en, b_syms)
    e_syms, e_slots = _symbols(en, en_scan, {**_A_EN, "#ABD": "#ABD"}, False)

    if e_syms == b_syms:
        for k, (e, b) in enumerate(zip(e_slots, b_slots)):
            if e is None or b is None: continue
            where = f"before {e_syms[k]}" if k < len(e_syms) else "at the end"
            if "i" in b and not (e & {"i", "e"}): return "vowel", f"Bangla has i-kar {where}, English has no I/E/Y"
            if "u" in b and "u" not in e: return "vowel", f"Bangla has u-kar {where}, English has no U/O/W"
            if "i" in e and not (b & {"i", "y"}): return "vowel", f"English has I/Y {where}, Bangla has no front vowel"
        return "match", "".join(e_syms)
    d = distance(e_syms, b_syms)
    return "mismatch", f"EN {'-'.join(e_syms)} / BN {'-'.join(b_syms)} (distance {d})"
