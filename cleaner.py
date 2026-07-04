"""
Resume anonymiser.

Takes a resume PDF and produces a cleaned copy where the candidate's identity
is redacted:

  * First name        -> shown in full
  * Middle name(s)    -> hidden under a white patch
  * Surname           -> only the first letter is shown, the rest is hidden
  * Email / phone     -> removed
  * Any URL / social  -> removed (LinkedIn, GitHub profile, portfolio, etc.)

Redactions are applied with PyMuPDF's real redaction (apply_redactions), so the
hidden text is physically deleted from the file - it cannot be copy-pasted or
extracted back out, it is not just visually covered.

The candidate name is detected with the largest-font heading on page 1 and
confirmed with a Hugging Face NER model (key in .env). Skill mentions such as
"GitHub Actions" are deliberately kept - only real profile links are removed.
"""

import os
import re

import fitz  # PyMuPDF
import requests
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

HF_KEY = os.getenv("HF_API_KEY", "").strip("'\" ")
HF_NER_URL = "https://router.huggingface.co/hf-inference/models/dslim/bert-base-NER"

WHITE = (1, 1, 1)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s|,]+", re.I)
# bare social / profile domains without a scheme, e.g. linkedin.com/in/x, github.com/x
BARE_SOCIAL_RE = re.compile(
    r"\b(?:[A-Za-z0-9.\-]+\.)?(?:linkedin\.com|github\.com|gitlab\.com|behance\.net|"
    r"medium\.com|twitter\.com|x\.com|stackoverflow\.com|dribbble\.com|kaggle\.com|"
    r"leetcode\.com|hackerrank\.com)/[^\s|,]+", re.I)
# candidate phone runs: a group of digits/separators; validated by digit count afterwards
PHONE_CAND_RE = re.compile(r"\+?\d[\d\s().\-]{7,}\d")


# --------------------------------------------------------------------------- name
def _largest_heading(page):
    """Return the text of the largest-font span on the page (the resume title)."""
    best_size, best_text = 0, ""
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for span in line["spans"]:
                txt = span["text"].strip()
                if txt and span["size"] > best_size and len(txt) <= 60:
                    best_size, best_text = span["size"], txt
    return best_text


def _hf_person(text):
    """Ask the HF NER model for a PERSON entity in `text`. Returns name or ''."""
    if not HF_KEY:
        return ""
    try:
        r = requests.post(
            HF_NER_URL,
            headers={"Authorization": f"Bearer {HF_KEY}"},
            json={"inputs": text[:400], "options": {"wait_for_model": True}},
            timeout=45,
        )
        if r.status_code == 200:
            ents = r.json()
            people = [e for e in ents if e.get("entity_group") == "PER"]
            if people:
                return max(people, key=lambda e: e.get("score", 0))["word"].strip()
    except requests.RequestException:
        pass
    return ""


def detect_name(doc):
    """
    Decide the candidate's full name. Uses the largest heading on page 1 and,
    when possible, confirms/refines it with the HF NER model.
    """
    heading = _largest_heading(doc[0])
    hf = _hf_person(heading) or _hf_person(doc[0].get_text()[:400])
    # Prefer the heading if HF agrees it is (part of) a person; else fall back to HF.
    if heading and (not hf or hf.split()[0].lower() in heading.lower()):
        return heading, hf
    return (hf or heading), hf


def _hide_flags(name):
    """
    For each non-space character of `name`, decide whether to hide it.
    first name -> keep, middle -> hide, surname -> keep only first letter.
    Returns a list of booleans aligned to the non-space characters, in order.
    """
    parts = [p for p in name.split() if p]
    flags = []
    for i, tok in enumerate(parts):
        is_first = i == 0
        is_last = i == len(parts) - 1
        for j, _ in enumerate(tok):
            if is_first:
                flags.append(False)
            elif is_last:
                flags.append(j >= 1)          # keep first letter of surname only
            else:
                flags.append(True)            # middle name fully hidden
    return flags


def _redact_name(doc, name):
    """Add char-level white redactions that hide the middle name + surname tail."""
    flags = _hide_flags(name)
    if not any(flags):
        return 0                              # nothing to hide (e.g. single token)
    hidden = 0
    for page in doc:
        for rect in page.search_for(name, quads=False):
            # collect the glyphs sitting inside this occurrence, left to right
            chars = []
            for b in page.get_text("rawdict")["blocks"]:
                for line in b.get("lines", []):
                    for span in line["spans"]:
                        for ch in span["chars"]:
                            cx = (ch["bbox"][0] + ch["bbox"][2]) / 2
                            cy = (ch["bbox"][1] + ch["bbox"][3]) / 2
                            if rect.x0 - 1 <= cx <= rect.x1 + 1 and rect.y0 - 1 <= cy <= rect.y1 + 1:
                                if ch["c"].strip():
                                    chars.append(ch)
            chars.sort(key=lambda c: c["bbox"][0])
            if len(chars) != len(flags):
                continue                      # alignment mismatch -> skip this hit
            for ch, hide in zip(chars, flags):
                if hide:
                    page.add_redact_annot(fitz.Rect(ch["bbox"]), fill=WHITE)
                    hidden += 1
    return hidden


# ------------------------------------------------------------------- contact info
def _valid_phone(cand):
    digits = re.sub(r"\D", "", cand)
    return 10 <= len(digits) <= 13


def _collect_contacts(doc):
    """Return the set of literal strings to redact for contact/social info."""
    text = "".join(p.get_text() for p in doc)
    targets = set()
    targets.update(EMAIL_RE.findall(text))
    targets.update(m.rstrip(".,);|") for m in URL_RE.findall(text))
    targets.update(m.rstrip(".,);|") for m in BARE_SOCIAL_RE.findall(text))
    for cand in PHONE_CAND_RE.findall(text):
        if _valid_phone(cand):
            targets.add(cand.strip())
    return {t for t in targets if t}


def _redact_contacts(doc, targets):
    count = 0
    for page in doc:
        for t in targets:
            for rect in page.search_for(t, quads=False):
                page.add_redact_annot(rect, fill=WHITE)
                count += 1
    return count


# --------------------------------------------------------------------------- main
def clean_resume(in_path, out_path, log=print):
    doc = fitz.open(in_path)

    name, hf = detect_name(doc)
    log(f"Detected name: '{name}'" + (f"  (HF confirmed: '{hf}')" if hf else "  (HF unavailable)"))
    parts = name.split()
    if len(parts) >= 2:
        shown = parts[0] + " " + parts[-1][0] + "."
        log(f"Will show as: '{shown}'  (middle + surname tail hidden)")

    n_name = _redact_name(doc, name)

    contacts = _collect_contacts(doc)
    if contacts:
        log("Removing contact/social info: " + ", ".join(sorted(contacts)))
    else:
        log("No email/phone/URL found.")
    n_contact = _redact_contacts(doc, contacts)

    for page in doc:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE)

    doc.save(out_path, garbage=4, deflate=True)
    doc.close()

    # verify nothing leaked
    check = fitz.open(out_path)
    leftover = "".join(p.get_text() for p in check)
    check.close()
    leaks = []
    if EMAIL_RE.search(leftover):
        leaks.append("email")
    if URL_RE.search(leftover) or BARE_SOCIAL_RE.search(leftover):
        leaks.append("url/social")
    if any(_valid_phone(c) for c in PHONE_CAND_RE.findall(leftover)):
        leaks.append("phone")

    summary = {
        "name": name,
        "shown_as": (parts[0] + " " + parts[-1][0] + ".") if len(parts) >= 2 else name,
        "name_chars_hidden": n_name,
        "contacts_removed": sorted(contacts),
        "contact_redactions": n_contact,
        "leaks": leaks,
    }
    if leaks:
        log("WARNING: possible leftover " + ", ".join(leaks))
    else:
        log("Verified clean: no email, phone, URL or social handle remains.")
    return summary


if __name__ == "__main__":
    import sys
    src, dst = sys.argv[1], sys.argv[2]
    clean_resume(src, dst)
