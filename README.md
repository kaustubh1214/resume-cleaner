# Resume Cleaner (Anonymiser)

Upload a resume PDF and get back an anonymised copy where the candidate's
identity is redacted, so you can share it with clients without exposing who the
person is or how to contact them directly.

## What it hides

| Item | What happens |
|------|--------------|
| First name | shown in full |
| Middle name(s) | hidden under a white patch |
| Surname | only the **first letter** is kept, the rest is hidden |
| Email address | removed |
| Phone number | removed (10–13 digit numbers; year ranges like 2019–2023 are kept) |
| LinkedIn / GitHub / portfolio / any URL | removed |

Skill mentions such as **"GitHub Actions"** are deliberately kept — only real
profile links and handles are removed.

The hidden text is **physically deleted** from the PDF using real redaction
(`apply_redactions`), so it cannot be copy-pasted or extracted back out — it is
not merely covered with a white box.

## Setup (one time)

```powershell
cd D:\birthday\resume-cleaner-bot
pip install -r requirements.txt
```

The Hugging Face API key (used to confirm the candidate name with an NER model)
is stored in `.env`:

```
HF_API_KEY='hf_...'
```

If the HF service is unreachable, the bot falls back to the largest heading on
page 1 (the resume title), so it still works offline.

## Run the UI

```powershell
cd D:\birthday\resume-cleaner-bot
python app.py
```

Open **http://127.0.0.1:5001**, drop a PDF, click **Clean Resume**, review the
summary (what name was detected, what was removed, a "verified clean" check),
then **Download cleaned PDF**.

Uploaded originals are deleted right after processing; cleaned files are written
to the `cleaned/` folder.

## Command line (optional)

```powershell
python cleaner.py input.pdf output.pdf
```

## How name detection works

1. Take the largest-font heading on page 1 (this is the visible name on almost
   every resume).
2. Confirm it is a person with the Hugging Face `dslim/bert-base-NER` model.
3. Split into first / middle / last and redact at the **character level**, so
   only the intended letters are hidden and the layout stays intact.
