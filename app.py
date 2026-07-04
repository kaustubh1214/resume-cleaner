"""Web UI for the resume anonymiser (bulk). Run:  python app.py  then open http://127.0.0.1:5001"""

import io
import os
import uuid
import zipfile

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from cleaner import clean_resume

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "cleaned")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB total for a batch


def _process_one(f, batch):
    """Clean a single uploaded file, return a per-file result dict."""
    safe = secure_filename(f.filename) or "resume.pdf"
    if not safe.lower().endswith(".pdf"):
        return {"file": f.filename, "ok": False, "error": "Not a PDF"}

    token = uuid.uuid4().hex[:6]
    in_path = os.path.join(UPLOAD_DIR, f"{batch}_{token}_{safe}")
    out_name = f"cleaned_{safe}"
    out_stored = f"{batch}_{token}_{out_name}"
    out_path = os.path.join(OUTPUT_DIR, out_stored)
    f.save(in_path)

    logs = []
    try:
        summary = clean_resume(in_path, out_path, log=logs.append)
    except Exception as e:
        return {"file": f.filename, "ok": False, "error": f"{type(e).__name__}: {e}", "logs": logs}
    finally:
        try:
            os.remove(in_path)
        except OSError:
            pass

    return {
        "file": f.filename,
        "ok": True,
        "logs": logs,
        "summary": summary,
        "download": f"/download/{out_stored}",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/clean", methods=["POST"])
def clean():
    files = request.files.getlist("resumes")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"ok": False, "error": "No files uploaded"})

    batch = uuid.uuid4().hex[:8]
    results = [_process_one(f, batch) for f in files]

    ok_count = sum(1 for r in results if r["ok"])
    return jsonify({
        "ok": True,
        "batch": batch,
        "total": len(results),
        "cleaned": ok_count,
        "results": results,
        "zip": f"/download_zip/{batch}" if ok_count else None,
    })


@app.route("/download/<path:fname>")
def download(fname):
    path = os.path.join(OUTPUT_DIR, secure_filename(fname))
    if not os.path.exists(path):
        return "File not found", 404
    # strip the "batch_token_" prefix for a friendly download name
    friendly = fname.split("_", 2)[-1]
    return send_file(path, as_attachment=True, download_name=friendly)


@app.route("/download_zip/<batch>")
def download_zip(batch):
    batch = secure_filename(batch)
    files = [n for n in os.listdir(OUTPUT_DIR) if n.startswith(batch + "_")]
    if not files:
        return "No files for this batch", 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n in files:
            friendly = n.split("_", 2)[-1]
            z.write(os.path.join(OUTPUT_DIR, n), arcname=friendly)
    buf.seek(0)
    return send_file(buf, mimetype="application/zip",
                     as_attachment=True, download_name="cleaned_resumes.zip")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
