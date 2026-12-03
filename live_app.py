"""
Web UI for analyzing a live YouTube basketball stream in real time.

    python live_app.py
    # then open http://127.0.0.1:8000, paste a YouTube link and press Start

Stats for each run are recorded under output_live/<date-time>/. Dev mode runs one model
at a time to check what it detects and how fast; its runs go to output_live/_dev/<date-time>/.
Videos picked in the browser are stored once under output_live/_uploads/ and reused after that.
"""

import argparse
import glob
import os
import shutil
import threading
import time

from contextlib import suppress
from datetime import datetime

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import ClientDisconnected
from werkzeug.utils import secure_filename

from live import LiveAnalyzer, LiveSession, BatchSession, ModelTestSession, TEST_MODELS
from configs import LIVE_OUTPUT_PATH

ROOT = os.path.dirname(os.path.abspath(__file__))
DEV_OUTPUT_PATH = os.path.join(LIVE_OUTPUT_PATH, "_dev")
UPLOADS_PATH = os.path.join(LIVE_OUTPUT_PATH, "_uploads")
UPLOAD_CHUNK_BYTES = 1024 * 1024
UPLOAD_SPARE_BYTES = 200_000_000            # Free space left for recordings and the system
DOWNLOADS = {"events.csv", "timeline.csv", "summary.json", "frames.csv"}
# Empty: teams are found automatically from the jerseys
DEFAULT_TEAM_NAMES = {1: "", 2: ""}
DEFAULT_CONFIDENCE = 0.5    # What the live analysis uses

app = Flask(__name__)

analyzer = None
analyzer_error = None
analyzer_ready = threading.Event()

session = None
session_lock = threading.Lock()


def load_analyzer(device, fast):
    """Load the models once in the background so the first Start is quicker."""
    global analyzer, analyzer_error
    try:
        analyzer = LiveAnalyzer(device, fast=fast)
    except Exception as e:
        analyzer_error = e
    finally:
        analyzer_ready.set()


def get_analyzer():
    analyzer_ready.wait()
    if analyzer is None:
        raise RuntimeError(f"Could not load models: {analyzer_error}")
    return analyzer


def models_status():
    if not analyzer_ready.is_set():
        return "loading"
    return "ready" if analyzer is not None else f"error: {analyzer_error}"


@app.get("/")
def index():
    return send_file(os.path.join(ROOT, "live", "web", "index.html"))


def upload_request():
    """The name and size of a video picked in the browser, sent as query parameters."""
    name = secure_filename(request.args.get("name") or "") or "video.mp4"
    try:
        size = int(request.args.get("size", ""))
    except ValueError:
        size = -1
    return name, size


def find_upload(name, size):
    """An earlier upload of the same video (same name and size), so it's only stored once."""
    matches = [path for path in glob.glob(os.path.join(UPLOADS_PATH, "*", name)) if os.path.getsize(path) == size]
    return max(matches, key=os.path.getmtime) if matches else None


def space_problem(size):
    """Why a video of `size` bytes can't be stored, or None if there's room."""
    os.makedirs(UPLOADS_PATH, exist_ok=True)
    free = shutil.disk_usage(UPLOADS_PATH).free
    if free >= size + UPLOAD_SPARE_BYTES:
        return None
    return (f"Not enough disk space: this video needs {format_size(size)}, plus {format_size(UPLOAD_SPARE_BYTES)} "
            f"kept free, and {format_size(free)} is free. Delete old copies in {os.path.abspath(UPLOADS_PATH)}, "
            "or paste the video's path instead.")


def format_size(size):
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


@app.get("/api/upload")
def check_upload():
    """Before uploading: the path of an earlier copy to reuse, or an error if there's no room for it."""
    name, size = upload_request()
    existing = find_upload(name, size)
    if existing:
        return jsonify(path=existing)
    problem = space_problem(size)
    if problem:
        return jsonify(error=problem), 507
    return jsonify(path=None)


@app.post("/api/upload")
def upload():
    """
    Store a video picked in the browser under output_live/_uploads/<date-time>/ and return its path.

    The file is the raw request body, written straight to disk: a multipart form would be
    spooled to a temporary file first and need twice the space.
    """
    name, size = upload_request()
    if size < 0:
        return jsonify(error="The upload is missing the video's size."), 400
    existing = find_upload(name, size)
    if existing:
        return jsonify(path=existing)
    problem = space_problem(size)
    if problem:
        return jsonify(error=problem), 507

    folder = os.path.join(UPLOADS_PATH, datetime.now().strftime("%Y%m%d-%H%M%S"))
    path = os.path.join(folder, name)
    try:
        os.makedirs(folder, exist_ok=True)
        received = 0
        with open(path + ".part", "wb") as f:
            while chunk := request.stream.read(UPLOAD_CHUNK_BYTES):
                f.write(chunk)
                received += len(chunk)
        if received != size:
            raise OSError(f"only {received:,} of {size:,} bytes arrived")
        os.replace(path + ".part", path)
    except (OSError, ClientDisconnected) as e:
        # Don't leave a half-written copy filling up the disk
        with suppress(OSError):
            os.remove(path + ".part")
        with suppress(OSError):
            os.rmdir(folder)    # Only if nothing else is in it
        return jsonify(error=f"Could not save the video: {getattr(e, 'strerror', None) or e}"), 507
    return jsonify(path=path)


@app.post("/api/start")
def start():
    global session
    body = request.get_json(silent=True) or {}
    url = (body.get("url") or "").strip()
    if not url:
        return jsonify(error="Paste a YouTube link or choose a video file first."), 400
    team_names = {team: (body.get(f"team_{team}") or default).strip()
                  for team, default in DEFAULT_TEAM_NAMES.items()}
    dev_mode = body.get("mode") == "dev"
    # No player: every frame of a recorded video, as fast as possible, stats only
    whole_video = not dev_mode and str(body.get("whole_video")).lower() in ("1", "true", "on")
    model_name = body.get("model")
    if dev_mode and model_name not in TEST_MODELS:
        return jsonify(error="Pick a model to test."), 400
    try:
        confidence = min(max(float(body.get("confidence") or DEFAULT_CONFIDENCE), 0.05), 0.95)
    except ValueError:
        return jsonify(error="Confidence must be a number between 0.05 and 0.95."), 400

    with session_lock:
        # The models are shared, so the previous run must be fully stopped first
        if session is not None:
            session.stop()
        if dev_mode:
            all_classes = str(body.get("all_classes")).lower() in ("1", "true", "on")
            session = ModelTestSession(url, team_names, get_analyzer, DEV_OUTPUT_PATH, model_name, confidence, all_classes)
        elif whole_video:
            session = BatchSession(url, team_names, get_analyzer, LIVE_OUTPUT_PATH)
        else:
            session = LiveSession(url, team_names, get_analyzer, LIVE_OUTPUT_PATH)
        session.start()
    return jsonify(ok=True)


@app.post("/api/stop")
def stop():
    if session is not None:
        session.stop(wait=False)
    return jsonify(ok=True)


@app.post("/api/control")
def control():
    """Media controls: {"action": "pause" | "play" | "seek" | "skip" | "speed", "value": seconds or speed}."""
    body = request.get_json(silent=True) or {}
    current = session
    if current is None:
        return jsonify(error="Nothing is playing right now."), 409
    try:
        current.control(body.get("action"), body.get("value"))
    except (TypeError, ValueError) as e:
        return jsonify(error=str(e)), 409
    return jsonify(current_state())


def current_state():
    current = session
    if current is None:
        state = {"status": "idle", "team_names": DEFAULT_TEAM_NAMES}
    else:
        state = current.get_state()
    state["models"] = models_status()
    state["device"] = state.get("device") or (analyzer.device if analyzer is not None else None)
    return state


@app.get("/api/state")
def state():
    return jsonify(current_state())


@app.get("/video_feed")
def video_feed():
    """MJPEG stream of annotated frames, one per analyzed frame."""
    def frames():
        current, version = None, 0
        while True:
            if session is not current:
                current, version = session, 0
            if current is None:
                time.sleep(1)
                continue
            # Times out every few seconds and resends the last frame, which keeps the
            # connection alive and notices when the browser has gone away
            jpeg, version = current.wait_for_frame(version)
            if jpeg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/download/<name>")
def download(name):
    current = session
    if current is None or name not in DOWNLOADS:
        abort(404)
    path = os.path.join(current.output_dir, name)
    if not os.path.exists(path):
        abort(404)
    return send_file(os.path.abspath(path), as_attachment=True,
                     download_name=f"{os.path.basename(current.output_dir)}-{name}")


def main():
    parser = argparse.ArgumentParser(description="Live basketball analysis web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to open it from other devices")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None, help="cuda:0, mps or cpu (default: best available)")
    parser.add_argument("--fast", action="store_true",
                        help="About 2x faster without a GPU: skips the court map, distance and speed")
    args = parser.parse_args()

    # Model and image paths in configs are relative to the project folder
    os.chdir(ROOT)
    threading.Thread(target=load_analyzer, args=(args.device, args.fast), daemon=True).start()

    mode = " (fast mode)" if args.fast else ""
    print(f"\n  Basketball live analysis{mode} running at http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
