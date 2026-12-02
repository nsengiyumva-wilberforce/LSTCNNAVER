"""Local browser for the IEMOCAP utterances used by the audio-visual experiment.

Run from the repo root:

    python -m iemocap_webapp

The sentence wav is the audio. The picture is the speaking actor's half of the
dialog, the same crop as pe_encoder_model_pe_iemocap.py. Excited stays its own
label here; the training script merges it into happy.
"""

import argparse
import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

ROOT = Path("/media/bitwire/SER-datasets/IEMOCAP_full_release")
CACHE = Path(__file__).resolve().parents[1] / "outputs" / "iemocap_web"
PAGE = Path(__file__).with_name("index.html")
UTTERANCE_ID = re.compile(r"^Ses[A-Za-z0-9_]+$")
PROTOCOL = ("neu", "hap", "exc", "sad", "ang")
EMOTION_NAMES = {
    "neu": "neutral",
    "hap": "happy",
    "exc": "excited",
    "sad": "sad",
    "ang": "angry",
    "fru": "frustrated",
    "fea": "fearful",
    "sur": "surprised",
    "dis": "disgust",
    "oth": "other",
    "xxx": "unlabeled",
}

_guard = threading.Lock()
_key_locks = {}


def lock_for(key):
    with _guard:
        if key not in _key_locks:
            _key_locks[key] = threading.Lock()
        return _key_locks[key]


def index_transcripts(session_dir):
    transcripts = {}
    folder = session_dir / "dialog" / "transcriptions"
    if not folder.is_dir():
        return transcripts
    for path in folder.glob("*.txt"):
        if path.name.startswith("._"):
            continue
        for line in path.read_text(errors="replace").splitlines():
            if "]: " not in line:
                continue
            utterance_id = line.split(" ", 1)[0]
            transcripts[utterance_id] = line.split("]: ", 1)[1].strip()
    return transcripts


def collect(root):
    utterances = []
    for session in range(1, 6):
        session_dir = root / f"Session{session}"
        if not session_dir.is_dir():
            continue
        transcripts = index_transcripts(session_dir)
        videos = {}
        eval_paths = [
            path
            for path in sorted((session_dir / "dialog" / "EmoEvaluation").glob("*.txt"))
            if not path.name.startswith("._")
        ]
        for eval_path in eval_paths:
            for line in eval_path.read_text(errors="replace").splitlines():
                if not line.startswith("["):
                    continue
                try:
                    times, rest = line.split("]", 1)
                    start_text, end_text = times[1:].split("-")
                    start, end = float(start_text), float(end_text)
                    fields = rest.split()
                    utterance_id, emotion_name = fields[0], fields[1]
                    bracket = rest[rest.index("[") + 1 : rest.rindex("]")]
                    valence, arousal, dominance = [
                        float(piece) for piece in bracket.split(",")
                    ]
                except (ValueError, IndexError):
                    continue
                dialog, speaker_token = utterance_id.rsplit("_", 1)
                speaker = speaker_token[0]
                if speaker not in ("F", "M"):
                    continue
                audio = session_dir / "sentences" / "wav" / dialog / f"{utterance_id}.wav"
                if dialog not in videos:
                    candidate = session_dir / "dialog" / "avi" / "DivX" / f"{dialog}.avi"
                    videos[dialog] = candidate if candidate.is_file() else None
                video = videos[dialog]
                if video is None or not audio.is_file():
                    continue
                utterances.append(
                    {
                        "utt": utterance_id,
                        "session": session,
                        "dialog": dialog,
                        "speaker": speaker,
                        "emotion": emotion_name,
                        "start": round(start, 4),
                        "end": round(end, 4),
                        "valence": valence,
                        "arousal": arousal,
                        "dominance": dominance,
                        "text": transcripts.get(utterance_id, ""),
                        "audio": str(audio),
                        "video": str(video),
                    }
                )
    return utterances


def load_or_collect(root):
    """Keep the paired-utterance list so the next launch does not walk the disk."""
    cache = CACHE / "index.json"
    if cache.is_file():
        payload = json.loads(cache.read_text())
        if payload.get("root") == str(root) and payload.get("utterances"):
            print(f"Loaded {len(payload['utterances'])} utterances", flush=True)
            return payload["utterances"]
    utterances = collect(root)
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"root": str(root), "utterances": utterances}))
    return utterances


def probe_video(path):
    text = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    ).strip()
    width, height = text.split(",")[:2]
    return int(width), int(height)


def read_frame(path, timestamp, width, height):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    expected = width * height * 3
    frame = np.frombuffer(raw, dtype=np.uint8)
    if frame.size < expected:
        raise RuntimeError(f"Short frame from {path} at {timestamp:.2f}s")
    return frame[:expected].reshape(height, width, 3)


def speaker_boxes(frame):
    """Left half is the female actor, right half is the male actor."""
    gray = frame.astype(np.float32).mean(axis=-1)
    rows = np.flatnonzero(gray.max(axis=1) > 12)
    cols = np.flatnonzero(gray.max(axis=0) > 12)
    if len(rows) == 0 or len(cols) == 0:
        raise RuntimeError("Dialog frame is blank")
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    band = gray[y0:y1, x0:x1].mean(axis=0)
    dark = np.flatnonzero(band < 12)
    if len(dark):
        cuts = np.where(np.diff(dark) > 1)[0] + 1
        center = (x1 - x0) / 2
        gap = min(np.split(dark, cuts), key=lambda run: abs(float(run.mean()) - center))
        left_width = int(gap[0])
        right_offset = int(gap[-1]) + 1
    else:
        left_width = (x1 - x0) // 2
        right_offset = left_width
    height = y1 - y0
    return {
        "F": (x0, y0, left_width, height),
        "M": (x0 + right_offset, y0, (x1 - x0) - right_offset, height),
    }


def even_box(box):
    x, y, width, height = [int(value) for value in box]
    if x % 2:
        x -= 1
    if y % 2:
        y -= 1
    if width % 2:
        width -= 1
    if height % 2:
        height -= 1
    return x, y, max(width, 2), max(height, 2)


class Library:
    def __init__(self, root):
        self.root = root
        self.box_path = CACHE / "boxes.json"
        self.boxes = {}
        if self.box_path.is_file():
            self.boxes = json.loads(self.box_path.read_text())
        print(f"Indexing {root}", flush=True)
        self.utterances = load_or_collect(root)
        self.by_utt = {item["utt"]: item for item in self.utterances}
        counts = {}
        for item in self.utterances:
            counts[item["emotion"]] = counts.get(item["emotion"], 0) + 1
        summary = "  ".join(
            f"{name} {counts[name]}" for name in sorted(counts, key=lambda name: -counts[name])
        )
        print(f"{len(self.utterances)} paired utterances  {summary}", flush=True)

    def public(self, item):
        return {
            "utt": item["utt"],
            "session": item["session"],
            "dialog": item["dialog"],
            "speaker": item["speaker"],
            "emotion": item["emotion"],
            "emotion_name": EMOTION_NAMES.get(item["emotion"], item["emotion"]),
            "in_protocol": item["emotion"] in PROTOCOL,
            "start": item["start"],
            "end": item["end"],
            "valence": item["valence"],
            "arousal": item["arousal"],
            "dominance": item["dominance"],
            "text": item["text"],
        }

    def box_for(self, item):
        video = item["video"]
        if video not in self.boxes:
            with lock_for(("box", video)):
                if video not in self.boxes:
                    width, height = probe_video(video)
                    stamp = item["start"] + min(0.2, max(item["end"] - item["start"], 0.0) / 2)
                    detected = speaker_boxes(read_frame(video, stamp, width, height))
                    cached = {speaker: list(box) for speaker, box in detected.items()}
                    with lock_for("boxes"):
                        self.boxes[video] = cached
                        CACHE.mkdir(parents=True, exist_ok=True)
                        self.box_path.write_text(json.dumps(self.boxes))
        return even_box(self.boxes[video][item["speaker"]])

    def media_path(self, kind, utterance_id, suffix):
        item = self.by_utt[utterance_id]
        folder = CACHE / kind
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / f"{utterance_id}{suffix}"
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        with lock_for((kind, utterance_id)):
            if dest.is_file() and dest.stat().st_size > 0:
                return dest
            x, y, width, height = self.box_for(item)
            duration = max(item["end"] - item["start"], 1.0 / 30.0)
            crop = f"crop={width}:{height}:{x}:{y}"
            temporary = dest.with_name(dest.stem + ".part" + dest.suffix)
            if kind == "video":
                vf = f"{crop},scale=trunc(iw/2)*2:trunc(ih/2)*2"
                command = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{item['start']:.3f}",
                    "-t", f"{duration:.3f}",
                    "-i", item["video"],
                    "-vf", vf,
                    "-an",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(temporary),
                ]
            else:
                fps = 8.0 / duration
                command = [
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{item['start']:.3f}",
                    "-t", f"{duration:.3f}",
                    "-i", item["video"],
                    "-vf", f"{crop},fps={fps:.6f},scale=180:-2,tile=8x1",
                    "-frames:v", "1",
                    str(temporary),
                ]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if completed.returncode != 0 or not temporary.is_file():
                temporary.unlink(missing_ok=True)
                detail = (completed.stderr or "ffmpeg failed").strip()
                raise RuntimeError(detail)
            temporary.replace(dest)
        return dest


LIBRARY = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if not str(args[1]).startswith("2"):
            super().log_message(fmt, *args)

    def do_HEAD(self):
        self._head_only = True
        self._respond()

    def do_GET(self):
        self._head_only = False
        self._respond()

    def _respond(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/":
                self._send_bytes(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/utterances":
                payload = [LIBRARY.public(item) for item in LIBRARY.utterances]
                self._send_bytes(json.dumps(payload).encode(), "application/json")
            elif path.startswith("/media/audio/"):
                self._send_audio(path.removeprefix("/media/audio/"))
            elif path.startswith("/media/video/"):
                self._send_cached("video", path.removeprefix("/media/video/"), ".mp4", "video/mp4")
            elif path.startswith("/media/frames/"):
                self._send_cached("frames", path.removeprefix("/media/frames/"), ".jpg", "image/jpeg")
            else:
                self.send_error(404)
        except KeyError:
            self.send_error(404)
        except Exception as error:
            message = str(error).encode()
            self.send_response(500)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(message)))
            self.end_headers()
            self.wfile.write(message)

    def _utterance_id(self, name, suffix):
        if not name.endswith(suffix):
            raise KeyError(name)
        utterance_id = name[: -len(suffix)]
        if UTTERANCE_ID.fullmatch(utterance_id) is None or utterance_id not in LIBRARY.by_utt:
            raise KeyError(name)
        return utterance_id

    def _send_audio(self, name):
        utterance_id = self._utterance_id(name, ".wav")
        self._send_file(Path(LIBRARY.by_utt[utterance_id]["audio"]), "audio/wav")

    def _send_cached(self, kind, name, suffix, content_type):
        utterance_id = self._utterance_id(name, suffix)
        self._send_file(LIBRARY.media_path(kind, utterance_id, suffix), content_type)

    def _send_bytes(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_file(self, path, content_type):
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            spec = range_header.removeprefix("bytes=").split(",", 1)[0]
            left, _, right = spec.partition("-")
            if left:
                start = int(left)
            if right:
                end = int(right)
            if not left and right:
                start = max(size - int(right), 0)
                end = size - 1
            start = max(0, start)
            end = min(end, size - 1)
            if start > end:
                self.send_error(416)
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if getattr(self, "_head_only", False):
            return
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(remaining, 1024 * 256))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description="Browse IEMOCAP audio and speaker video.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    global LIBRARY
    LIBRARY = Library(args.root)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Open http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
