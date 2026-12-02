"""Live audio-visual stream through the IEMOCAP PE encoder.

The page shows the camera and microphone immediately. Each update scores
the live signal when Silero hears speech. Silence leaves the last emotion.

    python -m iemocap_live
    python -m iemocap_live --checkpoint outputs/iemocap_folds_context/fold_5.pt
"""

import argparse
import base64
import json
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
from silero_vad import get_speech_timestamps, load_silero_vad
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import pe_encoder_model_pe_iemocap as iemocap

PAGE = Path(__file__).with_name("index.html")
FOLD_DIR = Path(__file__).resolve().parents[1] / "outputs" / "iemocap_folds_context"
ACTIVE_FOLD = 1
HEAD_PATH = Path(__file__).resolve().parents[1] / "outputs" / "iemocap_aofl.pt"
HEADS = []
CHECKPOINT = None
_loaded_folds = {}
_fold_meta = {}
VAD = None
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
CACHE_PATH = Path(__file__).resolve().parents[1] / "outputs" / "iemocap_pe_av_small_8frames.pt"
TARGET_RATE = 48000
USE_VAD = True
infer_lock = threading.Lock()
face_lock = threading.Lock()


def resample(waveform, source_rate, target_rate):
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if waveform.size == 0 or source_rate == target_rate:
        return waveform
    duration = waveform.size / float(source_rate)
    target_size = max(int(round(duration * target_rate)), 1)
    source_x = np.linspace(0.0, 1.0, waveform.size, endpoint=False)
    target_x = np.linspace(0.0, 1.0, target_size, endpoint=False)
    return np.interp(target_x, source_x, waveform).astype(np.float32)


def write_wav(path, waveform, sample_rate):
    pcm = np.clip(waveform, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def decode_frames(encoded_frames):
    frames = []
    for payload in encoded_frames:
        raw = base64.b64decode(payload)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("A video frame could not be decoded.")
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not frames:
        raise ValueError("The stream sent no frames.")
    while len(frames) < iemocap.NUM_FRAMES:
        frames.append(frames[-1])
    if len(frames) > iemocap.NUM_FRAMES:
        indexes = [
            int(i * (len(frames) - 1) / (iemocap.NUM_FRAMES - 1))
            for i in range(iemocap.NUM_FRAMES)
        ]
        frames = [frames[index] for index in indexes]
    return np.stack(frames, axis=0)


def load_vad():
    global VAD
    VAD = load_silero_vad()
    VAD.eval()
    print("Silero VAD ready.", flush=True)


def speech_present(waveform):
    """True when Silero finds at least a short stretch of speech."""
    audio = resample(waveform, TARGET_RATE, 16000)
    if audio.size < 512 or VAD is None:
        return False, 0.0
    stamps = get_speech_timestamps(
        torch.from_numpy(np.ascontiguousarray(audio)),
        VAD,
        sampling_rate=16000,
        threshold=0.3,
        min_speech_duration_ms=100,
        min_silence_duration_ms=80,
    )
    voiced = sum(item["end"] - item["start"] for item in stamps)
    return bool(stamps), voiced / float(audio.size)


def largest_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    boxes = FACE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(boxes) == 0:
        return None
    x, y, width, height = max(boxes, key=lambda box: int(box[2]) * int(box[3]))
    return int(x), int(y), int(width), int(height)


def crop_face(frame, box, margin=0.6):
    x, y, width, height = box
    center_x = x + width / 2
    center_y = y + height / 2
    side = max(width, height) * (1 + margin)
    image_height, image_width = frame.shape[:2]
    x0 = int(max(0, center_x - side / 2))
    y0 = int(max(0, center_y - side / 2))
    x1 = int(min(image_width, center_x + side / 2))
    y1 = int(min(image_height, center_y + side / 2))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return cv2.resize(frame, (336, 336))
    return cv2.resize(frame[y0:y1, x0:x1], (336, 336), interpolation=cv2.INTER_LINEAR)


def box_norm(frame, box):
    if box is None:
        return None
    height, width = frame.shape[:2]
    x, y, box_width, box_height = box
    return {
        "x": x / float(width),
        "y": y / float(height),
        "w": box_width / float(width),
        "h": box_height / float(height),
    }


def focus_on_face(frames):
    """Crop every frame to a detected face. Frames without a hit keep the last face."""
    with face_lock:
        boxes = [largest_face(frame) for frame in frames]
    if not any(box is not None for box in boxes):
        return None, None
    known = next(box for box in boxes if box is not None)
    crops = []
    for frame, box in zip(frames, boxes):
        if box is not None:
            known = box
        crops.append(crop_face(frame, known))
    latest = boxes[-1] if boxes[-1] is not None else known
    return np.stack(crops, axis=0), box_norm(frames[-1], latest)


def embed(frames, waveform):
    allowed = {
        "pixel_values_videos",
        "input_values",
        "padding_mask_videos",
        "padding_mask",
    }
    with tempfile.NamedTemporaryFile(suffix=".wav") as handle:
        write_wav(handle.name, waveform, TARGET_RATE)
        inputs = iemocap.processor(
            videos=frames,
            audio=[handle.name],
            return_tensors="pt",
            padding=True,
            sampling_rate=iemocap.processor.feature_extractor.sampling_rate,
            do_sample_frames=False,
        )
    inputs = {
        key: value.to(iemocap.device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
        if key in allowed
    }
    for key, value in inputs.items():
        if torch.is_tensor(value) and value.is_floating_point():
            inputs[key] = value.to(iemocap.dtype)
    with torch.inference_mode():
        outputs = iemocap.model(**inputs)
    return {
        "audio": outputs.audio_embeds.float(),
        "visual": outputs.video_embeds.float(),
        "audiovisual": outputs.audio_video_embeds.float(),
    }


def cosine(left, right):
    value = F.cosine_similarity(left, right, dim=-1)
    if not torch.isfinite(value).all():
        return 0.0
    return float(value.item())


def new_aofl():
    model = iemocap.AOFL(
        1024,
        iemocap.MODEL_DIM,
        iemocap.NUM_LAYERS,
        iemocap.NUM_HEADS,
        iemocap.HIDDEN_DIM,
        iemocap.DROPOUT,
        iemocap.N_CLASSES,
    ).to(iemocap.device)
    model.eval()
    return model


def read_state(path):
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "state_dict" in blob:
        return blob["state_dict"]
    return blob


def fold_path(number):
    path = (FOLD_DIR / f"fold_{int(number)}.pt").resolve()
    if path.parent != FOLD_DIR.resolve():
        raise FileNotFoundError(path.name)
    return path


def active_checkpoint():
    if CHECKPOINT is not None:
        return Path(CHECKPOINT)
    return fold_path(ACTIVE_FOLD)


def fold_number(path):
    path = Path(path)
    if path.parent.resolve() != FOLD_DIR.resolve() or not path.stem.startswith("fold_"):
        return None
    try:
        return int(path.stem.split("_")[-1])
    except ValueError:
        return None


def checkpoint_meta(path):
    path = Path(path)
    stat = path.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    cached = _fold_meta.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    blob = torch.load(path, map_location="cpu", weights_only=False)
    record = {"fold": fold_number(path), "file": path.name}
    if isinstance(blob, dict):
        for field in ("test_session", "val_session", "test_accuracy", "test_weighted_f1", "epoch"):
            value = blob.get(field)
            if isinstance(value, (int, float)):
                record[field] = float(value) if isinstance(value, float) else int(value)
    _fold_meta[path] = (key, record)
    return record


def fold_catalog():
    if not FOLD_DIR.is_dir():
        return []
    active = active_checkpoint().resolve()
    records = []
    for path in sorted(FOLD_DIR.glob("fold_*.pt")):
        if fold_number(path) is None or path.stat().st_size < 1000:
            continue
        try:
            record = dict(checkpoint_meta(path))
        except Exception as error:
            print(f"Skipping {path.name}: {error}", flush=True)
            continue
        record["active"] = path.resolve() == active
        records.append(record)
    return records


def head_meta(heads):
    path = active_checkpoint()
    return {
        "head": bool(heads),
        "fold": fold_number(path),
        "weights": path.name,
    }


def status_payload(heads):
    return {
        "ready": True,
        "emotions": list(iemocap.EMOTIONS),
        "frames": iemocap.NUM_FRAMES,
        "folds": fold_catalog(),
        **head_meta(heads),
    }


def refresh_heads():
    """Load the selected context-fold checkpoint, and reload it if that file changes."""
    global HEADS
    path = active_checkpoint()
    if not path.is_file() or path.stat().st_size < 1000:
        HEADS = []
        return HEADS
    stat = path.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    cached = _loaded_folds.get(path)
    if cached is not None and cached[0] == key:
        HEADS = [cached[1]]
        return HEADS
    try:
        model = new_aofl()
        model.load_state_dict(read_state(path))
        model.eval()
    except Exception as error:
        print(f"Skipping {path.name}: {error}", flush=True)
        HEADS = []
        return HEADS
    _loaded_folds[path] = (key, model)
    HEADS = [model]
    print(f"Loaded emotion fold {path.name}", flush=True)
    return HEADS


def select_fold(number):
    """Switch the live head to one saved context fold."""
    global ACTIVE_FOLD, CHECKPOINT
    path = fold_path(number)
    if not path.is_file():
        raise FileNotFoundError(path.name)
    with infer_lock:
        ACTIVE_FOLD = int(number)
        CHECKPOINT = path
        heads = refresh_heads()
    if not heads:
        raise RuntimeError(f"{path.name} did not load")
    return heads


def modality_logits(model, active, refined):
    parts = [
        refined[name] if name in active else torch.zeros_like(refined[name])
        for name in iemocap.MODALITIES
    ]
    fused = model.fusion(torch.cat(parts, dim=-1))
    return model.classifier(fused)


def score(features, mode):
    heads = refresh_heads()
    result = {
        "emotions": list(iemocap.EMOTIONS),
        "mode": mode,
        **head_meta(heads),
    }
    result["cos_audio_visual"] = cosine(features["audio"], features["visual"])
    result["cos_audio_fused"] = cosine(features["audio"], features["audiovisual"])
    result["cos_visual_fused"] = cosine(features["visual"], features["audiovisual"])
    if not heads:
        return result
    totals = {"fused": None, "voice": None, "face": None}
    actives = {
        "fused": set(iemocap.MODALITIES),
        "voice": {"audio"},
        "face": {"visual"},
    }
    with torch.inference_mode():
        for model in heads:
            refined = {}
            for name in iemocap.MODALITIES:
                refined_shared, refined_specific, _, _ = model.encode_modality(features[name], name)
                refined[name] = torch.cat((refined_shared, refined_specific), dim=-1)
            for key, active in actives.items():
                logits = modality_logits(model, active, refined)
                totals[key] = logits if totals[key] is None else totals[key] + logits
        for key, logits in totals.items():
            result[key] = F.softmax(logits / len(heads), dim=-1)[0].tolist()
    return result


def fit_head(cache_path=CACHE_PATH, dest=HEAD_PATH, epochs=40):
    """Fit the AO-FL head on cached IEMOCAP embeddings. Session 5 is the holdout."""
    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    features = blob["features"]
    sessions = features["sessions"]
    holdout = sessions == int(sessions.max())

    def loader(mask, shuffle):
        dataset = TensorDataset(
            features["audio"][mask],
            features["visual"][mask],
            features["audiovisual"][mask],
            features["labels"][mask],
        )
        return DataLoader(dataset, batch_size=iemocap.BATCH_SIZE, shuffle=shuffle)

    iemocap.set_seed(iemocap.SEED)
    aofl = iemocap.AOFL(
        features["audio"].shape[-1],
        iemocap.MODEL_DIM,
        iemocap.NUM_LAYERS,
        iemocap.NUM_HEADS,
        iemocap.HIDDEN_DIM,
        iemocap.DROPOUT,
        iemocap.N_CLASSES,
    ).to(iemocap.device)
    optimizer = torch.optim.Adam(aofl.parameters(), lr=iemocap.LEARNING_RATE, weight_decay=iemocap.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.95, patience=10, threshold=1e-6)
    train_loader = loader(~holdout, True)
    val_loader = loader(holdout, False)
    best_state, best_f1, best_epoch = None, -1.0, 1
    best_acc = 0.0
    print(f"Fitting AO-FL on {int((~holdout).sum())} utterances, holdout session {int(sessions.max())}", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_f1, _ = iemocap.run_epoch(aofl, train_loader, optimizer)
        val_loss, val_acc, val_f1, _ = iemocap.run_epoch(aofl, val_loader, None)
        scheduler.step(val_loss["loss"])
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in aofl.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:3d}  train acc {train_acc:.3f} wF1 {train_f1:.3f}  "
                f"holdout acc {val_acc:.3f} wF1 {val_f1:.3f}",
                flush=True,
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "input_dim": int(features["audio"].shape[-1]),
            "emotions": list(iemocap.EMOTIONS),
            "holdout_session": int(sessions.max()),
            "holdout_accuracy": best_acc,
            "holdout_weighted_f1": best_f1,
            "epoch": best_epoch,
            "model_id": blob.get("signature", {}).get("model_id"),
        },
        dest,
    )
    print(
        f"Saved {dest} from epoch {best_epoch}  "
        f"holdout acc {best_acc:.3f}  weighted F1 {best_f1:.3f}",
        flush=True,
    )
    return dest


def load_head(path):
    global CHECKPOINT, ACTIVE_FOLD
    if path is None:
        CHECKPOINT = fold_path(ACTIVE_FOLD)
    else:
        CHECKPOINT = Path(path)
        number = fold_number(CHECKPOINT)
        if number is not None:
            ACTIVE_FOLD = number
    refresh_heads()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if not str(args[1]).startswith("2"):
            super().log_message(fmt, *args)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            heads = refresh_heads()
            self._send(json.dumps(status_payload(heads)).encode(), "application/json")
            return
        self.send_error(404)

    def _face(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 2_000_000:
            self.send_error(413)
            return
        message = json.loads(self.rfile.read(length))
        frames = decode_frames(message["frames"][-1:])
        with face_lock:
            box = largest_face(frames[-1])
        payload = {"face_box": box_norm(frames[-1], box)}
        self._send(json.dumps(payload).encode(), "application/json")

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/face":
            self._face()
            return
        if path == "/api/fold":
            self._select_fold()
            return
        if path != "/infer":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 8_000_000:
            self.send_error(413)
            return
        raw = self.rfile.read(length)
        if not infer_lock.acquire(blocking=False):
            self._send(b'{"busy": true}', "application/json", status=429)
            return
        started = time.perf_counter()
        try:
            message = json.loads(raw)
            frames = decode_frames(message["frames"])
            audio = np.frombuffer(base64.b64decode(message["audio"]), dtype=np.float32)
            waveform = resample(audio, int(message.get("sample_rate", TARGET_RATE)), TARGET_RATE)
            if USE_VAD:
                speaking, speech = speech_present(waveform)
            else:
                speaking, speech = True, 1.0
            focused, face_box = focus_on_face(frames)
            if USE_VAD and not speaking:
                heads = refresh_heads()
                payload = {
                    "skip": "quiet",
                    "mode": "quiet",
                    "speech": round(speech, 3),
                    "has_face": focused is not None,
                    "face_box": face_box,
                    "emotions": list(iemocap.EMOTIONS),
                    "busy": False,
                    "ms": int((time.perf_counter() - started) * 1000),
                    **head_meta(heads),
                }
                self._send(json.dumps(payload).encode(), "application/json")
                return
            chosen = focused if focused is not None else frames
            features = embed(chosen, waveform)
            payload = score(features, "both" if focused is not None else "voice")
            payload["speech"] = round(speech, 3)
            payload["has_face"] = focused is not None
            payload["face_box"] = face_box
            payload["skip"] = None
            payload["ms"] = int((time.perf_counter() - started) * 1000)
            payload["busy"] = False
            self._send(json.dumps(payload).encode(), "application/json")
        except Exception as error:
            body = json.dumps({"error": str(error)}).encode()
            self._send(body, "application/json", status=500)
        finally:
            infer_lock.release()

    def _select_fold(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 10_000:
            self.send_error(413)
            return
        message = json.loads(self.rfile.read(length))
        try:
            heads = select_fold(message["fold"])
        except (KeyError, TypeError, ValueError, FileNotFoundError, RuntimeError) as error:
            body = json.dumps({"error": str(error)}).encode()
            self._send(body, "application/json", status=400)
            return
        self._send(json.dumps(status_payload(heads)).encode(), "application/json")

    def _send(self, payload, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description="Live audio-visual IEMOCAP stream.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Emotion head. Defaults to outputs/iemocap_folds_context/fold_1.pt. The page can switch folds.",
    )
    parser.add_argument("--fit", action="store_true", help="Train one emotion head on cached embeddings and exit.")
    args = parser.parse_args()
    if args.fit:
        fit_head(CACHE_PATH, args.checkpoint or HEAD_PATH)
        return
    print("Loading Silero VAD and the audio-visual encoder…", flush=True)
    if USE_VAD:
        load_vad()
    iemocap.load_pe_encoder()
    load_head(args.checkpoint)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Open http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
