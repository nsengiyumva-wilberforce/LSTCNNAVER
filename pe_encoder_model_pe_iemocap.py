import os

# Keep the caching allocator from fragmenting the 8 GB GPU during the ViT forward.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import subprocess
import time
from pathlib import Path
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import PeAudioVideoConfig, PeAudioVideoModel, PeAudioVideoProcessor
from transformers.models.pe_video.modeling_pe_video import PeVideoEncoderEmbedder

# =========================================================
# 1. DEVICE
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# =========================================================
# 2. LOAD PRETRAINED MODEL FROM HUGGING FACE
# =========================================================
# pe-av-small is the checkpoint that fits this 8 GB GPU. Its vision tower is
# still ViT-L/14 @ 336, so pe-av-large does not leave enough free memory.
MODEL_ID = "facebook/pe-av-small"
# Uniformly sampled frames inside each utterance. The processor default keeps
# every frame, and a dialog is long enough to OOM the ViT attention on this GPU.
NUM_FRAMES = 32
# Frames per vision forward. The embedder otherwise stacks every frame into
# one scaled-dot-product attention call.
VISION_FRAME_CHUNK = 4
dtype = (
    torch.bfloat16
    if (device.type == "cuda" and torch.cuda.is_bf16_supported())
    else torch.float16
)
# Gitignored by *.pt and outputs/. Later runs reload this instead of encoding again.
EMBEDDING_CACHE = Path("outputs/iemocap_pe_av_small_32frames.pt")
processor = None
model = None


def _embed_video_frames_in_chunks(self, pixel_values_videos, padding_mask=None):
    """Run the vision tower a few frames at a time so attention fits in GPU memory."""
    import torch.nn.functional as F

    input_shape = pixel_values_videos.shape
    frames = pixel_values_videos.reshape(-1, *input_shape[2:])
    logits = []
    for start in range(0, frames.shape[0], VISION_FRAME_CHUNK):
        outputs = self.vision_model(frames[start : start + VISION_FRAME_CHUNK])
        logits.append(outputs.logits)
        del outputs
    logits = torch.cat(logits, dim=0).view(*input_shape[:2], -1)
    logits = F.normalize(logits, dim=-1)
    vision_features = self.proj(logits)
    inputs_embeds = self.data_proj(vision_features)
    return inputs_embeds, padding_mask


# Both the standalone video tower and the audio-video tower use this class.
# Weights are tied, but each tower has its own module, so patch the class.
PeVideoEncoderEmbedder.forward = _embed_video_frames_in_chunks


def load_pe_encoder():
    """Load PE only when the embedding cache is missing."""
    global processor, model
    processor = PeAudioVideoProcessor.from_pretrained(MODEL_ID)
    processor.video_processor.do_sample_frames = True
    processor.video_processor.num_frames = NUM_FRAMES

    config = PeAudioVideoConfig.from_pretrained(MODEL_ID)
    # This transformers build instantiates the timm head from `num_labels`, which
    # falls back to 2. The checkpoint stores the real width as `num_classes` (1024),
    # so the video projection was being reinitialized and discarded.
    vision_config = config.audio_video_config.video_config.vision_config
    pretrained_width = getattr(vision_config, "num_classes", None)
    if pretrained_width is None and getattr(vision_config, "label_names", None):
        pretrained_width = len(vision_config.label_names)
    if pretrained_width and vision_config.num_labels != int(pretrained_width):
        print(
            f"Fixing vision head width: num_labels {vision_config.num_labels} -> {int(pretrained_width)}"
        )
        vision_config.num_labels = int(pretrained_width)

    model = PeAudioVideoModel.from_pretrained(MODEL_ID, config=config, dtype=dtype)
    model = model.to(device)
    model.eval()
    head = model.video_model.video_encoder.embedder.vision_model.timm_model.head
    proj = model.video_model.video_encoder.embedder.proj
    print(
        f"Vision head {tuple(head.weight.shape)}, video proj {tuple(proj.weight.shape)}"
    )
    print("PE-AV model loaded successfully.")


# =========================================================
# 3. AO-FL ON FROZEN PE EMBEDDINGS
# Session-independent IEMOCAP. Modalities are audio, visual,
# and audio-visual. Text is not used.
# The PE encoder replaces AO-FL's unimodal extractors
# (OpenSMILE, RoBERTa, VisExtNet, DialogueRNN). Everything
# after that follows the method: shared/private encoders,
# cross-modal consistency (CEN), adaptive angle constraint
# (AAC), cosine-similarity ranking (CSR), orthogonal projection
# refinement (OPR), and the joint classifier. OPR attends over
# the previous kept turns of the same dialog, then the target.
# =========================================================
IEMOCAP_ROOT = Path("/media/bitwire/SER-datasets/IEMOCAP_full_release")
# The usual 4-class IEMOCAP set. Excited is merged into happy.
# Frustration, fear, surprise, and the unlabeled xxx tag are left out.
EMOTION_TO_INDEX = {"neu": 0, "hap": 1, "exc": 1, "sad": 2, "ang": 3}
EMOTIONS = ("neutral", "happy", "sad", "angry")
N_CLASSES = len(EMOTIONS)
MODALITIES = ("audio", "visual", "audiovisual")

# Released AO-FL training setup (arXiv:2511.22447, Sec. III–IV
# and github.com/newchexinyi/AOFL Train/TrainMultiEMO.py).
MODEL_DIM = 256
NUM_LAYERS = 4
NUM_HEADS = 4
HIDDEN_DIM = 1024
DROPOUT = 0.3
BATCH_SIZE = 64
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
# L = η CE + β (γ AAC + μ CSR) + α CEN, from epoch 1.
# CE uses inverse-frequency weights from that fold's training
# utterances, so a rare class contributes the same total as a common one.
# η = 10, β = 0.09, γ = 0.5, μ = 0.005, α = 1 are the
# coefficients in Train/TrainMultiEMO.py and Sec. IV-I.
# There the model returns 0.5 AAC + 0.005 CSR and the
# trainer multiplies that sum by β.
ALPHA, BETA, GAMMA, MU, ETA = 1.0, 0.09, 0.5, 0.005, 10.0
CEN_TEMPERATURE = 1.0
# Previous kept turns from the same dialog. The target turn is last.
# Turns outside the 4-class set have no cached embedding, so they are skipped.
CONTEXT_TURNS = 5
SEED = 2025

# 5-fold session-independent protocol. Each session is one
# male-female pair and is unseen at test. The next session is
# validation, so those two speakers are unseen during training too.
SESSIONS = (1, 2, 3, 4, 5)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def index_wavs(session_dir):
    """Map (dialog name, speaker turn) to the sentence wav."""
    index = {}
    for wav in (session_dir / "sentences" / "wav").glob("*/*.wav"):
        # macOS AppleDouble sidecars (._*.wav) sit next to every real file.
        if wav.name.startswith("._"):
            continue
        stem = wav.stem
        token = stem.rsplit("_", 1)[-1] if "_" in stem else stem.rsplit("-", 1)[-1]
        key = (wav.parent.name, token)
        if key in index:
            raise RuntimeError(f"Two wavs for {key[0]}_{key[1]}")
        index[key] = wav
    return index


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


def sample_speaker_frames(video, start, end, box):
    """Eight frames of the speaking actor, spread across the utterance."""
    x, y, width, height = box
    duration = max(end - start, 1.0 / 30.0)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(video),
            "-vf",
            f"crop={width}:{height}:{x}:{y},fps={NUM_FRAMES / duration:.6f}",
            "-frames:v",
            str(NUM_FRAMES),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frame_bytes = width * height * 3
    count = len(raw) // frame_bytes
    if count == 0:
        raise RuntimeError(f"No frames in {video.name} [{start:.2f}, {end:.2f}]")
    frames = (
        np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8)
        .reshape(count, height, width, 3)
        .copy()
    )
    if count < NUM_FRAMES:
        frames = np.concatenate(
            [frames, np.repeat(frames[-1:], NUM_FRAMES - count, axis=0)], axis=0
        )
    return frames[:NUM_FRAMES]


def collect_iemocap(root):
    """4-class utterances with a sentence wav and the speaker's half of the dialog video."""
    pairs = []
    skipped = 0
    missing = 0
    for session in SESSIONS:
        session_dir = root / f"Session{session}"
        wavs = index_wavs(session_dir)
        boxes = {}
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
                    utterance_id, emotion_name = rest.split()[:2]
                except ValueError:
                    continue
                if emotion_name not in EMOTION_TO_INDEX:
                    skipped += 1
                    continue
                dialog, speaker_token = utterance_id.rsplit("_", 1)
                speaker = speaker_token[0]
                if speaker not in ("F", "M"):
                    missing += 1
                    continue
                audio = wavs.get((dialog, speaker_token))
                video = session_dir / "dialog" / "avi" / "DivX" / f"{dialog}.avi"
                if audio is None or not video.is_file():
                    missing += 1
                    continue
                if video not in boxes:
                    width, height = probe_video(video)
                    stamp = start + min(0.2, max(end - start, 0.0) / 2)
                    boxes[video] = speaker_boxes(
                        read_frame(video, stamp, width, height)
                    )
                pairs.append(
                    {
                        "video": video,
                        "audio": audio,
                        "session": session,
                        "emotion": EMOTION_TO_INDEX[emotion_name],
                        "speaker": speaker,
                        "start": start,
                        "end": end,
                        "box": boxes[video][speaker],
                        "utt": utterance_id,
                    }
                )
    if not pairs:
        raise FileNotFoundError(f"No 4-class audio-video utterances under {root}")
    counts = [
        sum(item["emotion"] == index for item in pairs) for index in range(N_CLASSES)
    ]
    print(
        f"IEMOCAP 4-class utterances: {len(pairs)}  "
        + "  ".join(f"{name} {count}" for name, count in zip(EMOTIONS, counts))
    )
    print(f"Left out other labels: {skipped}  missing audio or video: {missing}")
    empty = [
        session
        for session in SESSIONS
        if not any(item["session"] == session for item in pairs)
    ]
    if empty:
        missing_dirs = ", ".join(
            str(root / f"Session{session}" / "dialog" / "avi" / "DivX")
            for session in empty
        )
        raise FileNotFoundError(
            "Session-independent IEMOCAP needs the dialog video for every session. "
            f"No paired utterances for session(s) {empty}. Missing {missing_dirs}"
        )
    return pairs


def extract_pe_embeddings(pairs):
    """Frozen PE forward. One call returns audio, visual, and audio-visual."""
    allowed = {
        "pixel_values_videos",
        "input_values",
        "padding_mask_videos",
        "padding_mask",
    }
    audio_rows, visual_rows, av_rows = [], [], []
    labels, sessions = [], []
    started = time.time()
    for index, sample in enumerate(pairs, start=1):
        frames = sample_speaker_frames(
            sample["video"], sample["start"], sample["end"], sample["box"]
        )
        inputs = processor(
            videos=frames,
            audio=[str(sample["audio"])],
            return_tensors="pt",
            padding=True,
            sampling_rate=processor.feature_extractor.sampling_rate,
            do_sample_frames=False,
        )
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
            if key in allowed
        }
        for key, value in inputs.items():
            if torch.is_tensor(value) and value.is_floating_point():
                inputs[key] = value.to(dtype)
        with torch.inference_mode():
            outputs = model(**inputs)
        audio_rows.append(outputs.audio_embeds.float().cpu())
        visual_rows.append(outputs.video_embeds.float().cpu())
        av_rows.append(outputs.audio_video_embeds.float().cpu())
        labels.append(sample["emotion"])
        sessions.append(sample["session"])
        del inputs, outputs
        if index == 1 or index % 20 == 0 or index == len(pairs):
            elapsed = time.time() - started
            print(
                f"Encoded {index}/{len(pairs)} "
                f"({elapsed / index:.1f}s/clip, ETA {(len(pairs) - index) * elapsed / index / 60:.1f} min)"
            )
    return {
        "audio": torch.cat(audio_rows, dim=0),
        "visual": torch.cat(visual_rows, dim=0),
        "audiovisual": torch.cat(av_rows, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "sessions": torch.tensor(sessions, dtype=torch.long),
    }


class Feedforward(nn.Module):
    def __init__(self, model_dim, hidden_dim, dropout_rate):
        super().__init__()
        self.linear_1 = nn.Linear(model_dim, hidden_dim)
        self.linear_2 = nn.Linear(hidden_dim, model_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, hidden):
        return self.dropout(self.linear_2(F.relu(self.linear_1(hidden))))


class AddNorm(nn.Module):
    def __init__(self, model_dim, dropout_rate):
        super().__init__()
        self.layer_norm = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, hidden, sublayer):
        return self.layer_norm(hidden + self.dropout(sublayer(hidden)))


class BidirectionalCrossAttention(nn.Module):
    def __init__(self, model_dim, head_dim):
        super().__init__()
        self.query = nn.Linear(model_dim, head_dim)
        self.key = nn.Linear(model_dim, head_dim)
        self.value = nn.Linear(model_dim, head_dim)

    def forward(self, query, key, value, mask=None):
        queries = self.query(query)
        keys = self.key(key)
        values = self.value(value)
        scores = torch.bmm(queries, keys.transpose(-1, -2)) / (keys.shape[-1] ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        return torch.bmm(torch.softmax(scores, dim=-1), values)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, model_dim):
        super().__init__()
        head_dim = model_dim // num_heads
        self.heads = nn.ModuleList(
            BidirectionalCrossAttention(model_dim, head_dim) for _ in range(num_heads)
        )
        self.projection = nn.Linear(num_heads * head_dim, model_dim)

    def forward(self, query, key, value, mask=None):
        concatenated = torch.cat(
            [head(query, key, value, mask) for head in self.heads], dim=-1
        )
        return self.projection(concatenated)


class AttnLayer(nn.Module):
    """One OPR self-attention block. Shared features attend to themselves."""

    def __init__(self, num_heads, model_dim, hidden_dim, dropout_rate):
        super().__init__()
        self.attention = MultiHeadAttention(num_heads, model_dim)
        self.add_norm_1 = AddNorm(model_dim, dropout_rate)
        self.feedforward = Feedforward(model_dim, hidden_dim, dropout_rate)
        self.add_norm_2 = AddNorm(model_dim, dropout_rate)

    def forward(self, hidden, mask=None):
        attended = self.add_norm_1(
            hidden, lambda query: self.attention(query, hidden, hidden, mask)
        )
        return self.add_norm_2(attended, self.feedforward)


class TwoLayerEncoder(nn.Module):
    """Shared or modality-specific encoder: two fully connected layers."""

    def __init__(self, model_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Linear(model_dim, model_dim),
        )

    def forward(self, features):
        return self.encoder(features)


class ClassifierMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout_rate):
        super().__init__()
        self.linear_1 = nn.Linear(input_dim, hidden_dim)
        self.linear_2 = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, features):
        return self.dropout(self.linear_2(F.relu(self.linear_1(features))))


class AOFL(nn.Module):
    def __init__(
        self,
        input_dim,
        model_dim,
        num_layers,
        num_heads,
        hidden_dim,
        dropout,
        num_classes,
    ):
        super().__init__()
        # project the embeddings into the same space
        self.projections = nn.ModuleDict(
            {name: nn.Linear(input_dim, model_dim) for name in MODALITIES}
        )
        # shared encoder for each modality
        self.shared_encoder = TwoLayerEncoder(model_dim)
        # private encoders for each modality, one for each modality
        self.private_encoders = nn.ModuleDict(
            {name: TwoLayerEncoder(model_dim) for name in MODALITIES}
        )
        # OPR transformer for each modality, one for each modality
        self.context = nn.ModuleDict(
            {
                name: nn.ModuleList(
                    AttnLayer(num_heads, model_dim, hidden_dim, dropout)
                    for _ in range(num_layers)
                )
                for name in MODALITIES
            }
        )
        self.angle_predictors = nn.ModuleDict(
            {name: nn.Linear(model_dim * 2, 1) for name in MODALITIES}
        )
        self.fusion = nn.Linear(model_dim * 2 * len(MODALITIES), model_dim)
        self.classifier = ClassifierMLP(model_dim, model_dim, num_classes, dropout)
        self.modality_dropout = 0.05

    def encode_modality(self, features, name, mask=None):
        # A lone utterance is a sequence of length 1. A dialog window is
        # (batch, turns, dim), oldest first, target last.
        sequence = features.dim() == 3
        if not sequence:
            features = features.unsqueeze(1)
        projected = self.projections[name](features)
        shared = self.shared_encoder(projected)
        specific = self.private_encoders[name](projected)
        # Eq. (12): remove the shared-aligned component of the specific feature.
        cosine = F.cosine_similarity(shared, specific, dim=-1).unsqueeze(-1)
        refined_specific = specific - cosine * specific
        contextual = shared
        for layer in self.context[name]:
            contextual = layer(contextual, mask)
        if sequence:
            refined_shared = contextual[:, -1]
            refined_specific = refined_specific[:, -1]
            shared = shared[:, -1]
            specific = specific[:, -1]
        else:
            refined_shared = contextual.squeeze(1)
            refined_specific = refined_specific.squeeze(1)
            shared = shared.squeeze(1)
            specific = specific.squeeze(1)
        return refined_shared, refined_specific, shared, specific

    def forward(self, audio, visual, audiovisual, mask=None):
        features = {"audio": audio, "visual": visual, "audiovisual": audiovisual}
        refined, shared, specific = {}, {}, {}
        for name in MODALITIES:
            refined_shared, refined_specific, shared_raw, specific_raw = (
                self.encode_modality(features[name], name, mask)
            )
            refined[name] = torch.cat((refined_shared, refined_specific), dim=-1)
            shared[name] = shared_raw
            specific[name] = specific_raw
        if self.training:
            for name in MODALITIES:
                if torch.rand(1).item() < self.modality_dropout:
                    refined[name] = torch.zeros_like(refined[name])
        fused = self.fusion(torch.cat([refined[name] for name in MODALITIES], dim=-1))
        logits = self.classifier(fused)
        aac = self.angle_loss(shared, specific)
        csr = self.cosine_rank_loss(shared, specific)
        return logits, shared, aac, csr

    def angle_loss(self, shared, specific):
        """RMSE between the actual shared–specific cosine and a predicted cosine."""
        terms = []
        for name in MODALITIES:
            actual = F.cosine_similarity(shared[name], specific[name], dim=-1)
            predicted = torch.tanh(
                self.angle_predictors[name](
                    torch.cat((shared[name], specific[name]), dim=-1)
                ).squeeze(-1)
            )
            terms.append(torch.sqrt(torch.mean((predicted - actual) ** 2)))
        return torch.stack(terms).mean()

    def cosine_rank_loss(self, shared, specific):
        """CSR hinge from AOFL_Model.cosine_rank_loss.

        The shared–specific angle of one modality must stay larger
        than its angle to another modality's shared feature, so
        relu(cos(shared, specific) - cos(shared, other shared)).
        Each utterance draws one of the other two modalities. The
        released line builds that draw with randint and then
        ones_like, which forces index 1; the draw is the criterion
        in Sec. III-B, so the index stays random. The three modality
        hinges are summed, matching cos_loss in the released forward.
        """
        terms = []
        for name in MODALITIES:
            others = [shared[other] for other in MODALITIES if other != name]
            stacked = torch.stack(others, dim=1)
            choice = torch.randint(
                0, stacked.shape[1], (stacked.shape[0],), device=stacked.device
            )
            rows = torch.arange(stacked.shape[0], device=stacked.device)
            other = stacked[rows, choice]
            cos_specific = F.cosine_similarity(shared[name], specific[name], dim=-1)
            cos_shared = F.cosine_similarity(shared[name], other, dim=-1)
            terms.append(F.relu(cos_specific - cos_shared).mean())
        return torch.stack(terms).sum()

    # def angle_loss(self, shared, specific):
    #     """RMSE between the actual shared–specific cosine and a predicted cosine."""
    #     terms = []
    #     for name in MODALITIES:
    #         # actual = F.cosine_similarity(shared[name], specific[name], dim=-1)
    #         q_a, _ = torch.linalg.qr(shared[name])  # (D, k)
    #         q_b, _ = torch.linalg.qr(specific[name])  # (D, k)
    #         s = torch.linalg.svdvals(q_a.T @ q_b).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    #         actual = torch.acos(s)  # k angles between subspaces
    #         logging.info(f"actual: {actual}")
    #         logging.info(f"shared[name]: {shared[name]}")
    #         logging.info(f"specific[name]: {specific[name]}")

    #         predicted = torch.tanh(
    #             self.angle_predictors[name](
    #                 torch.cat((shared[name], specific[name]), dim=-1)
    #             ).squeeze(-1)
    #         )

    #         logging.info(f"predicted: {predicted}")
    #         logging.info(f"predicted - actual: {predicted - actual}")
    #         terms.append(torch.sqrt(torch.mean((predicted - actual) ** 2)))
    #     return torch.stack(terms).mean()


def consistency_loss(shared, labels, temperature):
    """Label-aware CEN. Same-utterance shared features are the positive pair."""
    batch = labels.shape[0]
    stacked = torch.stack([shared[name] for name in MODALITIES], dim=1)
    anchor_index = torch.randint(0, len(MODALITIES), (batch,), device=labels.device)
    positive_index = (
        anchor_index + torch.randint(1, len(MODALITIES), (batch,), device=labels.device)
    ) % len(MODALITIES)
    rows = torch.arange(batch, device=labels.device)
    anchor = F.normalize(stacked[rows, anchor_index], dim=-1)
    positive = F.normalize(stacked[rows, positive_index], dim=-1)
    similarity = anchor @ positive.T / temperature
    keep = labels.unsqueeze(1) != labels.unsqueeze(0)
    keep.fill_diagonal_(True)
    exp_similarity = torch.exp(similarity) * keep
    positive_score = exp_similarity.diag().clamp_min(1e-8)
    denominator = exp_similarity.sum(dim=1).clamp_min(1e-8)
    return (-torch.log(positive_score / denominator)).mean()


def classification_scores(targets, predictions, n_classes):
    targets = targets.tolist()
    predictions = predictions.tolist()
    accuracy = sum(int(gold == pred) for gold, pred in zip(targets, predictions)) / len(
        targets
    )
    weighted = 0.0
    per_class = []
    for label in range(n_classes):
        support = sum(gold == label for gold in targets)
        true_positive = sum(
            gold == label and pred == label for gold, pred in zip(targets, predictions)
        )
        predicted = sum(pred == label for pred in predictions)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        per_class.append(f1)
        weighted += f1 * support
    return accuracy, weighted / len(targets), per_class


def class_weights(labels):
    """Inverse-frequency weights. Their average on the training rows is 1."""
    counts = torch.bincount(labels.detach().cpu(), minlength=N_CLASSES).float()
    present = counts > 0
    weights = torch.zeros(N_CLASSES)
    weights[present] = counts.sum() / (int(present.sum()) * counts[present])
    return weights


def run_epoch(aofl, loader, optimizer, class_weight=None):
    training = optimizer is not None
    aofl.train(training)
    totals = {"loss": 0.0, "ce": 0.0, "aac": 0.0, "csr": 0.0, "cen": 0.0}
    predictions, targets = [], []
    weight = class_weight.to(device) if training and class_weight is not None else None
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for audio, visual, audiovisual, context_mask, labels in loader:
            audio = audio.to(device)
            visual = visual.to(device)
            audiovisual = audiovisual.to(device)
            context_mask = context_mask.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            logits, shared, aac, csr = aofl(audio, visual, audiovisual, context_mask)
            ce = F.cross_entropy(logits, labels, weight=weight)
            cen = consistency_loss(shared, labels, CEN_TEMPERATURE)
            loss = ETA * ce + BETA * (GAMMA * aac + MU * csr) + ALPHA * cen
            if training:
                loss.backward()
                optimizer.step()
            batch = labels.shape[0]
            totals["loss"] += loss.item() * batch
            totals["ce"] += ce.item() * batch
            totals["aac"] += aac.item() * batch
            totals["csr"] += csr.item() * batch
            totals["cen"] += cen.item() * batch
            predictions.append(logits.argmax(dim=-1).cpu())
            targets.append(labels.cpu())
    count = len(loader.dataset)
    averaged = {key: value / count for key, value in totals.items()}
    accuracy, weighted_f1, per_class = classification_scores(
        torch.cat(targets), torch.cat(predictions), N_CLASSES
    )
    return averaged, accuracy, weighted_f1, per_class


def validation_session(test_session):
    return 1 if test_session == SESSIONS[-1] else test_session + 1


def subset(features, mask):
    return TensorDataset(
        features["audio"][mask],
        features["visual"][mask],
        features["audiovisual"][mask],
        features["context_mask"][mask],
        features["labels"][mask],
    )


def build_dialog_context(features, pairs, turns=CONTEXT_TURNS):
    """Stack the previous kept turns of each dialog in front of the target."""
    if len(pairs) != features["audio"].shape[0]:
        raise RuntimeError("Embedding rows and utterance list are different lengths.")
    dialogs = {}
    for index, item in enumerate(pairs):
        dialog = item["utt"].rsplit("_", 1)[0]
        dialogs.setdefault(dialog, []).append(index)
    for indices in dialogs.values():
        indices.sort(key=lambda index: (pairs[index]["start"], pairs[index]["utt"]))
    length = turns + 1
    width = features["audio"].shape[-1]
    windows = {
        name: torch.zeros(len(pairs), length, width, dtype=features[name].dtype)
        for name in MODALITIES
    }
    mask = torch.zeros(len(pairs), length, dtype=torch.bool)
    for indices in dialogs.values():
        for position, index in enumerate(indices):
            chosen = indices[max(0, position - turns) : position + 1]
            start = length - len(chosen)
            for name in MODALITIES:
                windows[name][index, start:] = features[name][chosen]
            mask[index, start:] = True
    contextual = dict(features)
    contextual.update(windows)
    contextual["context_mask"] = mask
    return contextual


def session_independent_aofl(features):
    fold_accuracy, fold_f1 = [], []
    fold_class_f1 = []
    for fold_index, test_session in enumerate(SESSIONS, start=1):
        set_seed(SEED + fold_index)
        val_session = validation_session(test_session)
        sessions = features["sessions"]
        test_mask = sessions == test_session
        val_mask = sessions == val_session
        train_mask = ~(test_mask | val_mask)
        train_labels = features["labels"][train_mask]
        weights = class_weights(train_labels)
        train_loader = DataLoader(
            subset(features, train_mask), batch_size=BATCH_SIZE, shuffle=True
        )
        val_loader = DataLoader(subset(features, val_mask), batch_size=BATCH_SIZE)
        test_loader = DataLoader(subset(features, test_mask), batch_size=BATCH_SIZE)
        aofl = AOFL(
            features["audio"].shape[-1],
            MODEL_DIM,
            NUM_LAYERS,
            NUM_HEADS,
            HIDDEN_DIM,
            DROPOUT,
            N_CLASSES,
        ).to(device)
        optimizer = torch.optim.Adam(
            aofl.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.95, patience=10, threshold=1e-6
        )
        best_state, best_val_f1, best_epoch = None, -1.0, 1
        counts = torch.bincount(train_labels, minlength=N_CLASSES).tolist()
        print(
            f"\nFold {fold_index}: test session {test_session}, "
            f"val session {val_session}, train {int(train_mask.sum())}"
        )
        print(
            "  class weights "
            + "  ".join(
                f"{name} {weight:.3f} (n={count})"
                for name, weight, count in zip(EMOTIONS, weights.tolist(), counts)
            )
        )
        for epoch in range(1, NUM_EPOCHS + 1):
            train_loss, train_acc, train_f1, _ = run_epoch(
                aofl, train_loader, optimizer, weights
            )
            val_loss, val_acc, val_f1, _ = run_epoch(aofl, val_loader, None)
            scheduler.step(val_loss["loss"])
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in aofl.state_dict().items()
                }
            if epoch == 1 or epoch % 10 == 0 or epoch == NUM_EPOCHS:
                print(
                    f"  epoch {epoch:3d}  train acc {train_acc:.3f} wF1 {train_f1:.3f}  "
                    f"val acc {val_acc:.3f} wF1 {val_f1:.3f}  "
                    f"loss {train_loss['loss']:.3f} ce {train_loss['ce']:.3f} "
                    f"aac {train_loss['aac']:.3f} csr {train_loss['csr']:.3f} "
                    f"cen {train_loss['cen']:.3f}"
                )
        aofl.load_state_dict(best_state)
        _, test_acc, test_f1, per_class = run_epoch(aofl, test_loader, None)
        fold_accuracy.append(test_acc)
        fold_f1.append(test_f1)
        fold_class_f1.append(per_class)
        fold_path = Path("outputs/iemocap_folds_context") / f"fold_{fold_index}.pt"
        fold_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "input_dim": int(features["audio"].shape[-1]),
                "context_turns": CONTEXT_TURNS,
                "class_weights": weights.tolist(),
                "epoch": best_epoch,
                "test_session": test_session,
                "val_session": val_session,
                "val_weighted_f1": best_val_f1,
                "test_accuracy": test_acc,
                "test_weighted_f1": test_f1,
            },
            fold_path,
        )
        print(
            f"Fold {fold_index} selected epoch {best_epoch} "
            f"(val wF1 {best_val_f1:.3f})  test acc {test_acc:.3f}  test wF1 {test_f1:.3f}"
        )
        print(f"Saved {fold_path.resolve()}")
        del aofl, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\nSession-independent 5-fold results")
    print(f"Accuracy  {sum(fold_accuracy) / len(fold_accuracy):.4f}")
    print(f"Weighted F1  {sum(fold_f1) / len(fold_f1):.4f}")
    print("Per-emotion F1")
    for index, name in enumerate(EMOTIONS):
        mean_f1 = sum(scores[index] for scores in fold_class_f1) / len(fold_class_f1)
        print(f"  {name:10s} {mean_f1:.4f}")


def embedding_signature(pairs):
    return {
        "model_id": MODEL_ID,
        "num_frames": NUM_FRAMES,
        "vision_frame_chunk": VISION_FRAME_CHUNK,
        "protocol": "iemocap-4class-exc-as-happy-speaker-crop",
        "utterances": [
            (
                item["session"],
                item["emotion"],
                item["utt"],
                item["audio"].name,
                item["start"],
                item["end"],
            )
            for item in pairs
        ],
    }


def load_cached_embeddings(pairs):
    if not EMBEDDING_CACHE.is_file():
        return None
    cached = torch.load(EMBEDDING_CACHE, map_location="cpu", weights_only=False)
    if cached.get("signature") != embedding_signature(pairs):
        print(f"{EMBEDDING_CACHE} does not match this model or clip list. Re-encoding.")
        return None
    print(f"Loaded embeddings from {EMBEDDING_CACHE}")
    return cached["features"]


def save_embeddings(features, pairs):
    EMBEDDING_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"signature": embedding_signature(pairs), "features": features},
        EMBEDDING_CACHE,
    )
    print(f"Saved embeddings to {EMBEDDING_CACHE.resolve()}")


if __name__ == "__main__":
    pairs = collect_iemocap(IEMOCAP_ROOT)
    features = load_cached_embeddings(pairs)
    if features is None:
        load_pe_encoder()
        features = extract_pe_embeddings(pairs)
        save_embeddings(features, pairs)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    features = build_dialog_context(features, pairs)
    filled = features["context_mask"].sum(dim=1).float()
    print(
        "Embedding shapes  "
        f"audio {tuple(features['audio'].shape)}  "
        f"visual {tuple(features['visual'].shape)}  "
        f"audio-visual {tuple(features['audiovisual'].shape)}"
    )
    print(
        f"Dialog context: {CONTEXT_TURNS} previous turns, "
        f"mean {filled.mean():.2f} of {CONTEXT_TURNS + 1} positions filled"
    )
    session_independent_aofl(features)
