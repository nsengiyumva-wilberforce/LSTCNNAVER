import os

# Keep the caching allocator from fragmenting the 8 GB GPU during the ViT forward.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import time
from pathlib import Path

import torch
import torch.nn as nn
import logging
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
# Uniformly sampled frames. The processor default keeps every frame, and a
# RAVDESS clip is long enough to OOM the ViT attention on this GPU.
NUM_FRAMES = 8
# Frames per vision forward. The embedder otherwise stacks every frame into
# one scaled-dot-product attention call.
VISION_FRAME_CHUNK = 4
dtype = (
    torch.bfloat16
    if (device.type == "cuda" and torch.cuda.is_bf16_supported())
    else torch.float16
)
# Gitignored by *.pt and outputs/. Later runs reload this instead of encoding again.
EMBEDDING_CACHE = Path("outputs/ravdess_pe_av_small_8frames.pt")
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
# Speaker-independent RAVDESS. Modalities are audio, visual,
# and audio-visual. Text is not used.
# The PE encoder replaces AO-FL's unimodal extractors
# (OpenSMILE, RoBERTa, VisExtNet, DialogueRNN). Everything
# after that follows the method: shared/private encoders,
# cross-modal consistency (CEN), adaptive angle constraint
# (AAC) from epoch 1, orthogonal projection refinement (OPR),
# and the joint classifier. The cosine-similarity ranking
# hinge is not used.
# =========================================================
RAVDESS_ROOT = Path("/media/bitwire/SER-datasets/Ravdess")
EMOTIONS = (
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
)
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
# L = η L_C + β γ L_AAC + α L_CEN, from epoch 1. No warmup and no
# cosine-similarity ranking hinge. η = 10 is the coefficient
# marked best in the released trainer.
ALPHA, BETA, GAMMA, ETA = 1.0, 0.09, 0.5, 10.0
CEN_TEMPERATURE = 1.0
SEED = 2025

# CCFNet subject-independent partitions (Liang et al. 2026, Appendix B,
# Table B1). Each fold trains on 20 actors, validates on 2, and tests
# on 2. Entries are (test actors, validation actors).
CCFNET_FOLDS = (
    ((5, 12), (7, 14)),
    ((15, 20), (16, 21)),
    ((9, 11), (10, 22)),
    ((3, 8), (4, 19)),
    ((1, 17), (23, 24)),
    ((2, 13), (6, 18)),
)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def utterance_key(filename):
    """Identity of one acted utterance, ignoring the modality code."""
    stem = filename.rsplit(".", 1)[0]
    parts = stem.split("-")
    return "-".join(parts[1:])


def collect_ravdess_pairs(root):
    """Pair speech video (02-01-*.mp4) with speech audio (03-01-*.wav)."""
    pairs = []
    for actor_dir in sorted(root.glob("Video_Speech_Actor_*/Actor_*")):
        audio_by_key = {}
        videos = []
        for path in actor_dir.iterdir():
            parts = path.stem.split("-")
            if len(parts) != 7 or parts[1] != "01":
                continue
            if path.suffix.lower() == ".wav" and parts[0] == "03":
                audio_by_key[utterance_key(path.name)] = path
            elif path.suffix.lower() == ".mp4" and parts[0] == "02":
                videos.append(path)
        for video_path in sorted(videos):
            parts = video_path.stem.split("-")
            audio_path = audio_by_key.get(utterance_key(video_path.name))
            if audio_path is None:
                continue
            pairs.append(
                {
                    "video": video_path,
                    "audio": audio_path,
                    "actor": int(parts[6]),
                    "emotion": int(parts[2]) - 1,
                }
            )
    if not pairs:
        raise FileNotFoundError(f"No speech audio-video pairs under {root}")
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
    labels, actors = [], []
    started = time.time()
    for index, sample in enumerate(pairs, start=1):
        inputs = processor(
            videos=[str(sample["video"])],
            audio=[str(sample["audio"])],
        return_tensors="pt",
        padding=True,
            sampling_rate=processor.feature_extractor.sampling_rate,
            do_sample_frames=True,
            num_frames=NUM_FRAMES,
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
        actors.append(sample["actor"])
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
        "actors": torch.tensor(actors, dtype=torch.long),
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

    def forward(self, query, key, value):
        queries = self.query(query)
        keys = self.key(key)
        values = self.value(value)
        scores = torch.bmm(queries, keys.transpose(-1, -2)) / (keys.shape[-1] ** 0.5)
        return torch.bmm(torch.softmax(scores, dim=-1), values)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, model_dim):
        super().__init__()
        head_dim = model_dim // num_heads
        self.heads = nn.ModuleList(
            BidirectionalCrossAttention(model_dim, head_dim) for _ in range(num_heads)
        )
        self.projection = nn.Linear(num_heads * head_dim, model_dim)

    def forward(self, query, key, value):
        concatenated = torch.cat(
            [head(query, key, value) for head in self.heads], dim=-1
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

    def forward(self, hidden):
        attended = self.add_norm_1(
            hidden, lambda query: self.attention(query, hidden, hidden)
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
        self.projections = nn.ModuleDict(
            {name: nn.Linear(input_dim, model_dim) for name in MODALITIES}
        )
        self.shared_encoder = TwoLayerEncoder(model_dim)
        self.private_encoders = nn.ModuleDict(
            {name: TwoLayerEncoder(model_dim) for name in MODALITIES}
        )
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

    def encode_modality(self, features, name):
        projected = self.projections[name](features)
        shared = self.shared_encoder(projected)
        specific = self.private_encoders[name](projected)
        # Eq. (12): remove the shared-aligned component of the specific feature.
        cosine = F.cosine_similarity(shared, specific, dim=-1).unsqueeze(-1)
        refined_specific = specific - cosine * specific
        # Eq. (13)–(15). Each RAVDESS clip is one utterance, so the
        # context length is 1. The block is still the OPR transformer.
        contextual = shared.unsqueeze(1)
        for layer in self.context[name]:
            contextual = layer(contextual)
        refined_shared = contextual.squeeze(1)
        return refined_shared, refined_specific, shared, specific

    def forward(self, audio, visual, audiovisual):
        features = {"audio": audio, "visual": visual, "audiovisual": audiovisual}
        refined, shared, specific = {}, {}, {}
        for name in MODALITIES:
            refined_shared, refined_specific, shared_raw, specific_raw = (
                self.encode_modality(features[name], name)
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
        # adaptive angle constraint
        aac = self.angle_loss(shared, specific)
        return logits, shared, aac

    # def angle_loss(self, shared, specific):
    #     """RMSE between the actual shared–specific cosine and a predicted cosine."""
    #     terms = []
    #     for name in MODALITIES:
    #         actual = F.cosine_similarity(shared[name], specific[name], dim=-1)
    #         predicted = torch.tanh(
    #             self.angle_predictors[name](
    #                 torch.cat((shared[name], specific[name]), dim=-1)
    #             ).squeeze(-1)
    #         )
    #         terms.append(torch.sqrt(torch.mean((predicted - actual) ** 2)))
    #     return torch.stack(terms).mean()

    # def angle_loss(self, shared, specific):
    #     """RMSE between the actual shared–specific cosine and a predicted cosine."""
    #     terms = []
    #     for name in MODALITIES:
    #         # actual = F.cosine_similarity(shared[name], specific[name], dim=-1)
    #         cos_sim = F.cosine_similarity(shared[name], specific[name], dim=-1).clamp(
    #             -1.0 + 1e-6, 1.0 - 1e-6
    #         )
    #         angular_dist = torch.acos(cos_sim)  # Range: [0, pi]
    #         actual = 1.0 - (angular_dist / torch.pi)  # Normalized similarity [0, 1]

    #         predicted = torch.tanh(
    #             self.angle_predictors[name](
    #                 torch.cat((shared[name], specific[name]), dim=-1)
    #             ).squeeze(-1)
    #         )
    #         terms.append(torch.sqrt(torch.mean((predicted - actual) ** 2)))
    #     return torch.stack(terms).mean()

        # 0.7917
    def angle_loss(self, shared, specific):
        """RMSE between the actual shared–specific cosine and a predicted cosine."""
        terms = []
        for name in MODALITIES:
            # actual = F.cosine_similarity(shared[name], specific[name], dim=-1)
            q_a, _ = torch.linalg.qr(shared[name])  # (D, k)
            q_b, _ = torch.linalg.qr(specific[name])  # (D, k)
            s = torch.linalg.svdvals(q_a.T @ q_b).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            actual = torch.acos(s)  # k angles between subspaces
            logging.info(f"actual: {actual}")
            logging.info(f"shared[name]: {shared[name]}")
            logging.info(f"specific[name]: {specific[name]}")

            predicted = torch.tanh(
                self.angle_predictors[name](
                    torch.cat((shared[name], specific[name]), dim=-1)
                ).squeeze(-1)
            )

            logging.info(f"predicted: {predicted}")
            logging.info(f"predicted - actual: {predicted - actual}")
            terms.append(torch.sqrt(torch.mean((predicted - actual) ** 2)))
        return torch.stack(terms).mean()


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


def run_epoch(aofl, loader, optimizer):
    training = optimizer is not None
    aofl.train(training)
    totals = {"loss": 0.0, "ce": 0.0, "aac": 0.0, "cen": 0.0}
    predictions, targets = [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for audio, visual, audiovisual, labels in loader:
            audio = audio.to(device)
            visual = visual.to(device)
            audiovisual = audiovisual.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()
            logits, shared, aac = aofl(audio, visual, audiovisual)
            ce = F.cross_entropy(logits, labels)
            cen = consistency_loss(shared, labels, CEN_TEMPERATURE)
            loss = ETA * ce + BETA * GAMMA * aac + ALPHA * cen
            if training:
                loss.backward()
                optimizer.step()
            batch = labels.shape[0]
            totals["loss"] += loss.item() * batch
            totals["ce"] += ce.item() * batch
            totals["aac"] += aac.item() * batch
            totals["cen"] += cen.item() * batch
            predictions.append(logits.argmax(dim=-1).cpu())
            targets.append(labels.cpu())
    count = len(loader.dataset)
    averaged = {key: value / count for key, value in totals.items()}
    accuracy, weighted_f1, per_class = classification_scores(
        torch.cat(targets), torch.cat(predictions), N_CLASSES
    )
    return averaged, accuracy, weighted_f1, per_class


def subset(features, mask):
    return TensorDataset(
        features["audio"][mask],
        features["visual"][mask],
        features["audiovisual"][mask],
        features["labels"][mask],
    )


def speaker_independent_aofl(features):
    fold_accuracy, fold_f1 = [], []
    fold_class_f1 = []
    for fold_index, (test_actors, val_actors) in enumerate(CCFNET_FOLDS, start=1):
        set_seed(SEED + fold_index)
        test_set = set(test_actors)
        val_set = set(val_actors)
        actors = features["actors"]
        train_mask = ~torch.isin(actors, torch.tensor(sorted(test_set | val_set)))
        val_mask = torch.isin(actors, torch.tensor(val_actors))
        test_mask = torch.isin(actors, torch.tensor(test_actors))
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
        print(
            f"\nFold {fold_index}: test actors {test_actors}, "
            f"val actors {val_actors}, train {int(train_mask.sum())}"
        )
        for epoch in range(1, NUM_EPOCHS + 1):
            train_loss, train_acc, train_f1, _ = run_epoch(
                aofl, train_loader, optimizer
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
                    f"aac {train_loss['aac']:.3f} cen {train_loss['cen']:.3f}"
                )
        aofl.load_state_dict(best_state)
        _, test_acc, test_f1, per_class = run_epoch(aofl, test_loader, None)
        fold_accuracy.append(test_acc)
        fold_f1.append(test_f1)
        fold_class_f1.append(per_class)
        print(
            f"Fold {fold_index} selected epoch {best_epoch} "
            f"(val wF1 {best_val_f1:.3f})  test acc {test_acc:.3f}  test wF1 {test_f1:.3f}"
        )
        del aofl, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print("\n subject-independent 6-fold results")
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
        "utterances": [
            (item["actor"], item["emotion"], item["video"].name, item["audio"].name)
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


pairs = collect_ravdess_pairs(RAVDESS_ROOT)
print(f"RAVDESS speech pairs: {len(pairs)}")
features = load_cached_embeddings(pairs)
if features is None:
    load_pe_encoder()
    features = extract_pe_embeddings(pairs)
    save_embeddings(features, pairs)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
print(
    "Embedding shapes  "
    f"audio {tuple(features['audio'].shape)}  "
    f"visual {tuple(features['visual'].shape)}  "
    f"audio-visual {tuple(features['audiovisual'].shape)}"
)
speaker_independent_aofl(features)
