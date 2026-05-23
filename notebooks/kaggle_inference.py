# %% [markdown]
# # BirdCLEF 2026 - Kaggle Inference Notebook
#
# This notebook performs inference only. Upload your trained model checkpoint
# as a Kaggle dataset and update the checkpoint path below.
#
# **Requirements:**
# - Model checkpoint uploaded as Kaggle dataset
# - BirdCLEF 2026 competition data attached as input
# - CPU-only, internet disabled, <90 minutes runtime

# %%
from pathlib import Path

import pandas as pd
import timm
import torch
import torchaudio
import torchaudio.transforms as T

# %% [markdown]
# ## Configuration
#
# Update `CHECKPOINT_PATH` to point to your uploaded model checkpoint.
# The default assumes you uploaded it as a dataset named "birdclef2026-baseline-checkpoint".

# %%
# Kaggle paths
DATA_DIR = Path("/kaggle/input/birdclef-2026")
TEST_DIR = DATA_DIR / "test_soundscapes"
CHECKPOINT_PATH = Path(
    "/kaggle/input/models/furkanzmez/"
    "birdclef-2026-efficientnet-b0/pytorch/default/1/baseline.pt"
)
OUTPUT_PATH = Path("submission.csv")

# Audio configuration (must match training)
SAMPLE_RATE = 32000
TARGET_LENGTH = 160000  # 5 seconds at 32kHz
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

# %% [markdown]
# ## Helper Functions

# %%
def mono(waveform: torch.Tensor) -> torch.Tensor:
    """Convert stereo to mono by averaging channels."""
    if waveform.shape[0] > 1:
        return waveform.mean(dim=0, keepdim=True)
    return waveform


def crop_or_pad(waveform: torch.Tensor, target_length: int) -> torch.Tensor:
    """Crop or pad waveform to target length."""
    current_length = waveform.shape[1]
    if current_length > target_length:
        # Center crop
        start = (current_length - target_length) // 2
        return waveform[:, start : start + target_length]
    elif current_length < target_length:
        # Pad with zeros
        pad_length = target_length - current_length
        return torch.nn.functional.pad(waveform, (0, pad_length))
    return waveform


def waveform_to_logmel(waveform: torch.Tensor) -> torch.Tensor:
    """Convert waveform to log-mel spectrogram."""
    mel_transform = T.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    mel = mel_transform(waveform)
    log_mel = torch.log(mel + 1e-9)
    return log_mel


# %% [markdown]
# ## Model Definition

# %%
class BirdCLEFModel(torch.nn.Module):
    """EfficientNet-based model for BirdCLEF classification."""

    def __init__(self, model_name: str, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
        )
        self.feat_dim = int(self.backbone.num_features)
        self.classifier = torch.nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert grayscale to RGB by repeating channels
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = self.backbone.forward_features(x)
        if features.ndim == 4:
            features = features.mean(dim=(2, 3))
        return self.classifier(features)


# %% [markdown]
# ## Load Data Contract

# %%
print(f"Data directory: {DATA_DIR}")
print(f"Checkpoint path: {CHECKPOINT_PATH}")

# Load taxonomy and sample submission
taxonomy = pd.read_csv(DATA_DIR / "taxonomy.csv")
sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

# Extract class columns from taxonomy
class_columns = taxonomy["primary_label"].tolist()
num_classes = len(class_columns)

print(f"Number of classes: {num_classes}")
print(f"Sample submission shape: {sample_submission.shape}")

# Validate sample submission columns
expected_columns = ["row_id"] + class_columns
actual_columns = sample_submission.columns.tolist()
assert actual_columns == expected_columns, "Sample submission columns mismatch!"
print("✓ Data contract validated")

# %% [markdown]
# ## Load Model Checkpoint

# %%
checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)

# Extract model configuration from checkpoint
model_name = checkpoint.get("model_name", "tf_efficientnet_b0_ns")
checkpoint_classes = checkpoint.get("num_classes", num_classes)

assert checkpoint_classes == num_classes, (
    f"Checkpoint classes ({checkpoint_classes}) != taxonomy classes ({num_classes})"
)

# Initialize model and load weights
model = BirdCLEFModel(model_name=model_name, num_classes=num_classes, pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f"✓ Model loaded: {model_name}")
print(f"✓ Checkpoint metrics: {checkpoint.get('metrics', {})}")

# %% [markdown]
# ## Run Inference

# %%
# Get list of test audio files
test_files = sorted(TEST_DIR.glob("*.ogg"))
print(f"Found {len(test_files)} test audio files")

rows = []
total_segments = len(test_files) * 12  # 12 segments per file (5s each)

with torch.inference_mode():
    for file_idx, audio_path in enumerate(test_files):
        # Load audio file
        waveform, sr = torchaudio.load(str(audio_path))
        waveform = mono(waveform)

        # Resample if needed
        if sr != SAMPLE_RATE:
            waveform = T.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(waveform)

        # Process 12 segments (5s each, 0-5, 5-10, ..., 55-60)
        for end_time in range(5, 65, 5):
            start_time = end_time - 5
            row_id = f"{audio_path.stem}_{end_time}"

            # Extract segment
            start_sample = start_time * SAMPLE_RATE
            end_sample = end_time * SAMPLE_RATE
            segment = waveform[:, start_sample:end_sample]

            # Preprocess
            segment = crop_or_pad(segment, TARGET_LENGTH)
            mel = waveform_to_logmel(segment).unsqueeze(0)

            # Predict
            logits = model(mel)
            probs = logits.sigmoid().squeeze(0).cpu().tolist()

            # Build row
            row = {"row_id": row_id}
            for species, prob in zip(class_columns, probs, strict=True):
                row[species] = prob
            rows.append(row)

        # Progress
        processed = (file_idx + 1) * 12
        print(
            f"  Processed {file_idx + 1}/{len(test_files)} files "
            f"({processed}/{total_segments} segments)"
        )

print(f"✓ Inference complete: {len(rows)} rows from {len(test_files)} files")

# %% [markdown]
# ## Build Submission

# %%
# Create submission dataframe from rows
submission = pd.DataFrame(rows)

# Reorder columns to match sample_submission
submission = submission[sample_submission.columns]

# Validate shape
expected_rows = len(test_files) * 12
assert len(submission) == expected_rows, f"Expected {expected_rows} rows, got {len(submission)}"
assert (submission.columns == sample_submission.columns).all(), "Column order mismatch!"

# Write to CSV
submission.to_csv(OUTPUT_PATH, index=False)

print(f"✓ Submission written to: {OUTPUT_PATH}")
print(f"  Shape: {submission.shape}")
print(f"  Files processed: {len(test_files)}")
print("  Segments per file: 12")
print(f"  Total rows: {len(submission)}")
print(f"  Columns: {len(submission.columns)}")
print(f"  First few probabilities:\n{submission.iloc[0, 1:6]}")
