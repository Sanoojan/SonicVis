#!/usr/bin/env python3
# coding: utf-8

import os
import glob
import librosa
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from models.bart_captioning import BartCaptionModel

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
checkpoint_path = "/egr/research-sprintai/baliahsa/projects/CSE902/WavCaps/pretrained_models/audio_encoder/HTSAT_AudioCaps_Spider_48_5.pt"
audio_dir = "/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/VGG/vggsound_processed/audio_wav"
output_csv = "/egr/research-sprintai/baliahsa/projects/CSE902/Audio_descriptions/vgg_captions_Wavcaps.csv"

BATCH_SIZE = 8        # adjust based on GPU memory
SR = 32000

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
cp = torch.load(checkpoint_path, weights_only=False)
config = cp["config"]

device = torch.device(config["device"])

model = BartCaptionModel(config)
model.load_state_dict(cp["model"])
model.to(device)
model.eval()

# --------------------------------------------------
# AUDIO PREPROCESS FUNCTION
# --------------------------------------------------
def preprocess_audio(audio_path):
    waveform, sr = librosa.load(audio_path, sr=SR, mono=True)
    waveform = torch.tensor(waveform)

    if config["audio_encoder_args"]["model_arch"] == "transformer":
        max_length = SR * 10
        if len(waveform) > max_length:
            waveform = waveform[:max_length]
        else:
            waveform = F.pad(waveform, [0, max_length - len(waveform)], "constant", 0.0)
    else:
        max_length = SR * 30
        if len(waveform) > max_length:
            waveform = waveform[:max_length]

    return waveform


# --------------------------------------------------
# LOAD ALL WAV FILES
# --------------------------------------------------
audio_files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
print(f"Found {len(audio_files)} audio files")

results = []

# --------------------------------------------------
# BATCH PROCESSING
# --------------------------------------------------
with torch.no_grad():
    for i in tqdm(range(0, len(audio_files), BATCH_SIZE)):
        batch_files = audio_files[i:i + BATCH_SIZE]

        batch_waveforms = []
        for f in batch_files:
            batch_waveforms.append(preprocess_audio(f))

        batch_waveforms = torch.stack(batch_waveforms).to(device)

        captions = model.generate(
            samples=batch_waveforms,
            num_beams=3
        )

        for fname, caption in zip(batch_files, captions):
            results.append({
                "filename": os.path.basename(fname),
                "description": caption
            })

# --------------------------------------------------
# SAVE TO CSV
# --------------------------------------------------
df = pd.DataFrame(results)
df.to_csv(output_csv, index=False)

print(f"Saved captions to {output_csv}")