import os
import random
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# ============================================================
# CONFIG
# ============================================================

NUM_SAMPLES = 7
MAX_CHARS = 80  # truncate captions
SEED = 52
ROW_WINNERS = [1, 5, 5, 5, 1, 5, 2]  # must match NUM_SAMPLES

#    # "1-61252-A-11.png",
#     # "4-165823-A-41.png",
#     "1-61212-A-32.png",
#     "1-172649-F-40.png",
#     "1-211527-B-20.png",
#     "1-36164-B-26.png",
#     "2-39443-B-19.png",
#     # "4-99644-D-4.png",
#     # "4-156843-A-21.png"

SELECTED = [
    "1-61212-A-32.png",
    "1-172649-F-40.png",
    "1-211527-B-20.png",
    "1-36164-B-26.png",
    "2-39443-B-19.png",
    "4-99644-D-4.png",
    "4-156843-A-21.png"
]
WINNER_ICON_PATH = "winner_cup.png"

# Columns
MODELS = [
    "GT",
    "CLAP",
    "WavCaps",
    "Gemini_1",
    "Gemini_full"
]

# Image folders
IMAGE_FOLDERS = {
    "GT": "SD_GT_prompts",
    "CLAP": "SD_generated_images_CLAP_Diffusion",
    "WavCaps": "SD_Wavcaps_audio_prompts",
    "Gemini_1": "SD_gemini_audio_prompts",
    "Gemini_full": "Gemini_generated_images"
}

# Caption files
CAPTION_FILES = {
    "GT": "dataset/Datasets-Audio/ESC-50/ESC-50-master/meta/esc50.csv",
    "CLAP": "Audio_descriptions/audio_captions_CLAP.txt",
    "WavCaps": "Audio_descriptions/esc50_captions_Wavcaps.csv",
    "Gemini_1": "Audio_descriptions/Gemini_audio_prompts.csv",
    "Gemini_full": "Audio_descriptions/Gemini_audio_visual_descriptions_full.csv"
}

SAVE_PATH = "qualitative_image_caption_grid.png"

# ============================================================
# UTILITIES
# ============================================================

def load_captions(path):
    captions = {}
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            captions[row["filename"].lower()] = str(row["description"])
    else:
        with open(path, "r") as f:
            for line in f:
                k, v = line.strip().split("\t", 1)
                captions[k.lower()] = v
    return captions

def truncate_text(text, max_chars=80):
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."

def get_common_filenames(image_folders):
    files = None
    for folder in image_folders.values():
        imgs = {f.lower() for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))}
        files = imgs if files is None else files & imgs
    return sorted(list(files))

# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(SEED)
    winner_icon = Image.open(WINNER_ICON_PATH).convert("RGBA")
    captions = {k: load_captions(v) for k, v in CAPTION_FILES.items()}

    filenames = get_common_filenames(IMAGE_FOLDERS)
    selected = [f.lower() for f in SELECTED] if SELECTED else random.sample(filenames, NUM_SAMPLES)
    assert len(selected) == NUM_SAMPLES, "SELECTED does not match NUM_SAMPLES"

    # Figure layout
    fig, axes = plt.subplots(
        nrows=NUM_SAMPLES,
        ncols=len(MODELS),
        figsize=(3.0 * len(MODELS), 2.8 * NUM_SAMPLES)
    )
    # Always 2D axes
    if NUM_SAMPLES == 1:
        axes = axes[np.newaxis, :]
    if len(MODELS) == 1:
        axes = axes[:, np.newaxis]

    # Column titles
    for col, model in enumerate(MODELS):
        axes[0, col].set_title(model, fontsize=14, fontweight="bold", pad=6)

    # Populate grid
    for row, fname in enumerate(selected):
        wav_name = fname.replace(".jpg", ".wav").replace(".png", ".wav")
        winner_col = ROW_WINNERS[row] - 1

        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            img_path = os.path.join(IMAGE_FOLDERS[model], fname)
            # Safe loading
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"Warning: failed to load {img_path}: {e}")
                img = Image.new("RGB", (256, 256), (200, 200, 200))  # gray placeholder

            ax.imshow(img)
            ax.set_aspect("auto")
            ax.axis("off")

            # Caption
            caption = captions[model].get(wav_name.lower(), "")
            caption = truncate_text(caption, MAX_CHARS)
            wrapped = "\n".join(textwrap.wrap(caption, width=42))
            ax.text(
                0.5, 0.02,
                wrapped,
                fontsize=9,
                ha="center",
                va="bottom",
                transform=ax.transAxes,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2)
            )

            # Winner icon
            if col == winner_col:
                ax.imshow(
                    winner_icon,
                    extent=(0.78, 0.98, 0.78, 0.98),
                    transform=ax.transAxes,
                    zorder=10
                )

    # Remove whitespace
    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.0, hspace=0.0)
    plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative grid to {SAVE_PATH}")

if __name__ == "__main__":
    main()