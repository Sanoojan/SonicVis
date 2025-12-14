import os
import random
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib.font_manager as fm

# ============================================================
# CONFIG
# ============================================================

NUM_SAMPLES = 7
MAX_CHARS = 80  # truncate captions
SEED = 52

# Images you want to show (exact filenames)
SELECTED = [
    "1-61212-A-32.png",
    "1-172649-F-40.png",
    "1-211527-B-20.png",
    "1-36164-B-26.png",
    "2-39443-B-19.png",
]

ROW_WINNERS = [1, 5, 5, 5, 1, 5, 2, 3, 4, 5]  # 1-indexed
WINNER_ICON_PATH = "winner_cup.png"

# Order matters (columns)
MODELS = [
    "GT",
    "CLAP",
    "WavCaps",
    "Gemini_1",     # Gemini audio prompts
    "Gemini_full"   # new Gemini full column
]

# Image folders (exact filenames)
IMAGE_FOLDERS = {
    "GT": "SD_GT_prompts",
    "CLAP": "SD_generated_images_CLAP_Diffusion",
    "WavCaps": "SD_Wavcaps_audio_prompts",
    "Gemini_1": "SD_gemini_audio_prompts",
    "Gemini_full": "Gemini_generated_images"
}

# Caption files (txt or csv)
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
            captions[row["filename"]] = str(row["description"])
    else:
        with open(path, "r") as f:
            for line in f:
                k, v = line.strip().split("\t", 1)
                captions[k] = v
    return captions

def truncate_text(text, max_chars=80):
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."

def filter_existing_files(selected, image_folders):
    """
    Keep only images that exist in ALL folders
    """
    filtered = []
    for fname in selected:
        exists_in_all = all(os.path.exists(os.path.join(folder, fname)) for folder in image_folders.values())
        if exists_in_all:
            filtered.append(fname)
        else:
            print(f"Warning: {fname} missing in some folders, skipping...")
    return filtered

# ============================================================
# MAIN
# ============================================================

def main():
    random.seed(SEED)
    winner_icon = Image.open(WINNER_ICON_PATH).convert("RGBA")
    captions = {k: load_captions(v) for k, v in CAPTION_FILES.items()}

    # Filter SELECTED for files that exist in all folders
    selected = filter_existing_files(SELECTED, IMAGE_FOLDERS)
    assert len(selected) > 0, "No selected images exist in all folders!"

    NUM_ROWS = len(selected)

    fig, axes = plt.subplots(
        nrows=NUM_ROWS,
        ncols=len(MODELS),
        figsize=(3.0 * len(MODELS), 2.8 * NUM_ROWS)
    )

    if NUM_ROWS == 1:
        axes = axes[None, :]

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
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
            ax.set_aspect("auto")
            ax.axis("off")

            caption = captions[model].get(wav_name, "")
            caption = truncate_text(caption, MAX_CHARS)
            wrapped = "\n".join(textwrap.wrap(caption, width=42))

            ax.text(
                0.5, 0.02,
                wrapped,
                fontsize=9,
                ha="center",
                va="bottom",
                transform=ax.transAxes,
                bbox=dict(
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="none",
                    pad=2
                )
            )

            if col == winner_col:
                ax.imshow(
                    winner_icon,
                    extent=(0.78, 0.98, 0.78, 0.98),
                    transform=ax.transAxes,
                    zorder=10
                )

    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.92,
        bottom=0.02,
        wspace=0.0,
        hspace=0.0
    )

    plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative grid to {SAVE_PATH}")

if __name__ == "__main__":
    main()