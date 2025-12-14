import os
import random
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# ================= CONFIG =================
NUM_SAMPLES = 8
MAX_CHARS = 80
SEED = 51
ROW_WINNERS = [6,3,4,3,6,2,6,3]  # 1-indexed
WINNER_ICON_PATH = "winner_cup.png"

SELECTED=[
    "1-61252-A-11.png",
    "4-165823-A-41.png",
    "1-61212-A-32.png",
    "1-172649-F-40.png",
    "1-211527-B-20.png",
    "1-36164-B-26.png",
    "2-39443-B-19.png",
    "4-99644-D-4.png",
]

MODELS = ["GT", "CLAP", "WavCaps", "Gemini_1","Gemini_2", "Gemini_full"]

IMAGE_FOLDERS = {
    "GT": "SD_GT_prompts",
    "CLAP": "SD_generated_images_CLAP_Diffusion",
    "WavCaps": "SD_Wavcaps_audio_prompts",
    "Gemini_1": "SD_gemini_audio_prompts",
    "Gemini_2": "SD_generated_images_gemini_visual_prompt_engineer_texts",
    "Gemini_full": "Gemini_generated_images",
}

CAPTION_FILES = {
    "GT": "dataset/Datasets-Audio/ESC-50/ESC-50-master/meta/esc50.csv",
    "CLAP": "Audio_descriptions/audio_captions_CLAP.txt",
    "WavCaps": "Audio_descriptions/esc50_captions_Wavcaps.csv",
    "Gemini_1": "Audio_descriptions/Gemini_audio_prompts.csv",
    "Gemini_2": "Audio_descriptions/Gemini_audio_visual_descriptions_full.csv",
    "Gemini_full": "Audio_descriptions/Gemini_audio_visual_descriptions_full.csv",
}

SAVE_PATH = "qualitative_image_caption_grid_fixed.png"

# ================= UTILITIES =================
def load_captions(path):
    captions = {}
    if path.endswith(".csv"):
        df = pd.read_csv(path)
        # assumes columns: filename, description
        for _, row in df.iterrows():
            captions[str(row["filename"])] = str(row["description"])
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

def get_common_filenames(folders):
    files = None
    for folder in folders.values():
        imgs = {
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        }
        files = imgs if files is None else files & imgs
    return sorted(list(files))

# ================= MAIN =================
def main():
    random.seed(SEED)

    winner_icon = Image.open(WINNER_ICON_PATH).convert("RGBA")
    winner_img = OffsetImage(winner_icon, zoom=0.12)

    captions = {k: load_captions(v) for k, v in CAPTION_FILES.items()}
    filenames = get_common_filenames(IMAGE_FOLDERS)

    if len(filenames) < NUM_SAMPLES:
        raise ValueError("Not enough common images")

    selected = SELECTED if SELECTED else random.sample(filenames, NUM_SAMPLES)

    fig = plt.figure(figsize=(3 * len(MODELS), 2.8 * NUM_SAMPLES))

    # Add column titles at the top
    for col_idx, model in enumerate(MODELS):
        fig.text(
            (col_idx + 0.5) / len(MODELS),
            0.95,  # top of figure
            model,
            fontsize=20,
            fontweight="bold",
            ha="center",
            va="center"
        )

    for row_idx, fname in enumerate(selected):
        wav_name = fname.replace(".jpg", ".wav").replace(".png", ".wav")
        winner_col = ROW_WINNERS[row_idx] - 1

        for col_idx, model in enumerate(MODELS):
            ax = fig.add_subplot(
                NUM_SAMPLES, len(MODELS), row_idx * len(MODELS) + col_idx + 1
            )

            img_path = os.path.join(IMAGE_FOLDERS[model], fname)
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path).convert("RGB")
                except Exception as e:
                    print(f"Failed to load {img_path}: {e}")
                    img = Image.new("RGB", (256, 256), (200, 200, 200))
            else:
                print(f"Missing image: {img_path}")
                img = Image.new("RGB", (256, 256), (200, 200, 200))

            ax.imshow(np.array(img))
            ax.axis("off")
            ax.set_aspect("auto")

            caption = captions[model].get(wav_name, "")
            wrapped = "\n".join(
                textwrap.wrap(truncate_text(caption, MAX_CHARS), width=42)
            )
            ax.text(
                0.5,
                0.02,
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
                ),
            )

            if col_idx == winner_col:
                ab = AnnotationBbox(
                    winner_img,
                    (0.9, 0.9),
                    xycoords="axes fraction",
                    frameon=False,
                    zorder=10,
                )
                ax.add_artist(ab)

    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.92,
        bottom=0.02,
        wspace=0.0,
        hspace=0.0,
    )
    plt.savefig(SAVE_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved grid to {SAVE_PATH}")

if __name__ == "__main__":
    main()