import os
import glob
import pandas as pd
import torch
from msclap import CLAP
from diffusers import StableDiffusionPipeline
from math import ceil

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
# AUDIO_FOLDER = "dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/"
# CSV_FILE = "dataset/Datasets-Audio/ESC-50/ESC-50-master/meta/esc50.csv" 
AUDIO_FOLDER = "dataset/Datasets-Audio/VGG/vggsound_processed/audio_wav/"
CSV_FILE = "dataset/Datasets-Audio/VGG/vggsound_processed/vggsound_meta.csv"
OUTPUT_CAPTION_FILE = "Audio_descriptions/VGG_CLAP.txt"
OUTPUT_IMAGE_FOLDER = "SD_CLAP_VGG_generated_images"
FROM_CSV = True
# OUTPUT_CAPTION_FILE=None


MODEL_ID = "runwayml/stable-diffusion-v1-5"

BATCH_SIZE = 20
NUM_STEPS = 40
GUIDANCE = 7.5
SEED = 123
# --------------------------------------------------

def load_captions_csv(csv_file, audio_folder):
    df = pd.read_csv(csv_file)
    wav_files = [os.path.join(audio_folder, w) for w in df["filename"].tolist()]
    captions = df["description"].tolist()
    return wav_files, captions

def load_captions(caption_file):
    wav_files = []
    captions = []
    with open(caption_file, "r") as f:
        for line in f:
            wav, cap = line.strip().split("\t")
            wav_files.append(wav)
            captions.append(cap)
    return wav_files, captions


def main():

    # --------------------------------------------------
    # Collect WAV files
    # --------------------------------------------------
    file_paths = glob.glob(os.path.join(AUDIO_FOLDER, "*.wav"))
    file_paths.sort()
    print(f"Found {len(file_paths)} audio files.")

    # --------------------------------------------------
    # 1. Either LOAD captions or GENERATE with CLAP
    # --------------------------------------------------
    if OUTPUT_CAPTION_FILE and os.path.exists(OUTPUT_CAPTION_FILE):
        print(f"Caption file found: {OUTPUT_CAPTION_FILE}")
        print("Loading captions from file (skipping CLAP)...")
        
        wav_names, captions = load_captions(OUTPUT_CAPTION_FILE)
        # convert wav names to absolute paths
        file_paths = [os.path.join(AUDIO_FOLDER, w) for w in wav_names]
    elif os.path.exists(CSV_FILE):
        print(f"CSV caption file found: {CSV_FILE}")
        print("Loading cleaned captions (skipping CLAP)...")

        file_paths, captions = load_captions_csv(CSV_FILE, AUDIO_FOLDER)


    else:
        print("No caption file found — running CLAP...")

        print("Loading CLAP model...")
        clap_model = CLAP(version="clapcap", use_cuda=True)

        total = len(file_paths)
        num_batches = ceil(total / BATCH_SIZE)
        captions = []

        for batch_idx in range(num_batches):
            start = batch_idx * BATCH_SIZE
            end = min((batch_idx + 1) * BATCH_SIZE, total)

            batch_files = file_paths[start:end]
            print(f"[CLAP Batch {batch_idx+1}/{num_batches}] {len(batch_files)} audio files")

            batch_caps = clap_model.generate_caption(batch_files)
            captions.extend(batch_caps)

        # Save captions
        print(f"Saving captions to {OUTPUT_CAPTION_FILE}")
        with open(OUTPUT_CAPTION_FILE, "w") as f:
            for wav, cap in zip(file_paths, captions):
                f.write(f"{os.path.basename(wav)}\t{cap}\n")

    # --------------------------------------------------
    # 2. STABLE DIFFUSION (batched)
    # --------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading Stable Diffusion on:", device)

    os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    pipe.enable_attention_slicing()
    # if hasattr(pipe, "enable_xformers_memory_efficient_attention"):
    #     pipe.enable_xformers_memory_efficient_attention()

    generator = torch.Generator(device=device).manual_seed(SEED)

    total = len(captions)
    num_batches = ceil(total / BATCH_SIZE)

    print(f"Generating images in {num_batches} batches...")

    for batch_idx in range(num_batches):
        start = batch_idx * BATCH_SIZE
        end = min((batch_idx + 1) * BATCH_SIZE, total)

        batch_caps = captions[start:end]
        batch_files = file_paths[start:end]

        print(f"[SD Batch {batch_idx+1}/{num_batches}] {len(batch_caps)} prompts")

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            out = pipe(
                batch_caps,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE,
                generator=generator,
            )

        for i, img in enumerate(out.images):
            wav_name = os.path.splitext(os.path.basename(batch_files[i]))[0]
            save_path = os.path.join(OUTPUT_IMAGE_FOLDER, f"{wav_name}.png")
            img.save(save_path)

    print("All done!")
    print(f"Images saved in: {OUTPUT_IMAGE_FOLDER}")
    print(f"Captions saved in: {OUTPUT_CAPTION_FILE}")


if __name__ == "__main__":
    main()