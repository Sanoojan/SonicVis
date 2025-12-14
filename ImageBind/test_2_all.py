import os
import glob
import torch
import numpy as np
from math import ceil
from diffusers import StableDiffusionPipeline
from transformers import CLIPTokenizer, CLIPTextModel
from imagebind.models import imagebind_huge
from imagebind.models.imagebind_model import ModalityType
from imagebind import data
from sklearn.neighbors import NearestNeighbors

# -----------------------------------------
# CONFIG
# -----------------------------------------
AUDIO_FOLDER = "dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/"
OUTPUT_IMAGE_FOLDER = "generated_images_from_imagebind"
CAPTION_BANK_FILE = "caption_bank.txt"   # text file with many captions

MODEL_ID = "runwayml/stable-diffusion-v1-5"
BATCH_SIZE = 12
GUIDANCE = 7.5
NUM_STEPS = 40
SEED = 123
# -----------------------------------------


# -------------------------------------------------
# Load caption bank & precompute CLIP embeddings
# -------------------------------------------------
def load_caption_bank(tokenizer, text_encoder, device):
    print("Loading caption bank...")
    with open(CAPTION_BANK_FILE, "r") as f:
        captions = [line.strip() for line in f]

    print("Encoding caption bank with CLIP...")
    tokens = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        text_embeds = text_encoder(**tokens).last_hidden_state[:, 0, :]   # CLS token

    return captions, text_embeds.detach().cpu().numpy()


# -------------------------------------------------
# Convert ImageBind embedding → best caption (nearest neighbor)
# -------------------------------------------------
def embedding_to_caption(ib_emb, nn_model, caption_bank):
    ib_emb = ib_emb.cpu().numpy().reshape(1, -1)
    idx = nn_model.kneighbors(ib_emb, return_distance=False)[0][0]
    return caption_bank[idx]


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------------------------------
    # Load ImageBind
    # -------------------------------------------------
    print("Loading ImageBind...")
    model = imagebind_huge(pretrained=True)
    model.eval().to(device)

    # -------------------------------------------------
    # Collect audio files
    # -------------------------------------------------
    file_paths = sorted(glob.glob(os.path.join(AUDIO_FOLDER, "*.wav")))
    print(f"Found {len(file_paths)} audio files.")

    # -------------------------------------------------
    # Load CLIP text model (for caption bank encoding)
    # -------------------------------------------------
    print("Loading CLIP tokenizer + text encoder...")
    pipe_sd = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, 
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    tokenizer = pipe_sd.tokenizer
    text_encoder = pipe_sd.text_encoder
    hidden_size = text_encoder.config.hidden_size

    # -------------------------------------------------
    # Load caption bank
    # -------------------------------------------------
    caption_bank, caption_bank_emb = load_caption_bank(tokenizer, text_encoder, device)
    nn_model = NearestNeighbors(n_neighbors=1).fit(caption_bank_emb)

    # -------------------------------------------------
    # Output folder
    # -------------------------------------------------
    os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)

    # -------------------------------------------------
    # Iterate audio in batches
    # -------------------------------------------------
    num_batches = ceil(len(file_paths) / BATCH_SIZE)
    generator = torch.Generator(device=device).manual_seed(SEED)

    for b in range(num_batches):

        start = b * BATCH_SIZE
        end = min((b + 1) * BATCH_SIZE, len(file_paths))
        batch_files = file_paths[start:end]

        print(f"[Batch {b+1}/{num_batches}] Loading audio and encoding...")

        ib_inputs = {
            ModalityType.AUDIO: data.load_and_transform_audio_data(batch_files, device)
        }

        with torch.no_grad():
            embeddings = model(ib_inputs)
            audio_emb = embeddings[ModalityType.AUDIO]    # (B, 1024) or (B, 2048)

        # -------------------------------------------------
        # Convert embeddings → captions
        # -------------------------------------------------
        batch_captions = []
        for i in range(audio_emb.shape[0]):
            cap = embedding_to_caption(audio_emb[i], nn_model, caption_bank)
            batch_captions.append(cap)

        print("Generated captions:")
        for c in batch_captions:
            print("  -", c)

        # -------------------------------------------------
        # Generate images with Stable Diffusion
        # -------------------------------------------------
        with torch.autocast(device_type="cuda" if device=="cuda" else "cpu"):
            out = pipe_sd(
                batch_captions,
                num_inference_steps=NUM_STEPS,
                guidance_scale=GUIDANCE,
                generator=generator,
            )

        for i, img in enumerate(out.images):
            base = os.path.splitext(os.path.basename(batch_files[i]))[0]
            save_path = os.path.join(OUTPUT_IMAGE_FOLDER, base + ".png")
            img.save(save_path)

        print(f"Saved {len(out.images)} images.")

    print("Done!")
    print(f"Images stored in: {OUTPUT_IMAGE_FOLDER}")


if __name__ == "__main__":
    main()