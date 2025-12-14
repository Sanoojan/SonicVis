#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm

# ---------------- ImageBind imports ----------------
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

# ---------------- Utility Functions ----------------

def load_gt_csv(csv_file):
    df = pd.read_csv(csv_file)
    df['filename'] = df['filename'].str.strip()
    df['description'] = df['description'].astype(str)
    return dict(zip(df['filename'], df['description']))

def get_imagebind_features_batched(modality, inputs, model_bundle, device, batch_size=8):
    model = model_bundle["model"]
    all_feats = []

    for i in tqdm(range(0, len(inputs), batch_size), desc=f"ImageBind {modality}"):
        batch_inputs = inputs[i:i + batch_size]

        if modality == "audio":
            ib_inputs = {ModalityType.AUDIO: data.load_and_transform_audio_data(batch_inputs, device)}
        elif modality == "image":
            ib_inputs = {ModalityType.VISION: data.load_and_transform_vision_data(batch_inputs, device)}
        elif modality == "text":
            ib_inputs = {ModalityType.TEXT: data.load_and_transform_text(batch_inputs, device)}
        else:
            raise ValueError("Unsupported modality")

        with torch.no_grad():
            feats = model(ib_inputs)[list(ib_inputs.keys())[0]]
            feats = feats / feats.norm(dim=1, keepdim=True)
            all_feats.append(feats.cpu())
        del feats, ib_inputs
        torch.cuda.empty_cache()

    return torch.cat(all_feats, dim=0)

def cosine_sim(a, b):
    return (a @ b.T).cpu().numpy()

# ---------------- Main ----------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------- Paths ----------------
    IMAGE_PATHS = {
        "Gemini1": "SD_gemini_audio_prompts",
        "Wavcaps": "SD_Wavcaps_audio_prompts",
        "GT": "SD_GT_prompts",
        "Gemini2": "SD_generated_images_gemini_visual_prompt_engineer_texts",
        "CLAP": "SD_generated_images_CLAP_Diffusion",
    }

    AUDIO_FOLDER = "dataset/Datasets-Audio/ESC-50/ESC-50-master/audio"
    GT_dataset = "dataset/Datasets-Audio/ESC-50/ESC-50-master/meta/esc50.csv"

    # ---------------- Load GT Text ----------------
    gt_dict = load_gt_csv(GT_dataset)
    gt_files = sorted(gt_dict.keys())
    gt_texts = [gt_dict[f] for f in gt_files]

    # ---------------- Load Image paths ----------------
    image_files = {}
    for k, folder in IMAGE_PATHS.items():
        image_files[k] = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.jpeg'))])

    # ---------------- Load Audio paths ----------------
    audio_files = sorted([os.path.join(AUDIO_FOLDER, f) for f in os.listdir(AUDIO_FOLDER) if f.lower().endswith('.wav')])

    # ---------------- Load ImageBind ----------------
    model_bundle = {"model": imagebind_model.imagebind_huge(pretrained=True).to(device)}
    model_bundle["model"].eval()

    # ---------------- Compute embeddings ----------------
    print("Extracting GT text embeddings...")
    gt_feats = get_imagebind_features_batched("text", gt_texts, model_bundle, device, batch_size=32)

    print("Extracting audio embeddings...")
    audio_feats = get_imagebind_features_batched("audio", audio_files, model_bundle, device, batch_size=16)

    image_feats_dict = {}
    for k, files in image_files.items():
        print(f"Extracting image embeddings for {k}...")
        image_feats_dict[k] = get_imagebind_features_batched("image", files, model_bundle, device, batch_size=32)

    # ---------------- Compute Cosine Similarities ----------------
    results_file = "image_audio_text_similarity_stats.txt"
    with open(results_file, "w") as f:
        f.write("==== Image vs GT Text / Audio Similarities ====\n\n")
        for k, img_feats in image_feats_dict.items():
            # Image vs GT text
            sim_img_text = cosine_sim(img_feats, gt_feats)
            sim_diag_text = sim_img_text.diagonal()
            f.write(f"{k} vs GT Text -> Mean: {np.mean(sim_diag_text):.4f}, Std: {np.std(sim_diag_text):.4f}\n")
            print(f"{k} vs GT Text -> Mean: {np.mean(sim_diag_text):.4f}, Std: {np.std(sim_diag_text):.4f}")

            # Image vs Audio
            sim_img_audio = cosine_sim(img_feats, audio_feats)
            sim_diag_audio = sim_img_audio.diagonal()
            f.write(f"{k} vs Audio -> Mean: {np.mean(sim_diag_audio):.4f}, Std: {np.std(sim_diag_audio):.4f}\n")
            print(f"{k} vs Audio -> Mean: {np.mean(sim_diag_audio):.4f}, Std: {np.std(sim_diag_audio):.4f}")

if __name__ == "__main__":
    main()