#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from transformers import CLIPTokenizer, CLIPTextModel

# ---------------- ImageBind imports ----------------
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

# ---------------- Utility Functions ----------------

def load_gt_csv(csv_file):
    df = pd.read_csv(csv_file)
    df['filename'] = df['filename'].str.strip()
    return dict(zip(df['filename'], df['description']))

def load_clap_txt(txt_file):
    file_to_text = {}
    with open(txt_file, "r") as f:
        for line in f:
            wav, cap = line.strip().split("\t")
            file_to_text[wav.strip()] = cap.strip()
    return file_to_text

def align_by_filename(gt_dict, clap_dict):
    """Return common filenames, GT list, CLAP list in aligned order."""
    common = sorted(set(gt_dict.keys()) & set(clap_dict.keys()))
    gt_list = [gt_dict[f] for f in common]
    clap_list = [clap_dict[f] for f in common]
    return common, gt_list, clap_list

# ---------------- Model Loaders ----------------

def load_model(model_type, device):
    if model_type == "clip":
        tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        model.eval()
        return {"tokenizer": tokenizer, "model": model}

    elif model_type == "imagebind":
        model = imagebind_model.imagebind_huge(pretrained=True)
        model.to(device)
        model.eval()
        return {"model": model}
    else:
        raise ValueError("Unknown model type")

# ---------------- Feature Extraction ----------------

def get_features(model_type, modality, inputs, model_bundle, device):
    if model_type == "clip":
        assert modality == "text", "CLIP supports text only in this setup"
        tokenizer = model_bundle["tokenizer"]
        model = model_bundle["model"]

        tokens = tokenizer(inputs, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = model(**tokens).pooler_output
        feats = feats / feats.norm(dim=1, keepdim=True)
        return feats

    elif model_type == "imagebind":
        model = model_bundle["model"]
        if modality == "text":
            ib_inputs = {ModalityType.TEXT: data.load_and_transform_text(inputs, device)}
        elif modality == "audio":
            ib_inputs = {ModalityType.AUDIO: data.load_and_transform_audio_data(inputs, device)}
        elif modality == "image":
            ib_inputs = {ModalityType.VISION: data.load_and_transform_vision_data(inputs, device)}
        else:
            raise ValueError("Invalid modality")
        with torch.no_grad():
            embeddings = model(ib_inputs)
        feats = embeddings[list(ib_inputs.keys())[0]]
        feats = feats / feats.norm(dim=1, keepdim=True)
        return feats
    else:
        raise ValueError("Unknown model type")
    
def get_imagebind_features_batched(
    modality,
    inputs,
    model_bundle,
    device,
    batch_size=8
):
    """
    modality: 'audio' | 'image' | 'text'
    inputs: list of paths (audio/image) or list of strings (text)
    """
    model = model_bundle["model"]
    all_feats = []

    for i in tqdm(range(0, len(inputs), batch_size), desc=f"ImageBind {modality}"):
        batch_inputs = inputs[i:i + batch_size]

        if modality == "audio":
            ib_inputs = {
                ModalityType.AUDIO: data.load_and_transform_audio_data(
                    batch_inputs, device
                )
            }
        elif modality == "image":
            ib_inputs = {
                ModalityType.VISION: data.load_and_transform_vision_data(
                    batch_inputs, device
                )
            }
        elif modality == "text":
            ib_inputs = {
                ModalityType.TEXT: data.load_and_transform_text(
                    batch_inputs, device
                )
            }
        else:
            raise ValueError("Unsupported modality")

        with torch.no_grad():
            feats = model(ib_inputs)[list(ib_inputs.keys())[0]]

        feats = feats / feats.norm(dim=1, keepdim=True)

        # 🚨 IMPORTANT: move to CPU immediately
        all_feats.append(feats.cpu())

        # Free GPU memory
        del feats, ib_inputs
        torch.cuda.empty_cache()

    return torch.cat(all_feats, dim=0)

# ---------------- Similarity ----------------

def cosine_sim(a, b):
    a=a.to("cpu")
    b=b.to("cpu")
    return (a @ b.T).cpu().numpy()

# ---------------- Retrieval / Metrics ----------------

def compute_metrics(gt_feats, cap_feats):
    sim_matrix = torch.matmul(gt_feats, cap_feats.T).cpu().numpy()

    # Matching accuracy (GT[i] closest to CAP[i])
    pred = np.argmax(sim_matrix, axis=1)
    correct = np.sum(pred == np.arange(len(pred)))
    matching_acc = correct / len(pred)

    # Recall@K
    def recall_at_k(sim_matrix, k):
        top_k = np.argsort(-sim_matrix, axis=1)[:, :k]
        matches = np.any(top_k == np.arange(len(sim_matrix))[:, None], axis=1)
        return matches.mean()
    
    recalls = {k: recall_at_k(sim_matrix, k) for k in [1,5,10,20,50]}

    # Rank metrics
    gt_to_cap_rank = np.argsort(-sim_matrix, axis=1)
    gt_ranks = np.where(gt_to_cap_rank == np.arange(len(sim_matrix))[:, None])[1]

    cap_to_gt_rank = np.argsort(-sim_matrix.T, axis=1)
    cap_ranks = np.where(cap_to_gt_rank == np.arange(len(sim_matrix))[:, None])[1]

    return sim_matrix, matching_acc, recalls, gt_ranks, cap_ranks

# ---------------- Visualization ----------------

def plot_histogram(sim_vector, save_path):
    plt.figure(figsize=(8,6))
    plt.hist(sim_vector, bins=40)
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.title("Similarity distribution")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_pca(gt_feats, cap_feats, save_path):
    from sklearn.decomposition import PCA
    all_feats = np.vstack([gt_feats.cpu().numpy(), cap_feats.cpu().numpy()])
    two_d = PCA(n_components=2).fit_transform(all_feats)
    n = len(gt_feats)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CAP", alpha=0.6)
    plt.legend()
    plt.title("PCA Clustering")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_tsne(gt_feats, cap_feats, save_path):
    from sklearn.manifold import TSNE
    all_feats = np.vstack([gt_feats.cpu().numpy(), cap_feats.cpu().numpy()])
    two_d = TSNE(n_components=2, perplexity=30, learning_rate=200, max_iter=2000).fit_transform(all_feats)
    n = len(gt_feats)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CAP", alpha=0.6)
    plt.legend()
    plt.title("t-SNE Clustering")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_umap(gt_feats, cap_feats, save_path):
    import umap
    all_feats = np.vstack([gt_feats.cpu().numpy(), cap_feats.cpu().numpy()])
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=42)
    two_d = reducer.fit_transform(all_feats)
    n = len(gt_feats)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CAP", alpha=0.6)
    plt.legend()
    plt.title("UMAP Clustering")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ---------------- Main Script ----------------

def main():
    # ---------------- Config ----------------
    # ESC-50
    # GT_dataset="dataset/Datasets-Audio/ESC-50/ESC-50-master/meta/esc50.csv"
    # Gemini_cap_1="Audio_descriptions/Gemini_audio_prompts.csv"
    # Gemini_cap_2="Audio_descriptions/Gemini_audio_visual_descriptions_full.csv"
    # Wavcaps="Audio_descriptions/esc50_captions_Wavcaps.csv"
    # clap="Audio_descriptions/audio_captions_CLAP.txt"
    
    # IMAGE_FOLDER = None  # Set to folder path if comparing images
    # AUDIO_FOLDER = "dataset/Datasets-Audio/ESC-50/ESC-50-master/audio"
    
    # VGGSound
    GT_dataset="dataset/Datasets-Audio/VGG/vggsound_processed/meta_data.csv"
    Gemini_cap_1="Audio_descriptions/Gemini_capt1_audio_prompts_VGG.csv"
    Gemini_cap_2="Audio_descriptions/Gemini_capt2_audio_prompts_VGG.csv"
    Wavcaps="Audio_descriptions/vgg_captions_Wavcaps.csv"
    clap="Audio_descriptions/VGG_CLAP.txt"
    
    IMAGE_FOLDER = None  # Set to folder path if comparing images
    AUDIO_FOLDER = "dataset/Datasets-Audio/VGG/vggsound_processed/audio_wav"
    
    for GT_TEXTS_FILE, CAP_TEXTS_FILE,MODEL_TYPE in [  
        (GT_dataset, Gemini_cap_1, "clip"),
        (GT_dataset, Gemini_cap_2, "clip"),
        (GT_dataset, Wavcaps, "clip"),
        (GT_dataset, clap, "clip"),
        (Gemini_cap_1, Gemini_cap_2, "clip"),
        (Gemini_cap_1, Wavcaps, "clip"),
        (Gemini_cap_1, clap, "clip"),
        (Gemini_cap_2, Wavcaps, "clip"),
        (Gemini_cap_2, clap, "clip"),
        (GT_dataset, Gemini_cap_1, "imagebind"),
        (GT_dataset, Gemini_cap_2, "imagebind"),
        (GT_dataset, Wavcaps, "imagebind"),
        (GT_dataset, clap, "imagebind"),
        (Gemini_cap_1, Gemini_cap_2, "imagebind"),
        (Gemini_cap_1, Wavcaps, "imagebind"),
        (Gemini_cap_1, clap, "imagebind"),
        (Gemini_cap_2, Wavcaps, "imagebind"),
        (Gemini_cap_2, clap, "imagebind"),
        (GT_dataset,GT_dataset,"imagebind")
    ]:
        print(f"==== Comparing GT: {GT_TEXTS_FILE} with CAP: {CAP_TEXTS_FILE} with MODEL_TYPE: {MODEL_TYPE} ====")
    
     #
    
    
        
        
        VIS_DIR = "visualization/{}_vs_{}_{}".format(
            os.path.basename(GT_TEXTS_FILE).replace('.csv','').replace('.txt',''),
            os.path.basename(CAP_TEXTS_FILE).replace('.csv','').replace('.txt',''),
            MODEL_TYPE
        )
        save_txt=os.path.join(VIS_DIR, "similarity_stats.txt")
        os.makedirs(VIS_DIR, exist_ok=True)

        # ---------------- Load GT / Captions ----------------
        
        gt_dict = load_gt_csv(GT_TEXTS_FILE) if GT_TEXTS_FILE.endswith('.csv') else load_clap_txt(GT_TEXTS_FILE)
        cap_dict = load_gt_csv(CAP_TEXTS_FILE) if CAP_TEXTS_FILE.endswith('.csv') else load_clap_txt(CAP_TEXTS_FILE)
        filenames, gt_list, cap_list = align_by_filename(gt_dict, cap_dict)
        print(f"Matched {len(filenames)} files.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_bundle = load_model(MODEL_TYPE, device)

        # ---------------- Feature Extraction ----------------
        print("Extracting text features...")
        gt_feats = get_features(MODEL_TYPE, "text", gt_list, model_bundle, device)
        cap_feats = get_features(MODEL_TYPE, "text", cap_list, model_bundle, device)

        # ---------------- Optional Audio Features ----------------
        if AUDIO_FOLDER is not None and MODEL_TYPE == "imagebind":
            audio_paths = [os.path.join(AUDIO_FOLDER, f) for f in filenames]

            print("Extracting audio features (batched)...")
            audio_feats = get_imagebind_features_batched(
                modality="audio",
                inputs=audio_paths,
                model_bundle=model_bundle,
                device=device,
                batch_size=16  # 🔴 tune this (4, 8, 16)
            )
            cap_feats = cap_feats.cpu()
            sim_audio_text = cosine_sim(audio_feats, cap_feats)
            sim_audio_text = sim_audio_text.diagonal()
            with open(save_txt, "a") as f:
                f.write("\n==== AUDIO-TEXT SIMILARITY ====\n")
                f.write(f"Mean similarity: {np.mean(sim_audio_text)}\n")
                f.write(f"Std: {np.std(sim_audio_text)}\n")
                f.write(f"Min: {np.min(sim_audio_text)}\n")
                f.write(f"Max: {np.max(sim_audio_text)}\n")

            print("Audio-Text similarity mean:", np.mean(sim_audio_text))

        # ---------------- Optional Image Features ----------------
        if IMAGE_FOLDER is not None and MODEL_TYPE == "imagebind":
            image_paths = [
                os.path.join(IMAGE_FOLDER, f.replace(".wav", ".jpg"))
                for f in filenames
            ]

            print("Extracting image features (batched)...")
            image_feats = get_imagebind_features_batched(
                modality="image",
                inputs=image_paths,
                model_bundle=model_bundle,
                device=device,
                batch_size=16  # images are lighter than audio
            )

            sim_img_text = cosine_sim(image_feats, cap_feats)
            sim_img_text = sim_img_text.diagonal()
            with open(save_txt, "a") as f:
                f.write("\n==== IMAGE-TEXT SIMILARITY ====\n")
                f.write(f"Mean similarity: {np.mean(sim_img_text)}\n")
                f.write(f"Std: {np.std(sim_img_text)}\n")
                f.write(f"Min: {np.min(sim_img_text)}\n")
                f.write(f"Max: {np.max(sim_img_text)}\n")

            print("Image-Text similarity mean:", np.mean(sim_img_text))

            if AUDIO_FOLDER is not None:
                sim_audio_image = cosine_sim(audio_feats, image_feats)

                with open(save_txt, "a") as f:
                    f.write("\n==== AUDIO-IMAGE SIMILARITY ====\n")
                    f.write(f"Mean similarity: {np.mean(sim_audio_image)}\n")
                    f.write(f"Std: {np.std(sim_audio_image)}\n")
                    f.write(f"Min: {np.min(sim_audio_image)}\n")
                    f.write(f"Max: {np.max(sim_audio_image)}\n")

                print("Audio-Image similarity mean:", np.mean(sim_audio_image))

        # ---------------- Compute Similarity Metrics ----------------
        sim_vector = cosine_sim(gt_feats, cap_feats)

        # save basic stats
        sim_vector = sim_vector.diagonal()
        with open(save_txt, "w") as f:
            f.write("==== BASIC STATISTICS ====\n")
            f.write(f"Mean similarity: {np.mean(sim_vector)}\n")
            f.write(f"Std: {np.std(sim_vector)}\n")
            f.write(f"Min: {np.min(sim_vector)}\n")
            f.write(f"Max: {np.max(sim_vector)}\n")
        print("Mean similarity:", np.mean(sim_vector))
        print("Std:", np.std(sim_vector))
        print("Min:", np.min(sim_vector))
        print("Max:", np.max(sim_vector))

        gt_feats = gt_feats.cpu()
        cap_feats = cap_feats.cpu()
        sim_matrix, matching_acc, recalls, gt_ranks, cap_ranks = compute_metrics(gt_feats, cap_feats)
        
        with open(save_txt, "a") as f:
            f.write("\n==== MATCHING METRICS ====\n")
            f.write(f"Matching Accuracy: {matching_acc}\n")
            f.write("\nRecall@K:\n")
            for k,v in recalls.items():
                f.write(f"  Recall@{k}: {v:.4f}\n")
        print("Matching Accuracy:", matching_acc)
        for k,v in recalls.items():
            print(f"Recall@{k}: {v:.4f}")

        # ---------------- Visualizations ----------------
        # print("Plotting histogram...")
        # plot_histogram(sim_vector, os.path.join(VIS_DIR,"similarity_histogram.png"))
        # print("Plotting PCA...")
        # plot_pca(gt_feats, cap_feats, os.path.join(VIS_DIR,"pca_cluster.png"))
        # print("Plotting t-SNE...")
        # plot_tsne(gt_feats, cap_feats, os.path.join(VIS_DIR,"tsne_cluster.png"))
        # print("Plotting UMAP...")
        # plot_umap(gt_feats, cap_feats, os.path.join(VIS_DIR,"umap_cluster.png"))

if __name__ == "__main__":
    main()