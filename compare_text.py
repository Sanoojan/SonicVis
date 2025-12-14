import os
import pandas as pd
import numpy as np
import torch
from transformers import CLIPTokenizer, CLIPTextModel
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# =====================================================================
#                            LOADING FUNCTIONS
# =====================================================================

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

# =====================================================================
#                        FEATURE EXTRACTION FUNCTIONS
# =====================================================================

def get_text_features(text_list, tokenizer, text_model, device):
    tokens = tokenizer(
        text_list, padding=True, truncation=True,
        max_length=77, return_tensors="pt"
    ).to(device)

    text_model.eval()
    with torch.no_grad():
        outputs = text_model(**tokens)

    # Use pooled output (correct for HF CLIP)
    features = outputs.pooler_output

    # Normalize
    features = features / features.norm(dim=1, keepdim=True)
    return features

def cosine_similarity(a, b):
    return (a * b).sum(dim=1).cpu().numpy()

# =====================================================================
#                       RETRIEVAL & EVALUATION METRICS
# =====================================================================

def compute_metrics(gt_features, clap_features):
    sim_matrix = torch.matmul(gt_features, clap_features.T).cpu().numpy()

    # Matching accuracy (GT[i] closest to CLAP[i])
    pred = np.argmax(sim_matrix, axis=1)
    correct = np.sum(pred == np.arange(len(pred)))
    matching_accuracy = correct / len(pred)

    # Recall@K
    def recall_at_k(sim_matrix, k):
        top_k = np.argsort(-sim_matrix, axis=1)[:, :k]
        matches = np.any(top_k == np.arange(len(sim_matrix))[:, None], axis=1)
        return matches.mean()

    recalls = {k: recall_at_k(sim_matrix, k) for k in [1, 5, 10, 20, 50]}

    # Rank metrics (GT → CLAP)
    gt_to_clap_rank = np.argsort(-sim_matrix, axis=1)
    gt_ranks = np.where(gt_to_clap_rank == np.arange(len(sim_matrix))[:, None])[1]

    # Rank metrics (CLAP → GT)
    clap_to_gt_rank = np.argsort(-sim_matrix.T, axis=1)
    clap_ranks = np.where(clap_to_gt_rank == np.arange(len(sim_matrix))[:, None])[1]

    return sim_matrix, matching_accuracy, recalls, gt_ranks, clap_ranks

# =====================================================================
#                             VISUALIZATION
# =====================================================================

# Make sure the folder exists
VIS_DIR = "visualization/check"
os.makedirs(VIS_DIR, exist_ok=True)

def plot_histogram(sim_vector, save_path=f"{VIS_DIR}/similarity_histogram.png"):
    plt.figure(figsize=(8,6))
    plt.hist(sim_vector, bins=40)
    plt.title("GT–CLAP Similarity Distribution")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_pca(gt_features, clap_features, save_path=f"{VIS_DIR}/pca_cluster.png"):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)

    all_feats = np.vstack([gt_features.cpu().numpy(), clap_features.cpu().numpy()])
    two_d = pca.fit_transform(all_feats)

    n = len(gt_features)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CLAP", alpha=0.6)
    plt.legend()
    plt.title("PCA Clustering of GT vs CLAP")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_tsne(gt_features, clap_features, save_path=f"{VIS_DIR}/tsne_cluster.png"):
    from sklearn.manifold import TSNE
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        max_iter=2000
    )

    all_feats = np.vstack([gt_features.cpu().numpy(), clap_features.cpu().numpy()])
    two_d = tsne.fit_transform(all_feats)

    n = len(gt_features)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CLAP", alpha=0.6)
    plt.legend()
    plt.title("t-SNE Clustering of GT vs CLAP")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    
def plot_umap(gt_features, clap_features, save_path=f"{VIS_DIR}/umap_cluster.png"):
    import umap
    import matplotlib.pyplot as plt
    import numpy as np

    # Convert to numpy if tensors
    all_feats = np.vstack([gt_features.cpu().numpy(), clap_features.cpu().numpy()])

    # UMAP projection
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,   # similar to perplexity in t-SNE
        min_dist=0.1,     # controls tightness of clusters
        metric='euclidean',
        random_state=42
    )
    two_d = reducer.fit_transform(all_feats)

    n = len(gt_features)
    plt.figure(figsize=(8,6))
    plt.scatter(two_d[:n,0], two_d[:n,1], s=10, label="GT", alpha=0.6)
    plt.scatter(two_d[n:,0], two_d[n:,1], s=10, label="CLAP", alpha=0.6)
    plt.legend()
    plt.title("UMAP Clustering of GT vs CLAP")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# =====================================================================
#                                   MAIN
# =====================================================================

def main():
    GT_TEXTS_FILE = "Audio_descriptions/audio_prompts.csv"
    CLAP_TEXTS_FILE = "Audio_descriptions/audio_prompts.csv"

    # Load captions
    gt_dict = load_gt_csv(GT_TEXTS_FILE)
    clap_dict = load_clap_txt(CLAP_TEXTS_FILE)

    filenames, gt_list, clap_list = align_by_filename(gt_dict, clap_dict)
    print(f"Matched {len(filenames)} files between GT and CLAP")

    # Load CLIP model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_model = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

    # Extract features
    gt_features = get_text_features(gt_list, tokenizer, text_model, device)
    clap_features = get_text_features(clap_list, tokenizer, text_model, device)

    # Compute similarity vector
    similarities = cosine_similarity(gt_features, clap_features)
    print("\n==== BASIC STATISTICS ====")
    print("Mean similarity:", np.mean(similarities))
    print("Std:", np.std(similarities))
    print("Min:", np.min(similarities))
    print("Max:", np.max(similarities))

    # Detailed retrieval metrics
    sim_matrix, matching_acc, recalls, gt_ranks, clap_ranks = compute_metrics(gt_features, clap_features)

    print("\n==== MATCHING METRICS ====")
    print("Matching Accuracy:", matching_acc)
    print("\nRecall@K:")
    for k, v in recalls.items():
        print(f"  Recall@{k}: {v:.4f}")

    print("\n==== RANK METRICS ====")
    print("GT→CLAP Mean Rank:", np.mean(gt_ranks))
    print("GT→CLAP Median Rank:", np.median(gt_ranks))
    print("CLAP→GT Mean Rank:", np.mean(clap_ranks))
    print("CLAP→GT Median Rank:", np.median(clap_ranks))

    # Plots
    print("\nPlotting histogram...")
    plot_histogram(similarities)

    print("Plotting PCA...")
    plot_pca(gt_features, clap_features)

    print("Plotting t-SNE (slow)...")
    plot_tsne(gt_features, clap_features)
    
    print("Plotting UMAP...")
    plot_umap(gt_features, clap_features)

if __name__ == "__main__":
    main()