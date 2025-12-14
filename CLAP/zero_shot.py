from msclap import CLAP
import os
import glob

# Load model (Choose between versions '2022' or '2023')
# The model weight will be downloaded automatically if `model_fp` is not specified
clap_model = CLAP(version = '2023', use_cuda=False)

class_labels=["dog barking", "car horn", "children playing", "music", "speech"]
file_global_path="/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/ESC-50/ESC-50-master/audio"

#all audio file paths
file_paths = glob.glob(os.path.join(file_global_path, "*.wav"))
 

# Extract text embeddings
text_embeddings = clap_model.get_text_embeddings(class_labels)

# Extract audio embeddings
audio_embeddings = clap_model.get_audio_embeddings(file_paths)

# Compute similarity between audio and text embeddings 
similarities = clap_model.compute_similarity(audio_embeddings, text_embeddings)
