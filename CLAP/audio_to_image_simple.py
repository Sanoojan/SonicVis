from msclap import CLAP
import os
import glob

# Load model (Choose version 'clapcap')
clap_model = CLAP(version = 'clapcap', use_cuda=False)

file_paths=["dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-137-A-32.wav","dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-977-A-39.wav"]
# Generate audio captions

file_paths_parent="dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/"
file_paths=glob.glob(os.path.join(file_paths_parent,"*.wav"))


captions = clap_model.generate_caption(file_paths)
output_file="audio_captions.txt"
with open(output_file,"w") as f:
    for caption in captions:
        f.write(caption + "\n")
    
print(captions[:5])  # Print first 5 captions as a sample