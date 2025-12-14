from msclap import CLAP

# Load model (Choose version 'clapcap')
clap_model = CLAP(version = 'clapcap', use_cuda=False)

file_paths=["dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-137-A-32.wav","dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-977-A-39.wav"]
# Generate audio captions
captions = clap_model.generate_caption(file_paths)
print(captions)