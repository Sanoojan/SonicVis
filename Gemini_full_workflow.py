import os
import time
from google import genai
from google.genai import types

# --- Configuration ---
# API_KEY = "AIzaSyBreH66YKMAZSxgHTcz4GGaXdmMvlasN0A"
API_KEY ="AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4" 

# Directories
AUDIO_DIR = 'dataset/Datasets-Audio/ESC-50/ESC-50-master/audio'
OUTPUT_FILENAME = '/egr/research-sprintai/baliahsa/projects/CSE902/Audio_descriptions/Gemini_audio_analysis_descriptions_ESC50_134.txt'
IMAGE_OUTPUT_DIR = 'Gemini_generated_images2_what'

# --- MODELS TO TRY (In Order of Priority) ---
# 1. Audio: Tries your working flash model first
AUDIO_MODELS = [
    'gemini-2.5-flash',      # Standard fast multimodal
    'geini-2.0-flash-image',  # Experimental fast
    'gemini-1.5-pro'         # Robust backup
]

# 2. Image: Tries the 'fast' Imagen model first as requested
IMAGE_MODELS = [
    'imagen-4.0-fast-generate-001',
    'imagen-3.0-generate-001',      # Standard Imagen 3
    'imagen-3.0-fast-generate-001', # Fast variant
    'imagen-2.0-generate-001'       # Fallback
]

# --- Initialize Client ---
try:
    client = genai.Client(api_key=API_KEY)
except Exception as e:
    print(f"Error initializing client: {e}")
    exit()

if not os.path.exists(IMAGE_OUTPUT_DIR):
    os.makedirs(IMAGE_OUTPUT_DIR)

# --- Workflow Functions ---

def get_audio_description(file_path):
    """Tries to generate description using the list of AUDIO_MODELS."""
    if not os.path.exists(file_path):
        return None

    print(f"🎧 Processing: {os.path.basename(file_path)}")
    
    with open(file_path, 'rb') as f:
        audio_bytes = f.read()

    audio_part = types.Part.from_bytes(
        data=audio_bytes,
        mime_type='audio/wav'
    )
    
    # sys_instruct = "You are a visual prompt engineer. Describe the sound visually in under 40 words."
    sys_instruct="You are an expert audio analysis tool. For the provided audio file, give a detailed transcription"
    # Try models in order until one works
    for model_name in AUDIO_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name, 
                contents=[audio_part],
                config=types.GenerateContentConfig(
                    system_instruction=sys_instruct
                ),
            )
            return response.text.strip()
            
        except Exception as e:
            # If 404/NotFound, try the next model. 
            if "404" in str(e) or "NOT_FOUND" in str(e):
                continue 
            else:
                print(f"   ⚠️ Audio Error ({model_name}): {e}")
                return None
    
    print(f"   ❌ All audio models failed.")
    return None

def generate_image_from_text(prompt, filename):
    """Tries to generate image using the list of IMAGE_MODELS."""
    image_filename = os.path.splitext(filename)[0] + ".png"
    save_path = os.path.join(IMAGE_OUTPUT_DIR, image_filename)

    if os.path.exists(save_path):
        print(f"   ⏭️  Skipping (exists)")
        return

    print(f"   🎨 Generating Image...")

    # Try image models in order
    for model_name in IMAGE_MODELS:
        try:
            response = client.models.generate_images(
                model=model_name,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio="1:1"
                )
            )
            if response.generated_images:
                with open(save_path, 'wb') as f:
                    f.write(response.generated_images[0].image.image_bytes)
                print(f"      ✅ Saved Image (using {model_name})")
                return
        except Exception as e:
            # Only print error if it's NOT a 404 (which just means 'try next model')
            if "404" not in str(e) and "NOT_FOUND" not in str(e):
                print(f"      ⚠️ Image Gen Error ({model_name}): {e}")
            continue

    print("      ❌ All image models failed.")

def main():
    if not os.path.isdir(AUDIO_DIR):
        print(f"Error: Audio directory not found at {AUDIO_DIR}")
        return

    audio_files = [
        os.path.join(AUDIO_DIR, f) 
        for f in os.listdir(AUDIO_DIR) 
        if f.lower().endswith('.wav')
    ]

    if not audio_files:
        print(f"No .wav files found.")
        return

    print(f"Found {len(audio_files)} files. Starting...")
    
    all_logs = []
    # i=0
    for file_path in audio_files:
        # if i > 134:
        #     i = i + 1
        #     break
        # i = i + 1
        filename = os.path.basename(file_path)
        
        # 1. Audio -> Text
        description = get_audio_description(file_path)
        
        if description:
            clean_prompt = description.replace("Here is a description:", "").strip()
            
            # Log
            all_logs.append(f"FILE: {filename}\nPROMPT: {clean_prompt}\n---\n")

            # 2. Text -> Image
            # generate_image_from_text(clean_prompt, filename)
            
            time.sleep(1) # Rate limit safety
        
        print("") 

    if all_logs:
        with open(OUTPUT_FILENAME, 'w', encoding='utf-8') as f:
            f.writelines(all_logs)
        print(f"✅ Done. Descriptions saved to {OUTPUT_FILENAME}")

if __name__ == "__main__":
    main()
    
    
    
# import os
# from google import genai

# API_KEY = "AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4"

# print("🔍 Checking available models for this API key...")

# try:
#     client = genai.Client(api_key=API_KEY)
    
#     # Get list of models
#     models = client.models.list(config={"page_size": 100})
    
#     imagen_found = False
    
#     print("\n--- AVAILABLE MODELS ---")
#     for m in models:
#         # Just print the name to avoid AttributeErrors
#         print(f"• {m.name}")
        
#         if "imagen" in m.name.lower():
#             imagen_found = True

#     print("\n------------------------------------------------")
#     if imagen_found:
#         print("✅ SUCCESS: Your key HAS access to Imagen models.")
#         print("   If generation still fails, you have hit your DAILY QUOTA (approx 100 images).")
#     else:
#         print("❌ FAILURE: No 'imagen' models appear in your list.")
#         print("   This means Image Generation is DISABLED for your account/region.")

# except Exception as e:
#     print(f"Error connecting to API: {e}")