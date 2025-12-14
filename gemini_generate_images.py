import os
import csv
import time
from google import genai
from google.genai import types

# --- Configuration ---
INPUT_CSV = 'audio_prompts.csv'
OUTPUT_DIR = 'gemini_generated_images'
API_KEY = "AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4" 

try:
    client = genai.Client(api_key=API_KEY) 
except Exception as e:
    print(f"Error initializing client: {e}")
    exit()

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def get_available_image_model(client):
    """Finds the best available image generation model for this API key."""
    print("🔍 Searching for available image generation models...")
    try:
        # List all models
        models = client.models.list(config={"page_size": 100})
        
        # Priorities: Imagen 3 -> Imagen 2 -> Any other image model
        imagen3 = None
        imagen2 = None
        any_image = None

        for m in models:
            name = m.name.lower()
            # Check capabilities if available, or infer from name
            if "imagen" in name and "generate" in name:
                print(f"   Found: {m.name}")
                if "3.0" in name:
                    imagen3 = m.name
                elif "2.0" in name or "generation-002" in name:
                    imagen2 = m.name
                else:
                    any_image = m.name
        
        # Select best available
        chosen = imagen3 or imagen2 or any_image
        
        # Remove 'models/' prefix if present, as the client often adds it automatically
        if chosen and chosen.startswith("models/"):
            chosen = chosen.replace("models/", "")
            
        if chosen:
            print(f"✅ Selected Model: {chosen}")
            return chosen
        else:
            print("❌ No specific 'imagen' model found in list. Trying default 'imagen-3.0-generate-001' anyway.")
            return "imagen-3.0-generate-001"

    except Exception as e:
        print(f"⚠️ Could not list models ({e}). Defaulting to 'imagen-3.0-generate-001'.")
        return "imagen-3.0-generate-001"

# Get the working model once
MODEL_ID = get_available_image_model(client)

def generate_image(prompt, filename):
    image_filename = os.path.splitext(filename)[0] + ".png"
    save_path = os.path.join(OUTPUT_DIR, image_filename)

    if os.path.exists(save_path):
        print(f"Skipping {image_filename} (already exists)")
        return

    print(f"Generating: {image_filename}")
    print(f"   Prompt: {prompt[:50]}...")

    try:
        response = client.models.generate_images(
            model=MODEL_ID,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio="1:1",
            )
        )

        if response.generated_images:
            image_bytes = response.generated_images[0].image.image_bytes
            with open(save_path, 'wb') as f:
                f.write(image_bytes)
            print(f"   ✅ Saved")
        else:
            print("   ⚠️ No image returned.")

    except Exception as e:
        print(f"   ❌ Error: {e}")
        
        # Fallback logic: If 404, it might be a model name issue even after listing.
        if "404" in str(e) or "NOT_FOUND" in str(e):
            print("   🛑 Critical: Model not found. Attempting hardcoded fallback to 'imagen-2.0-generate-001'...")
            try:
                response = client.models.generate_images(
                    model='imagen-2.0-generate-001',
                    prompt=prompt,
                    config=types.GenerateImagesConfig(number_of_images=1)
                )
                if response.generated_images:
                    with open(save_path, 'wb') as f:
                        f.write(response.generated_images[0].image.image_bytes)
                    print(f"   ✅ Saved (Fallback used)")
            except Exception as e2:
                print(f"   ❌ Fallback failed: {e2}")

        time.sleep(1) # Brief pause to avoid rate limits

def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: CSV file '{INPUT_CSV}' not found. Please run the CSV creation script first.")
        return

    print(f"Reading from {INPUT_CSV}...")
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        rownum = 0
        for row in reader:
            if len(row) < 2:
                continue
            rownum += 1
            if rownum >10:
                break
            
            filename = row[0].strip()
            description = row[1].strip()
            
            if filename and description:
                generate_image(description, filename)

if __name__ == "__main__":
    main()