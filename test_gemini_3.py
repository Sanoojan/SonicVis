import os
from google import genai
from google.genai.errors import APIError
from google.genai import types

# --- Configuration ---
# NOTE: It is best practice to use os.environ['GEMINI_API_KEY'] 
# and remove the key directly from the code.
# The client will automatically pick up the key from the environment.
try:
    # IMPORTANT: Ensure your actual API key is set in the environment or passed here.
    client = genai.Client(api_key="AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4") 
except Exception:
    print("Error: Could not initialize the client. Make sure the GEMINI_API_KEY environment variable is set.")
    exit()

# The directory containing all your .wav audio files
AUDIO_DIR = '/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/ESC-50/ESC-50-master/audio'

# Dynamically find all .wav files in the specified directory
AUDIO_FILES = [
    os.path.join(AUDIO_DIR, f) 
    for f in os.listdir(AUDIO_DIR) 
    if f.endswith('.wav')
]

# Output file where all descriptions will be saved
OUTPUT_FILENAME = 'Gemini_audio_descriptions_full_2.txt'

# The revised prompt: Focus ONLY on the audio description (content and context)
SYSTEM_INSTRUCTION = (
    "You are an expert visual prompt engineer. Listen to the provided audio event "
    "and describe a visual scene that corresponds to the sound. "
    "Be concise, descriptive, and focus purely on visual elements. "
    "Do not use phrases like 'The audio contains' or 'I hear'. "
    "Just describe the scene (e.g., 'A dog barking in a sunny park')."
)

def process_audio_file(file_path: str, client: genai.Client):
    """
    Reads a small WAV file, sends it to the Gemini API for description, 
    and returns the model's response text.
    """
    if not os.path.exists(file_path):
        print(f"Skipping: File not found at {file_path}")
        return None

    # Check file size before processing inline (max 20MB for inline)
    if os.path.getsize(file_path) > 20 * 1024 * 1024:
         print(f"Skipping: File is larger than 20MB, which requires the Files API. Path: {file_path}")
         return None

    print(f"--- Processing: {os.path.basename(file_path)} ---")
    
    try:
        # 1. Read the audio file bytes
        with open(file_path, 'rb') as f:
            audio_bytes = f.read()

        # 2. Create the Part object for inline transfer
        audio_part = types.Part.from_bytes(
            data=audio_bytes,
            mime_type='audio/wav'  # Crucial: specify the correct MIME type
        )

        # 3. Construct the prompt with the system instruction
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION
        )
        
        # 4. Call the Gemini API
        # Using a model optimized for multimodal tasks
        response = client.models.generate_content(
            model='gemini-2.5-flash', 
            contents=[audio_part],
            config=config,
        )

        print("SUCCESS")
        return response.text

    except APIError as e:
        print(f"API Error processing {file_path}: {e}")
        return f"ERROR: API failed to process file. Details: {e}"
    except Exception as e:
        print(f"An unexpected error occurred for {file_path}: {e}")
        return f"ERROR: An unexpected error occurred. Details: {e}"


def main():
    """Main function to run the batch processing."""
    
    # Check if the directory exists and contains files
    if not os.path.isdir(AUDIO_DIR):
        print(f"Error: Audio directory not found at {AUDIO_DIR}")
        return
        
    if not AUDIO_FILES:
        print(f"Error: Found no .wav files in {AUDIO_DIR}. Please check the path and file extensions.")
        return

    print(f"Found {len(AUDIO_FILES)} audio files to process.")
    all_results = []
    
    for file_path in AUDIO_FILES:
        
        
        result_text = process_audio_file(file_path, client)
        
        if result_text and not result_text.startswith("ERROR:"):
            # Format the output for the text file
            formatted_entry = (
                f"==================================================\n"
                f"FILE: {os.path.basename(file_path)}\n"
                f"==================================================\n"
                f"{result_text.strip()}\n\n"
            )
            all_results.append(formatted_entry)

    # Save all results to the output file
    if all_results:
        try:
            with open(OUTPUT_FILENAME, 'w', encoding='utf-8') as outfile:
                outfile.writelines(all_results)
            print(f"\n✅ Batch processing complete. All results saved to **{OUTPUT_FILENAME}**")
        except IOError as e:
            print(f"\nError: Could not write to output file {OUTPUT_FILENAME}. {e}")
    else:
        print("\n🚫 No results were successfully processed to save.")


if __name__ == "__main__":
    main()