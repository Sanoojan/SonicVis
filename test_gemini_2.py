import os
from google import genai
from google.genai.errors import APIError
from google.genai import types

# --- Configuration ---
# Set your API Key as an environment variable (Recommended)
# os.environ['GEMINI_API_KEY'] = 'YOUR_API_KEY' 
# The client will automatically pick up the key from the environment.
try:
    client = genai.Client(api_key="AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4")
except Exception:
    print("Error: Could not initialize the client. Make sure the GEMINI_API_KEY environment variable is set.")
    exit()

# List of your audio files to process
AUDIO_FILES = [
    '/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-137-A-32.wav',
    '/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-977-A-39.wav',
    '/egr/research-sprintai/baliahsa/projects/CSE902/dataset/Datasets-Audio/ESC-50/ESC-50-master/audio/1-1791-A-26.wav'
]

# Output file where all descriptions will be saved
OUTPUT_FILENAME = 'audio_descriptions.txt'

# The prompt you want to use for every audio file
# Customize this prompt for the specific output you need (e.g., transcription, summary, sound description)
SYSTEM_INSTRUCTION = "You are an expert audio analysis tool. For the provided audio file, give a detailed transcription, and then a one-paragraph summary of the content and context."

def process_audio_file(file_path: str, client: genai.Client):
    """
    Reads a small WAV file, sends it to the Gemini API for description, 
    and returns the model's response text.
    """
    if not os.path.exists(file_path):
        print(f"Skipping: File not found at {file_path}")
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
        response = client.models.generate_content(
            model='gemini-2.5-flash',  # Excellent model for multimodal tasks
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
    
    # Check if there are any files to process
    if not AUDIO_FILES:
        print("Error: The AUDIO_FILES list is empty. Please add your file paths.")
        return

    all_results = []
    
    for file_path in AUDIO_FILES:
        # breakpoint()
        result_text = process_audio_file(file_path, client)
        
        if result_text:
            # Format the output for the text file
            formatted_entry = (
                f"==================================================\n"
                f"FILE: {os.path.basename(file_path)}\n"
                f"==================================================\n"
                f"{result_text}\n\n"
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