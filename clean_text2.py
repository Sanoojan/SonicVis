import csv
import os

# --- Configuration ---
# Replace this with the actual name of your text file
INPUT_FILENAME = 'Audio_descriptions/Gemini_audio_analysis_descriptions_VGG.txt'
OUTPUT_CSV = 'Gemini_capt1_audio_prompts_VGG.csv'

def main():
    # 1. Check if input file exists
    if not os.path.exists(INPUT_FILENAME):
        print(f"❌ Error: Input file '{INPUT_FILENAME}' not found.")
        print("   Please edit the script and set INPUT_FILENAME to your text file's name.")
        return

    print(f"Reading from: {INPUT_FILENAME}...")
    
    data_rows = []
    current_filename = None
    current_prompt = None

    # 2. Parse the text file
    with open(INPUT_FILENAME, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            
            if line.startswith("FILE:"):
                # Extract filename
                current_filename = line.replace("FILE:", "").strip()
            
            elif line.startswith("PROMPT:"):
                # Extract description
                current_prompt = line.replace("PROMPT:", "").strip()
            
            elif line == "---":
                # End of a block: Save if we have both parts
                if current_filename and current_prompt:
                    data_rows.append([current_filename, current_prompt])
                    # Reset for next block
                    current_filename = None
                    current_prompt = None

        # Safety catch: Save the very last entry if the file doesn't end with "---"
        if current_filename and current_prompt:
            data_rows.append([current_filename, current_prompt])

    # 3. Write to CSV
    if data_rows:
        try:
            with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Write the Headers
                writer.writerow(['filename', 'description'])
                
                # Write the Data
                writer.writerows(data_rows)
                
            print(f"✅ Success! Created '{OUTPUT_CSV}' with {len(data_rows)} rows.")
            
        except IOError as e:
            print(f"❌ Error writing CSV file: {e}")
    else:
        print("⚠️ No data found. Check if the input file format matches 'FILE:' and 'PROMPT:'.")

if __name__ == "__main__":
    main()