import re
import csv
import os

# --- Configuration ---
INPUT_FILENAME = 'audio_descriptions_full_2copy.txt'
OUTPUT_FILENAME = 'audio_prompts.csv'

def clean_description(text):
    """
    Cleans the description text to be a concise visual prompt.
    """
    # 1. Remove newlines and extra spaces
    text = text.replace('\n', ' ').strip()
    
    # 2. Remove meta-data headers if they exist in the text block
    text = re.sub(r'\*\*Probable Context:.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\*\*Summary:.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'In summary.*', '', text, flags=re.IGNORECASE)
    
    # 3. Remove common non-visual introductory phrases
    # We loop to catch nested phrases (e.g. "Basically, the audio features...")
    patterns = [
        r'^The audio features\s*',
        r'^The audio primarily features\s*',
        r'^The audio primarily captures\s*',
        r'^The audio contains\s*',
        r'^The audio captures\s*',
        r'^This audio segment features\s*',
        r'^This audio segment captures\s*',
        r'^This audio clip features\s*',
        r'^The audio presents\s*',
        r'^The recording captures\s*',
        r'^The audio is dominated by\s*',
        r'^This audio\s*',
        r'^The audio\s*'
    ]
    
    for _ in range(3): # Repeat to ensure all prefixes are gone
        for pat in patterns:
            text = re.sub(pat, '', text, flags=re.IGNORECASE).strip()
            
    # 4. Truncate to < 50 words
    # We take the first few sentences that fit within the limit
    sentences = re.split(r'(?<=[.!?])\s+', text)
    cleaned_sentences = []
    word_count = 0
    
    for s in sentences:
        # Minor cleanup within sentences (e.g. "It sounds like a dog")
        s = re.sub(r'^It sounds like\s*', '', s, flags=re.IGNORECASE)
        s = re.sub(r'^It is\s*', '', s, flags=re.IGNORECASE)
        
        words = s.split()
        if word_count + len(words) > 50:
            remaining = 50 - word_count
            if remaining > 5:
                cleaned_sentences.append(' '.join(words[:remaining]))
            break
        
        cleaned_sentences.append(s)
        word_count += len(words)
        
    final_prompt = ' '.join(cleaned_sentences).strip()
    
    # Capitalize first letter if needed
    if final_prompt and final_prompt[0].islower():
        final_prompt = final_prompt[0].upper() + final_prompt[1:]
        
    return final_prompt

def main():
    if not os.path.exists(INPUT_FILENAME):
        print(f"Error: Could not find '{INPUT_FILENAME}'. Make sure it is in this folder.")
        return

    data = []
    current_file = None
    current_desc = []

    print("Reading text file...")
    with open(INPUT_FILENAME, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            # Skip delimiter lines
            if line.startswith('====') or not line:
                continue
                
            if line.startswith('FILE:'):
                # If we have a previous entry pending, save it
                if current_file:
                    full_desc = ' '.join(current_desc)
                    clean_prompt = clean_description(full_desc)
                    if clean_prompt:
                        data.append([current_file, clean_prompt])
                
                # Start new entry
                current_file = line.replace('FILE:', '').strip()
                current_desc = []
            else:
                # Accumulate description lines
                # Filter out source tags like if present
                line = re.sub(r'\[.*\]', '', line)
                current_desc.append(line)

    # Save the very last entry
    if current_file:
        full_desc = ' '.join(current_desc)
        clean_prompt = clean_description(full_desc)
        if clean_prompt:
            data.append([current_file, clean_prompt])

    # Write to CSV
    print(f"Writing {len(data)} rows to {OUTPUT_FILENAME}...")
    with open(OUTPUT_FILENAME, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        # No header needed for your specific script, but standardized CSVs usually have them.
        # Your image script expects row[0] = filename, row[1] = prompt.
        for row in data:
            writer.writerow(row)

    print("Done! You can now run the image generation script.")

if __name__ == "__main__":
    main()