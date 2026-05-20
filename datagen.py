import json
from datasets import load_dataset

print("Fetching medical dataset...")
# Using the curated medical flashcards dataset
dataset = load_dataset("medalpaca/medical_meadow_medical_flashcards", split="train")

formatted_data = []

# Loop through and format the examples for Gemma 4
for i, item in enumerate(dataset):
    if i >= 1000:  # Adjust this limit as needed
        break
    
    question = item['input'].strip()
    answer = item['output'].strip()
    
    # Standard Gemma 4 chat template structure (Direct Answer variant)
    text_line = (
        f"<|turn>user\n{question} <turn|>\n"
        f"<|turn>model\n{answer} <turn|>"
    )
    
    formatted_data.append({"text": text_line})

# Save to a local JSON file
output_file = "gemma4_e2b_healthcare.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(formatted_data, f, indent=2, ensure_ascii=False)

print(f"Success! Created {len(formatted_data)} examples in '{output_file}'.")