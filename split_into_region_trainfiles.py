import json
import os
from collections import defaultdict

# Anatomical regions in expected order
regions = [
    "lung",
    "trachea and bronchie",
    "mediastinum",
    "heart",
    "esophagus",
    "pleura",
    "bone",
    "abdomen",
    "others"
]


input_path = "<full_structured_reporting_train_json>"  #TODO: Input correct path
output_dir = "<Output_folder>"                         #TODO: Input correct path
os.makedirs(output_dir, exist_ok=True)


with open(input_path, "r") as f:
    data = json.load(f)


region_data = defaultdict(list)


for item in data:
    img_id = item["id"]
    img_file = item["image"]
    conv = item["conversations"]
    

    gpt_response = None
    for entry in conv:
        if entry["from"] == "gpt":
            gpt_response = entry["value"]
            break
    
    if not gpt_response:
        continue 

    # Split by region (assumes each line is "Region findings: ...")
    lines = gpt_response.split('\n')
    region_findings = {}
    for line in lines:
        if not line.strip():
            continue
        for region in regions:
            prefix = f"{region.capitalize()} findings:"
            if line.lower().startswith(prefix.lower()):
                finding_text = line[len(prefix):].strip()
                region_findings[region] = finding_text

    # Write to each region if there's valid text (not empty or "none")
    for region in regions:
        finding = region_findings.get(region, "").strip()
        if not finding or finding.lower() in ["none"]:
            continue
        prompt = f"<image>\nPlease analyze the provided chest CT scan and report the findings specific to the {region}"
        if region == "others":
            prompt = "<image>\nPlease analyze the provided chest CT scan and report any remaining findings that are not specific to one of the following regions: 'lung', 'trachea and bronchie', 'mediastinum', 'heart', 'esophagus', 'pleura', 'bone' or 'abdomen'."

        region_sample = {
            "id": img_id,
            "image": img_file,
            "conversations": [
                {
                    "from": "human",
                    "value": prompt
                },
                {
                    "from": "gpt",
                    "value": finding
                }
            ]
        }
        region_data[region].append(region_sample)

for region, samples in region_data.items():
    filename = f"{region.replace(' ', '_')}_train.json"
    path = os.path.join(output_dir, filename)
    with open(path, "w") as f:
        json.dump(samples, f, indent=2)

print("Done. Region-specific train files saved in:", output_dir)
