import json


training_json_path = <Path_to_regionspecific_training_json>                                     #TODO: Input correct path
oversample_id_list_path = <Path_to_regionspecific_list_of_volumes_describing_anomalies_json>    #TODO: Input correct path
output_json_path = <Output file (oversampled training json)>                                    #TODO: Input correct path

with open(oversample_id_list_path, "r", encoding="utf-8") as f:
    oversample_ids = {line.strip() for line in f if line.strip()}


with open(training_json_path, "r", encoding="utf-8") as f:
    training_data = json.load(f)


oversampled_data = []

for entry in training_data:
    oversampled_data.append(entry)  # adds the original sample to new file
    
    accession_no = entry["image"].replace(".nii.gz", "")
    if accession_no in oversample_ids:
        # Create a deep copy of training sample that is to be oversampled
        dup_entry = json.loads(json.dumps(entry))
        # Assign a new ID to oversampled datapoint to avoid automatic duplicate-removal during fine-tuning
        dup_entry["id"] = dup_entry["id"].replace(".nii.gz", "_oversample.nii.gz")

        oversampled_data.append(dup_entry)

with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(oversampled_data, f, indent=4, ensure_ascii=False)

print(f"Oversampled training file saved to {output_json_path}")
print(f"Original entries: {len(training_data)}, New total: {len(oversampled_data)})")
