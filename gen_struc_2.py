import pandas as pd
import json
import re



def split_into_sentences(text):
    for phrase in ["Findings: "]:
        text = text.replace(phrase, "")
    text = text.split("Impression:")[0]
    text = text.replace(".. ", ". ")
    text = re.sub(r'\.\s*$', '', text.strip())

    return [s.strip() for s in text.split('. ') if s.strip()]

def reorder_partial_report(full_report, partial_report):
    full_sentences = split_into_sentences(full_report)
    partial_sentences = split_into_sentences(partial_report)
    reordered = [s for s in full_sentences if s in partial_sentences]
    return '. '.join(reordered) + '.' if reordered else ''


def load_json_reports(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    reports = {}
    for entry in data:
        accession = entry.get('image', '').strip()
        gpt_response = next(
            (conv['value'].strip() for conv in entry.get('conversations', [])
             if conv.get('from') == 'gpt'),
            None
        )
        if accession and gpt_response:
            reports[accession] = gpt_response
    return reports

anatomy_list = ['lung','trachea and bronchie','mediastinum','heart','esophagus','pleura','bone','abdomen']

with_defaults = False                                                #TODO: Decide if Default Negative Descriptions for Empty Sections are desired

default_sentences = {
    'trachea and bronchie': "Trachea and both main bronchi are open.",
    'heart': "Pericardial effusion-thickening was not observed. Heart contour and size are normal.",
    'esophagus': "Thoracic esophagus calibration was normal and no significant wall thickening was detected.",
    'mediastinum': "Mediastinal main vascular structures, heart contour, size are normal.",
    'pleura': "Pleural effusion-thickening was not detected.",
    'abdomen': "No space-occupying lesion was detected in the liver that entered the cross-sectional area.",
    'bone': "Bone structures in the study area are natural. Vertebral corpus heights are preserved.",
    'lung': "When examined in the lung parenchyma window; no nodular or infiltrative lesion is detected in the lung parenchyma.",
    'others': "No enlarged lymph nodes in pathological dimensions were detected."
}


df = pd.read_csv(<Path_to_Radgenome_Segmentation>)                    #TODO: Input correct path


full_reports = load_json_reports(<Path_to_CTRATE_trainingfile>)       #TODO: Input correct path

report_data = {}

for _, row in df.iterrows():
    volumename = row['Volumename']
    anatomy = row['Anatomy']
    sentence = row['Sentence']
    
    if volumename not in report_data:
        report_data[volumename] = {
            'anatomy_sentences': {}
        }

    if pd.notna(anatomy):
        if anatomy in anatomy_list:
            report_data[volumename]['anatomy_sentences'].setdefault(anatomy, []).append(sentence)
        else:
            report_data[volumename]['anatomy_sentences'].setdefault('others', []).append(sentence)

json_data = []

for volumename, data in report_data.items():
    full_report = full_reports.get(volumename, "")
    
    conversation = [
        {
            "from": "human",
            "value": "<image>\nPlease analyze the provided CT scan in the following way: Report findings on the different anatomical regions in order: 'lung','trachea and bronchie','mediastinum','heart','esophagus','pleura','bone','abdomen','others'"
        },
        {
            "from": "gpt",
            "value": ""
        }
    ]

    for anatomy in anatomy_list + ['others']:
        if anatomy in data['anatomy_sentences']:
            partial = " ".join(data['anatomy_sentences'][anatomy])
            if full_report:
                ordered = reorder_partial_report(full_report, partial)
                conversation[1]["value"] += f"{anatomy.capitalize()} findings: {ordered}\n"
            else:
                conversation[1]["value"] += f"{anatomy.capitalize()} findings: {partial.strip()}\n"
        else:
            if(with_defaults):
                conversation[1]["value"] += f"{anatomy.capitalize()} findings: {default_sentences[anatomy]}\n"
            else:
                conversation[1]["value"] += f"{anatomy.capitalize()} findings: None\n"

    json_entry = {
        "id": f"cot_report_{volumename}",
        "image": volumename,
        "conversations": conversation
    }
    
    json_data.append(json_entry)


with open(<Path_to_desired_outputfile>, 'w') as f:            #TODO: Input correct path
    json.dump(json_data, f, indent=4)

print("JSON file created successfully!")
print("Number of reports:", len(report_data.keys()))
