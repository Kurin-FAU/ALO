import argparse
import sys 
import os
import torch
import json
from tqdm import tqdm
from llava.constants import (
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    tokenizer_image_token,
    get_model_name_from_path,
)
from transformers import TextStreamer
import numpy as np
from pathlib import Path
import pandas as pd




def main(args):

    disable_torch_init()

    model_name = get_model_name_from_path(args.model_path)
    print("about to load pretrained model")

    tokenizer, model, _, _ = load_pretrained_model(
        args.model_path,
        args.model_base,
        model_name,
        args.load_8bit,
        args.load_4bit,
        device=args.device,
    )
    print("pretrained model loaded")

    conv_mode = "llama3"



    output_save = []

    args.conv_mode = conv_mode

    conv = conv_templates[args.conv_mode].copy()

    latents_path = Path(args.latents_folder)

    if args.cot_or_regular == "cot":
        inp = "<image>\nPlease analyze the provided CT scan in the following way: Report findings on the different anatomical regions in order: 'lung','trachea and bronchie','mediastinum','heart','esophagus','pleura','bone','abdomen','others'. Then generate a full medical report with findings and impression."
    elif args.cot_or_regular == "structured":
        inp = "<image>\nPlease analyze the provided CT scan in the following way: Report findings on the different anatomical regions in order: 'lung','trachea and bronchie','mediastinum','heart','esophagus','pleura','bone','abdomen','others'"
    elif args.cot_or_regular == "baseline":
        inp = "<image>\nPlease analyze the provided CT scan."
    elif args.cot_or_regular == "bone":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the bone"
    elif args.cot_or_regular == "pleura":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the pleura"
    elif args.cot_or_regular == "heart":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the heart"
    elif args.cot_or_regular == "mediastinum":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the mediastinum"
    elif args.cot_or_regular == "others":
        inp = "<image>\nPlease analyze the provided chest CT scan and report any remaining findings that are not specific to one of the following regions: 'lung', 'trachea and bronchie', 'mediastinum', 'heart', 'esophagus', 'pleura', 'bone' or 'abdomen'."
    elif args.cot_or_regular == "abdomen":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the abdomen"
    elif args.cot_or_regular == "esophagus":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the esophagus"
    elif args.cot_or_regular == "lung":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the lung"
    elif args.cot_or_regular == "trachea_and_bronchie":
        inp = "<image>\nPlease analyze the provided chest CT scan and report the findings specific to the trachea and bronchie"
    else:
        inp = "<image>\nWould you mind generating the radiology report for the specified chest CT scan?<report_generation>"

    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)

    results = []

    count = 0

    for npz_file in tqdm(latents_path.glob("*.npz"), desc="Processing files"):
            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], inp)
            conv.append_message(conv.roles[1], None)

            image = np.load(npz_file)["arr"]
            image_size = image.size
            image_tensor = torch.tensor(image)
            if type(image_tensor) is list:
                image_tensor = [
                    image.to(model.device, dtype=torch.float16) for image in image_tensor
                ]
            else:
                image_tensor = image_tensor.to(model.device, dtype=torch.float16)

            outputs = None





            prompt = conv.get_prompt()

            input_ids = (
                tokenizer_image_token(
                    prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .to(model.device)
            )

            streamer = TextStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor,
                    image_sizes=[image_size],
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens,
                    streamer=streamer,
                    use_cache=True,
                )

            outputs = tokenizer.decode(output_ids[0]).strip()
            conv.messages[-1][-1] = outputs
            if("Findings:" in outputs):
                count += 1


            output_save.append(
            {
                "ImageName": npz_file,
                "count": count,
                "Prediction": outputs,
            }
            )


    df = pd.DataFrame(output_save)
    csv_for_save = f"{args.folder_name}preds.csv"
    print("save place is ", csv_for_save)
    df.to_csv(csv_for_save, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--folder-name", type=str, required=True)
    parser.add_argument("--latents_folder", type=str, required=True)
    parser.add_argument("--cot_or_regular", type=str, required=True)
    parser.add_argument(
        "--model-path",
        type=str,
 
    )
    parser.add_argument(
        "--model-base",
        type=str,

    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--conv-mode", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()


    base_path = f"{args.folder_name}lora_llava_llama_3.1_8b/"
    if args.model_path is None:
        args.model_path = base_path
    if args.model_base is None:
        args.model_base = base_path

    main(args)