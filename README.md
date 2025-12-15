# ALO: Addressing Class Imbalance in Radiology Report Generation through Anatomy-Level Oversampling


This is the official repository for the paper ALO: Addressing Class Imbalance in Radiology Report Generation through Anatomy-Level Oversampling, which was submitted to the MIDL conference 2026.

**Authors**: [Lukas Buess*][lb], [Robert Kurin*][rk], [Adarsh Bhandary Panambur][abp], [Tomas Arias-Vergara][ta], [Andreas Maier][am]

(* Equal Contribution)
  
[lb]:https://scholar.google.com/citations?user=kSTPIqMAAAAJ&hl=de
[rk]:https://github.com/Kurin-FAU
[abp]:https://scholar.google.com/citations?user=Q645QwMAAAAJ&hl=en
[ta]:https://scholar.google.com/citations?user=rLGzEMsAAAAJ&hl=en
[am]:https://scholar.google.com/citations?user=MA6SDuEAAAAJ&hl=en

## Abstract
Radiology report generation aims to connect visual understanding with clinical language,
yet most methods rely on free-text supervision, which is highly variable and difficult to
evaluate. Clinical datasets are also dominated by normal findings, causing models to un
derreport abnormalities. While recent works focus on architectural advances, we show that
structured supervision and balanced sampling can yield substantial gains in clinical per
formance. We convert free-text reports into structured anatomy-level representations and
introduce Anatomy-Level Oversampling (ALO), a data centered sampling strategy that
balances normal and abnormal findings for each anatomical region. This structure pro
vides consistent supervision and enables more informative evaluation. Across three public
datasets, ALO improves sensitivity to pathological findings while remaining fully model ag
nostic. On internal validation, ALO increases F1-Score by 50% and CRG by 5.8%, and on
external validation, it increases F1-Score by 45.1% and CRG by 5%. These results highlight
the importance of structured data and balanced sampling for reliable report generation.


## Citation
```BibTeX
@inproceedings{
buess2025alo,
title={{ALO}: Addressing Class Imbalance in Radiology Report Generation through Anatomy-Level Oversampling},
author={Lukas Buess},
booktitle={Submitted to Medical Imaging with Deep Learning},
year={2025},
url={https://openreview.net/forum?id=hhbIvUiUUL},
note={under review}
}
```

This paper / repository is largely based on the following two publications: 

[Developing generalist foundation models from a multimodal dataset for 3D computed tomography](https://github.com/facebookresearch/mae_st)
```BibTeX
@misc{hamamci2024foundation,
      title={Developing Generalist Foundation Models from a Multimodal Dataset for 3D Computed Tomography}, 
      author={Ibrahim Ethem Hamamci and Sezgin Er and Furkan Almas and Ayse Gulnihan Simsek and Sevval Nil Esirgun and Irem Dogan and Muhammed Furkan Dasdelen and Omer Faruk Durugol and Bastian Wittmann and Tamaz Amiranashvili and Enis Simsar and Mehmet Simsar and Emine Bensu Erdemir and Abdullah Alanbay and Anjany Sekuboyina and Berkan Lafci and Christian Bluethgen and Mehmet Kemal Ozdemir and Bjoern Menze},
      year={2024},
      eprint={2403.17834},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2403.17834}, 
}
```

and 

[RadGenome-Chest CT: A Grounded Vision-Language Dataset for Chest CT Analysis](https://github.com/facebookresearch/mae_st)

```BibTeX
@misc{zhang2024radgenomechestctgroundedvisionlanguage,
      title={RadGenome-Chest CT: A Grounded Vision-Language Dataset for Chest CT Analysis}, 
      author={Xiaoman Zhang and Chaoyi Wu and Ziheng Zhao and Jiayu Lei and Ya Zhang and Yanfeng Wang and Weidi Xie},
      year={2024},
      eprint={2404.16754},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2404.16754}, 
}
```

# Setup
1. Follow installation instructions of the [CT-CHAT github repository](https://github.com/ibrahimethemhamamci/CT-CHAT) and the [CT-CLIP github repository](https://github.com/ibrahimethemhamamci/CT-CLIP).
2. Extract the vision encoder from [CT-CLIP](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/CT-CLIP-Related/CT-CLIP_v2.pt) using the ["extract_encoder" script](https://github.com/Kurin-FAU/testingforpaper/blob/main/extract_encoder.py).
   
# Data Preparation


## Encoding the CT volumes

- Download the CT volume files from  the  huggingface repository.
- Use the code and instructions available in the [VLM3D Challenge github repository](https://github.com/forithmus/VLM3D-Dockers/blob/main/reportgen_example_docker/process.py) to encode the CT volumes.


## Creating the training targets
For all scripts, the folder paths need to be set manually at locations marked with #TODO
- First, we extracted the report generation tasks from the VQA dataset in the [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) repository.
- These free-text training targets can be used to train an unstructured baseline model
- The training data for a structured full-report generation model can be created by downloading the [RadGenome text segmentation data](https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT/blob/main/dataset/radgenome_files/train_region_report.csv) from the official huggingface repository, and then running the ["gen_struc_2.py" script](https://github.com/Kurin-FAU/testingforpaper/blob/main/gen_struc_2.py).
- To train anatomy-level models, the ["split_into_region_trainfiles.py" script](https://github.com/Kurin-FAU/testingforpaper/blob/main/split_into_region_trainfiles.py) can be used to create individual training files for the nine predefined anatomical regions.
- ALO training files can be created in three additional steps:
  1. Running the [CT-RATE text classifier](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/RadBertClassifier.pth) for all anatomy-level training files (inference and evaluation scripts found in the [CT-CLIP repo](https://github.com/ibrahimethemhamamci/CT-CLIP/tree/main/text_classifier).
  2. Applying the ["extract_abnormal_accessionnumbers.py" script](https://github.com/Kurin-FAU/testingforpaper/blob/main/extract_abnormal_accessionnumbers.py) for each region's files to identify abnormal findings for oversampling
  3. Creating the actual oversampled training files using the ["oversampling_trainfile_creator.py" script](https://github.com/Kurin-FAU/testingforpaper/blob/main/oversampling_trainfile_creator.py).



# Model Fine-tuning

The actual models can be fine-tuned using the training scripts found in the [CT-CHAT github repository](https://github.com/ibrahimethemhamamci/CT-CHAT). We pretrained the adapter module on unstructured report generation for 1 epoch and used copies as starting points for all further VLM fine-tuning.

# Inference

The inference code is also mostly identical to the [CT-CHAT github repository](https://github.com/ibrahimethemhamamci/CT-CHAT), with the exeption of the prompts for the different types of structured models. These can be found in our [adjusted inference script "inferencescript.py"](https://github.com/Kurin-FAU/testingforpaper/blob/main/inferencescript.py).
It should be noted that our code, as well as the CT-CHAT code requires the model weights need to be moved to a subfolder named "llava_llama_lora_3.8B".

# Evaluation
Evaluation can be performed using the scripts in the [VLM3D Challenge github repository](https://github.com/forithmus/VLM3D-Dockers/tree/main/reportgen_evaluation) and / or the [RadEval repository](https://github.com/jbdel/RadEval).


# License
This project includes material that is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/deed.en).
