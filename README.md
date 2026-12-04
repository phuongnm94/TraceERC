# TraceERC

> **Note**: This project is built upon our previous work [(BiosERC)](https://github.com/yingjie7/BiosERC). Please refer to this project for more details. 

## Abstract
Emotion Recognition in Conversations (ERC) is a crucial research area with diverse applications. Unlike non-conversational tasks, ERC heavily relies on contextual information, involving speaker characteristics and the emotional atmosphere. While recent advancements have explored implicit speaker relationships, explicit speaker information (e.g., personality) remains largely underexplored. This omission hinders accurate modeling of speaker dynamics and poses challenges for model adaptability and generalization. Additionally, existing studies have overlooked the dependencies between a speaker’s personality and the relativity of emotional states. At the same time, the inherent spontaneity of dialogues and the limitations of text-based emotion recognition make it particularly challenging to detect emotional shifts promptly and to disambiguate similar emotion labels. To bridge these gaps, we propose a novel multi-level context-aware ERC framework TraceERC: Tracking Relational Awareness of Contextual, Character, and Emotional States in ERC tasks. Leveraging the capabilities of Large Language Models (LLMs), TraceERC incorporates speaker-specific personality traits and encodes dynamic emotional atmosphere as supplementary knowledge. These features generate contextually enriched, emotion-tagged examples tailored to corresponding dialogue scenarios and speakers’ unique profiles, enhancing the model’s emotional adaptability and comprehension. Furthermore, as one of the pioneering studies to explore in-context learning and instruction fine-tuning within LLM-based ERC, we conduct rigorous evaluations to validate the contributions of each component. Our method achieves strong performance compared to recent state-of-the-art (SOTA) approaches across three widely-used benchmark datasets: IEMOCAP, MELD, and EmoryNLP, particularly establishing new SOTA results on the MELD dataset, showcasing the model’s robustness, generalizability, and applicability to a wide range of conversational tasks.

Full paper: https://www.sciencedirect.com/science/article/pii/S0925231225031935 
##  Data  
following structure from our previous work  [(BiosERC)](https://github.com/yingjie7/BiosERC).
- IEMOCAP
    Data structure examples: 
    ```json
    {
        # this is first conversation 
        "Ses05M_impro03": { 
            "labels": [
            4,
            2,
            4,
            4 
            ],
            "sentences": [
            "Guess what?",
            "what?",
            "I did it, I asked her to marry me.",
            "Yes, I did it."
            ], 
            "genders": [
            "M",
            "F",
            "M",
            "M",
            "F", 
            ]
        },

        # this is second conversation 
        "Ses05M_impro03": { 
            "labels": [
            4,
            2,
            ],
            "sentences": [
            "Guess what?",
            "what?", 
            ], 
            "genders": [
            "M",
            "F",  
            ]
        }
    }
    ```

##  Python ENV 
Init python environment 
```cmd
    conda create --prefix=./env_traceerc  python=3.9
    conda activate ./env_traceerc 
    pip install -r requirements.txt
```

## Run 
1. Init environment follow the above step.
2. Data peprocessing. 
   1. Put all the raw data to the folder `data/`.
    The overview of data structure:
        ```
            .
            ├── data/
            │   ├── spdesc/  # save speaker description data
            │   │   ├── meld.valid_spdesc3sent_Llama-2-70b-chat-hf.json            
            │   │   ├── meld.train_spdesc3sent_Llama-2-70b-chat-hf.json 
            │   │   ├── meld.test_spdesc3sent_Llama-2-70b-chat-hf.json
            │   │   └── ...
            │   ├── meld.test.json
            │   ├── meld.train.json
            │   ├── meld.valid.json
            │   ├── ...
            │   ├── iemocap.test.json
            │   ├── iemocap.train.json
            │   └── iemocap.valid.json
            ├── src/
            ├── finetuned_llm/
            └── ...
        ```
3. Train  
    Run following command to train a TraceERC model. 
    ```bash 
    bash scripts/ft_traceerc.sh # to train trace erc with LoRA
    ```

    Run following command to to run  TraceERC in-context learning experiments.
    ```bash 
    bash scripts/icl_traceerc.sh  
    ```

    > **Note**: Please check this scripts to check the setting and choose which data you want to run. 

## Citation 

   
```bibtex
@article{XUE2026132521,
title = {TraceERC: Tracking relational awareness of contextual, character, and emotional states in emotion recognition in conversations},
journal = {Neurocomputing},
volume = {669},
pages = {132521},
year = {2026},
issn = {0925-2312},
doi = {https://doi.org/10.1016/j.neucom.2025.132521},
url = {https://www.sciencedirect.com/science/article/pii/S0925231225031935},
author = {Jieying Xue and Minh Phuong Nguyen and Le Minh Nguyen}
}
```
  

## Licensing Information
- This project: MIT
- **MELD**: Licensed under [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.en.html).
- **EMORYNLP**: Licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **IEMOCAP**: Licensed under a non-commercial research license. Refer to the official [IEMOCAP website](https://sail.usc.edu/iemocap/) for terms of use.
