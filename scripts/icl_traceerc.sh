#!/usr/bin/bash

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ./env_traceerc/

DATANAME="iemocap" # "emorynlp" "meld"

# -------------
# train setting
BASH_DIR="$(dirname "$0")"
source ${BASH_DIR}/${DATANAME}_setting.sh
# -------------

DATA_FOLDER="./data/"
OUTPUT_FOLDER="./icl_results/"
MODEL_ID="Qwen/Qwen3-32B"   
 
# for seed in  41 42 43 44 45 46 47 48 49 50 ;
for seed in  41 ;
do  
    # in-context learning with BiosERC prompt (no train)
    # eval train set to compute  1-shot demonstration based on cosine similarity for next step 
    FT_MODEL_ID="fewshot-icl"
    PROMPT_TYPE="fewshot-similar-window+person3sent-default" 

    python ./src/ft_llm.py  --do_eval_dev --do_eval_test --do_eval_train \
        --base_model_id $MODEL_ID --output_folder ${OUTPUT_FOLDER} \
        --ft_model_id  ""${FT_MODEL_ID} \
        --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
        --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
        --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
        --data_folder $DATA_FOLDER   --re_gen_data --predefined_label_in_prompt

    # re-eval to filter the noise text generated - only keep label words
    python ./src/icl_evaluate.py 

    # infer with TraceERC prompt
    # first prediction as "emotional atmosphere" 
    SHORT_MODEL_NAME_ID=$(echo "$MODEL_ID" | cut -d'/' -f2)
    PATH_DEMOTIONAL_FIRST_PREDICTION="${OUTPUT_FOLDER}/${DATANAME}_${SHORT_MODEL_NAME_ID}_ep${EP}_step${MAX_STEPS}_lrs-${LR_SCHEDULER}${LR}_${TOPK}shot_r${LORA_R}_w${WINDOW}_${PROMPT_TYPE}_seed${seed}_L${MAX_SEQ_LEN}_llmdesc${EXTRACT_PROMTING_LLM_ID}_ED${EVAL_DELAY}_predefinedlb-True_idRun-${FT_MODEL_ID}/" 
    PROMPT_TYPE="fewshot-similar-traceerc" 

    python ./src/ft_llm.py  --do_eval_dev --do_eval_test  \
        --base_model_id $MODEL_ID --output_folder ${OUTPUT_FOLDER} \
        --ft_model_id  ""${FT_MODEL_ID} \
        --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
        --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
        --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
        --data_folder $DATA_FOLDER  --re_gen_data --predefined_label_in_prompt \
        --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} 

    # re-eval to filter the noise text generated - only keep label words
    python ./src/icl_evaluate.py 
done

wait

