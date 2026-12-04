#!/usr/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ./env_traceerc/

DATANAME="iemocap" # "emorynlp" "meld"

# -------------
# train setting
BASH_DIR="$(dirname "$0")"
source ${BASH_DIR}/${DATANAME}_setting.sh
echo "_ep${EP}_step${MAX_STEPS}_lrs-${LR_SCHEDULER}${LR}_${TOPK}shot_r${LORA_R}_w${WINDOW}_${PROMPT_TYPE}_seed${seed}_L${MAX_SEQ_LEN}_llmdesc${EXTRACT_PROMTING_LLM_ID}_ED${EVAL_DELAY}_predefinedlb-False_idRun-${FT_MODEL_ID}"
# -------------

DATA_FOLDER="./data/"
OUTPUT_FOLDER="./finetuned_llm/"
MODEL_ID="Qwen/Qwen3-14B"   
PROMPT_TYPE="spdesc3sent"

# for seed in  41 42 43 44 45 46 47 48 49 50 ;
for seed in  41 ;
do  
    # train BiosERC 
    FT_MODEL_ID="bioserc"

    python ./src/ft_llm.py  --do_eval_dev --do_eval_test  --do_eval_train --do_train  \
        --output_folder $OUTPUT_FOLDER \
        --base_model_id $MODEL_ID \
        --ft_model_id  ""${FT_MODEL_ID} \
        --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
        --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
        --seed $seed  --re_gen_data --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
        --data_folder $DATA_FOLDER  

    # train TraceERC  
    # first prediction as "emotional atmosphere" 
    SHORT_MODEL_NAME_ID=$(echo "$MODEL_ID" | cut -d'/' -f2)
    PATH_DEMOTIONAL_FIRST_PREDICTION="${OUTPUT_FOLDER}/${DATANAME}_${SHORT_MODEL_NAME_ID}_ep${EP}_step${MAX_STEPS}_lrs-${LR_SCHEDULER}${LR}_${TOPK}shot_r${LORA_R}_w${WINDOW}_${PROMPT_TYPE}_seed${seed}_L${MAX_SEQ_LEN}_llmdesc${EXTRACT_PROMTING_LLM_ID}_ED${EVAL_DELAY}_predefinedlb-False_idRun-${FT_MODEL_ID}/" 
    FT_MODEL_ID="traceerc"

    python ./src/ft_llm.py  --do_eval_dev --do_eval_test  --do_train \
        --base_model_id $MODEL_ID \
        --ft_model_id  ""${FT_MODEL_ID} \
        --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
        --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
        --seed $seed  --re_gen_data --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
        --data_folder $DATA_FOLDER \
        --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} \

done

wait

