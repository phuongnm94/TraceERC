#!/usr/bin/bash
#
#         Job Script for VPCC , JAIST
#                                    2018.2.25 

#PBS -N erc-llm
#PBS -j oe -l ngpus=2 
#PBS -q GPU-S
#PBS -o ~/per_erc/log/pbs_infer-sp.log
#PBS -e ~/per_erc/log/infer-sp.err.log 

source ~/miniconda3/etc/profile.d/conda.sh

cd ~/per_erc/
conda activate env_llm/

# predict on training data for "emotional context suggestion"  
DATA_FOLDER="./data/"
PROMPT_TYPE="fewshot-similar-window+person-default"
WINDOW=5
DATANAME="iemocap" 
# PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/iemocap_Llama-2-7b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_spdescV2_seed43_L1024_llmdescLlama-2-70b-chat-hf_ED100_idRun-simw5/"
# PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/iemocap_Llama-2-7b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_default_seed47_L1024_llmdescLlama-2-70b-chat-hf_ED100_idRun-simw5/"
# source ./scripts/infer_llm.sh  ${PATH_DEMOTIONAL_FIRST_PREDICTION}   ${DATA_FOLDER}  ${PROMPT_TYPE}  ${WINDOW} ${DATANAME}

# train new setting 
PROMPT_TYPE="fewshot-similar-window+person-default"
EP=3
LR_SCHEDULER="linear"
LR=3e-4
LORA_R=32
TOPK=0
MODEL_ID="meta-llama/Llama-2-70b-hf"   #  "meta-llama/Llama-2-7b-hf" # codellama/CodeLlama-7b-hf
EXTRACT_PROMTING_LLM_ID="Llama-2-70b-chat-hf" #Meta-Llama-3-8B-Instruct
MAX_SEQ_LEN=1024
MAX_STEPS=-1
EVAL_DELAY=100
FT_MODEL_ID="notrain-traceerc"


# # generate the data 
# python ./src/ft_llm.py   \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --re_gen_data   --seed 41  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     # --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} \

#  #
# for seed in  41 42 43 44 45 46 47 48 49 50    ;  
# do 
# python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --seed $seed   --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     # --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} \


# # done



# PROMPT_TYPE="fewshot-similar-window+person3sent-default" 
# for seed in  41 42 43 44 45  46 47 48 49 50 ;  
# do 
# # gen data 
# PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/${DATANAME}_Llama-2-70b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_${PROMPT_TYPE}_seed${seed}_L1024_llmdescLlama-2-70b-chat-hf_ED100_predefinedlb-False_idRun-notrain/"

# python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION}  --re_gen_data  \
#     #  --predefined_label_in_prompt  

# done



# PROMPT_TYPE="fewshot-similar-default"
# # generate the data 
# python ./src/ft_llm.py   \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --re_gen_data  --seed 41  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     # --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} \

#  #
# for seed in  41 42 43 44 45 46 47 48 49 50    ;  
# do 
# python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     # --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION} \

# done





# PROMPT_TYPE="fewshot-similar-traceerc" 
# DATANAME="iemocap" 
# for seed in  41 ;  
# do 
# # gen data 
# PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/${DATANAME}_Llama-2-70b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_fewshot-similar-window+person3sent-default_seed${seed}_L1024_llmdescLlama-2-70b-chat-hf_ED100_predefinedlb-False_idRun-notrain/"

# python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION}  --re_gen_data  \
#     #  --predefined_label_in_prompt  

# done


# PROMPT_TYPE="fewshot-similar-traceerc" 
# DATANAME="emorynlp" 
# for seed in  41 42 43 44 45 46 47 48 49 50    ;  
# do 
# # gen data 
# PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/${DATANAME}_Llama-2-70b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_fewshot-similar-window+person3sent-default_seed${seed}_L1024_llmdescLlama-2-70b-chat-hf_ED100_predefinedlb-False_idRun-/"

# python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
#     --base_model_id $MODEL_ID \
#     --ft_model_id  ""${FT_MODEL_ID} \
#     --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
#     --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
#     --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
#     --data_folder $DATA_FOLDER \
#     --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION}  --re_gen_data  \
#     #  --predefined_label_in_prompt  

# done



PROMPT_TYPE="fewshot-similar-traceerc" 
DATANAME="meld" 
for seed in   50    ;  
do 
# gen data 
PATH_DEMOTIONAL_FIRST_PREDICTION="finetuned_llm/${DATANAME}_Llama-2-70b-hf_ep3_step-1_lrs-linear0.0003_0shot_r32_w5_fewshot-similar-window+person3sent-default_seed${seed}_L2048_llmdescLlama-2-70b-chat-hf_ED100_predefinedlb-False_idRun-/"

python ./src/ft_llm.py  --do_eval_dev --do_eval_test \
    --base_model_id $MODEL_ID \
    --ft_model_id  ""${FT_MODEL_ID} \
    --lr_scheduler $LR_SCHEDULER --lr $LR   --lora_r $LORA_R --max_steps $MAX_STEPS --epoch ${EP} \
    --kshot $TOPK --window $WINDOW --data_name $DATANAME --prompting_type ${PROMPT_TYPE} --extract_prompting_llm_id $EXTRACT_PROMTING_LLM_ID   \
    --seed $seed  --max_seq_len $MAX_SEQ_LEN --eval_delay $EVAL_DELAY \
    --data_folder $DATA_FOLDER \
    --path_emotional_first_prediction ${PATH_DEMOTIONAL_FIRST_PREDICTION}  --re_gen_data  \
    #  --predefined_label_in_prompt  

done



wait

