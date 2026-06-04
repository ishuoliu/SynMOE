#!/bin/bash

model_name="codebert"
peft_name="ia3"
train_mode="self_peft"

# Training
CUDA_VISIBLE_DEVICES=2 python main.py \
    --output_dir ./saved_models/cosqa/$train_mode/$model_name/lr1e-3 \
    --model_name_or_path ../pretrained/$model_name  \
    --huggingface_name microsoft/$model_name-base \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_train \
    --train_data_file ../dataset/cosqa/cosqa-retrieval-train-19604.json \
    --eval_data_file ../dataset/cosqa/cosqa-retrieval-test-500.json \
    --codebase_file ../dataset/cosqa/code_idx_map.txt \
    --visible_devices 2 \
    --num_train_epochs 10 \
    --code_length 256 \
    --nl_length 128 \
    --train_batch_size 32 \
    --eval_batch_size 32 \
    --gradient_accumulation_steps 1 \
    --expert_num 4 \
    --learning_rate 1e-3 \
    --seed 42

## Evaluating
#python main.py \
#    --output_dir ./saved_models/cosqa/$train_mode/$model_name/lr2e-2 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_test \
#    --eval_data_file ../dataset/cosqa/cosqa-retrieval-dev-500.json \
#    --test_data_file ../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 3 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --learning_rate 2e-2 \
#    --seed 42

