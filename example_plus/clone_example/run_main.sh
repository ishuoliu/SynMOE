#!/bin/bash

task_name="clone_example"
model_name="unixcoder"
peft_name="moelora"
train_mode="self_peft"

#microsoft/$model_name-base


# Training
CUDA_VISIBLE_DEVICES=2 python main.py \
    --output_dir ../saved_models/$task_name/POJ-104/$train_mode/$model_name/$peft_name/lr2e-4 \
    --model_name_or_path ../../pretrained/$model_name \
    --huggingface_name microsoft/$model_name-base \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_train \
    --train_data_file ../../dataset/POJ-104/train.jsonl \
    --eval_data_file ../../dataset/POJ-104/test.jsonl \
    --visible_devices 2 \
    --num_train_epochs 5 \
    --block_size 400 \
    --train_batch_size 8 \
    --eval_batch_size 16 \
    --expert_num 4 \
    --label_num 41 \
    --hyper_lambda 0.0 \
    --learning_rate 2e-4 \
    --max_grad_norm 1.0 \
    --seed 42


## Evaluating
#python main.py \
#    --output_dir ./saved_models/POJ-104/$train_mode/$model_name/$peft_name/lr5e-4 \
#    --model_name_or_path ../pretrained/$model_name \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_test \
#    --eval_data_file ../dataset/POJ-104/valid.jsonl \
#    --test_data_file ../dataset/POJ-104/test.jsonl \
#    --visible_devices 2 \
#    --num_train_epochs 5 \
#    --block_size 400 \
#    --train_batch_size 8 \
#    --eval_batch_size 16 \
#    --expert_num 4 \
#    --learning_rate 5e-4 \
#    --max_grad_norm 1.0 \
#    --seed 42


