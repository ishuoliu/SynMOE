#!/bin/bash

model_name="deepseek-coder"
peft_name="lora"
train_mode="peft"

#--huggingface_name deepseek-ai/$model_name-1.3b-base \



## Training
#python main_dpsk.py \
#    --output_dir ./saved_models/$train_mode/$model_name/$peft_name/lr1e-3_p1 \
#    --model_type $model_name \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name deepseek-ai/$model_name-1.3b-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../dataset/javaCorpus/token_completion/train.txt \
#    --eval_data_file ../dataset/javaCorpus/token_completion/dev.txt \
#    --lit_file ../dataset/javaCorpus/literals.json \
#    --visible_devices 0 \
#    --num_train_epochs 1 \
#    --block_size 576 \
#    --train_batch_size 2 \
#    --eval_batch_size 2 \
#    --gradient_accumulation_steps 8 \
#    --learning_rate 1e-3 \
#    --expert_num 4 \
#    --max_grad_norm 1.0 \
#    --seed 42


# Evaluating Line
python main_dpsk.py \
    --output_dir ./saved_models/$train_mode/$model_name/$peft_name/lr1e-3_p1 \
    --model_type $model_name \
    --model_name_or_path ../pretrained/$model_name  \
    --huggingface_name deepseek-ai/$model_name-1.3b-base \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_test \
    --do_line \
    --test_data_file ../dataset/javaCorpus/token_completion/test.json \
    --lit_file ../dataset/javaCorpus/literals.json \
    --visible_devices 0 \
    --num_train_epochs 1 \
    --block_size 576 \
    --max_target_length 64 \
    --train_batch_size 2 \
    --eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-3 \
    --expert_num 4 \
    --max_grad_norm 1.0 \
    --seed 42



#!/bin/bash

model_name="deepseek-coder"
peft_name="ia3"
train_mode="peft"

#--huggingface_name deepseek-ai/$model_name-1.3b-base \



## Training
#python main_dpsk.py \
#    --output_dir ./saved_models/$train_mode/$model_name/$peft_name/lr1e-3_p1 \
#    --model_type $model_name \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name deepseek-ai/$model_name-1.3b-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../dataset/javaCorpus/token_completion/train.txt \
#    --eval_data_file ../dataset/javaCorpus/token_completion/dev.txt \
#    --lit_file ../dataset/javaCorpus/literals.json \
#    --visible_devices 0 \
#    --num_train_epochs 1 \
#    --block_size 576 \
#    --train_batch_size 2 \
#    --eval_batch_size 2 \
#    --gradient_accumulation_steps 8 \
#    --learning_rate 1e-3 \
#    --expert_num 4 \
#    --max_grad_norm 1.0 \
#    --seed 42


# Evaluating Line
python main_dpsk.py \
    --output_dir ./saved_models/$train_mode/$model_name/$peft_name/lr1e-3_p1 \
    --model_type $model_name \
    --model_name_or_path ../pretrained/$model_name  \
    --huggingface_name deepseek-ai/$model_name-1.3b-base \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_test \
    --do_line \
    --test_data_file ../dataset/javaCorpus/token_completion/test.json \
    --lit_file ../dataset/javaCorpus/literals.json \
    --visible_devices 0 \
    --num_train_epochs 1 \
    --block_size 576 \
    --max_target_length 64 \
    --train_batch_size 2 \
    --eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-3 \
    --expert_num 4 \
    --max_grad_norm 1.0 \
    --seed 42
