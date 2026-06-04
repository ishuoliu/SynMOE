#!/bin/bash

task_name="search_example"
model_name="unixcoder"
peft_name="moeia3"
train_mode="self_peft"


# Training
CUDA_VISIBLE_DEVICES=2 python main.py \
    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
    --model_name_or_path ../../pretrained/$model_name  \
    --huggingface_name microsoft/$model_name-base \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_train \
    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
    --visible_devices 2 \
    --num_train_epochs 10 \
    --code_length 256 \
    --nl_length 128 \
    --train_batch_size 32 \
    --eval_batch_size 32 \
    --gradient_accumulation_steps 1 \
    --expert_num 4 \
    --label_num 71 \
    --hyper_lambda 0.0 \
    --learning_rate 5e-3 \
    --seed 42

#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.1 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.2 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.3 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.4 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.5 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.6 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.7 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.8 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 0.9 \
#    --learning_rate 5e-3 \
#    --seed 42
#
#
#
## Training
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr5e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_train \
#    --train_data_file ../../dataset/cosqa/cosqa-retrieval-train-19604.json \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --label_num 71 \
#    --hyper_lambda 1.0 \
#    --learning_rate 5e-3 \
#    --seed 42
#


## Evaluating
#CUDA_VISIBLE_DEVICES=0 python main.py \
#    --output_dir ../saved_models/$task_name/cosqa/$train_mode/$model_name/lr1e-3 \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-base \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_test \
#    --eval_data_file ../../dataset/cosqa/cosqa-retrieval-dev-500.json \
#    --test_data_file ../../dataset/cosqa/cosqa-retrieval-test-500.json \
#    --codebase_file ../../dataset/cosqa/code_idx_map.txt \
#    --visible_devices 0 \
#    --num_train_epochs 10 \
#    --code_length 256 \
#    --nl_length 128 \
#    --train_batch_size 32 \
#    --eval_batch_size 32 \
#    --gradient_accumulation_steps 1 \
#    --expert_num 4 \
#    --learning_rate 1e-3 \
#    --seed 42

