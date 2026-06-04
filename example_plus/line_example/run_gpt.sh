#!/bin/bash

task_name="line_example"
model_name="CodeGPT"
peft_name="moeia3"
train_mode="self_peft"

#--huggingface_name microsoft/$model_name-small-java-adaptedGPT2 \


# Training
python main_gpt.py \
    --output_dir ../saved_models/$task_name/$train_mode/$model_name/$peft_name/lr5e-3_p1 \
    --model_type $model_name \
    --model_name_or_path ../pretrained/$model_name  \
    --huggingface_name microsoft/$model_name-small-java-adaptedGPT2 \
    --peft_name $peft_name \
    --train_mode $train_mode \
    --do_train \
    --train_data_file ../../dataset/javaCorpus/token_completion/train.txt \
    --eval_data_file ../../dataset/javaCorpus/token_completion/dev.txt \
    --test_data_file ../../dataset/javaCorpus/token_completion/test.json \
    --lit_file ../../dataset/javaCorpus/literals.json \
    --visible_devices 0 \
    --num_train_epochs 5 \
    --block_size 576 \
    --train_batch_size 4 \
    --eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 5e-3 \
    --expert_num 4 \
    --label_num 53 \
    --hyper_lambda 0.05 \
    --max_grad_norm 1.0 \
    --seed 42








## Evaluating Line
#python main_gpt.py \
#    --output_dir ../saved_models/$task_name/$train_mode/$model_name/$peft_name/lr2e-3_00 \
#    --model_type $model_name \
#    --model_name_or_path ../pretrained/$model_name  \
#    --huggingface_name microsoft/$model_name-small-java-adaptedGPT2 \
#    --peft_name $peft_name \
#    --train_mode $train_mode \
#    --do_test \
#    --do_line \
#    --test_data_file ../../dataset/javaCorpus/token_completion/test.json \
#    --lit_file ../../dataset/javaCorpus/literals.json \
#    --visible_devices 1 \
#    --num_train_epochs 1 \
#    --block_size 576 \
#    --max_target_length 64 \
#    --train_batch_size 4 \
#    --test_batch_size 1 \
#    --gradient_accumulation_steps 4 \
#    --learning_rate 2e-3 \
#    --expert_num 4 \
#    --label_num 53 \
#    --hyper_lambda 0.0 \
#    --max_grad_norm 1.0 \
#    --seed 42

