import argparse
import random
import numpy as np
import torch
import os
from transformers import RobertaModel, RobertaTokenizer, RobertaConfig


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYHTONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def parse_args():
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--train_data_file", default="../dataset/cosqa/cosqa-retrieval-train-19604.json", type=str,
                        help="The input training data file (a json file).")
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")
    parser.add_argument("--eval_data_file", default="../dataset/cosqa/cosqa-retrieval-dev-500.json", type=str,
                        help="An optional input evaluation data file to evaluate the MRR(a jsonl file).")
    parser.add_argument("--test_data_file", default="../dataset/cosqa/cosqa-retrieval-test-500.json", type=str,
                        help="An optional input test data file to test the MRR(a josnl file).")
    parser.add_argument("--codebase_file", default="../dataset/cosqa/code_idx_map.txt", type=str,
                        help="An optional input test data file to codebase (a jsonl file).")

    parser.add_argument("--model_type", default="codebert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--visible_devices", default="0", type=str,
                        help="The indices of visible GPUs")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")
    parser.add_argument("--huggingface_name", default="", type=str,
                        help="Optional pretrained LM name or path if not the same as model_name_or_path")

    parser.add_argument("--nl_length", default=128, type=int,
                        help="Optional NL input sequence length after tokenization.")
    parser.add_argument("--code_length", default=256, type=int,
                        help="Optional Code input sequence length after tokenization.")

    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the test set.")
    parser.add_argument("--do_zero_shot", action='store_true',
                        help="Whether to run eval on the test set.")
    parser.add_argument("--do_F2_norm", action='store_true',
                        help="Whether to run eval on the test set.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size for training.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size for evaluation.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=1, type=int,
                        help="Total number of training epochs to perform.")

    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")
    parser.add_argument('--peft_name', default="lora", type=str,
                        help="The PEFT Model name in implementation.")
    parser.add_argument('--train_mode', default="ft", type=str,
                        help="The used training mode, such as ft, peft……")
    parser.add_argument('--expert_num', type=int, default=1,
                        help="The expert number of MoE models.")
    parser.add_argument('--label_num', type=int, default=71)
    parser.add_argument('--hyper_lambda', type=float, default=0.5)
    parser.add_argument("--sampled_num", type=int, default=-1)

    # print arguments
    args = parser.parse_args()
    return args


def build_config_tokenizer_model(args):
    model_classes = {
        "codebert": (RobertaConfig, RobertaTokenizer, RobertaModel),
        "graphcodebert": (RobertaConfig, RobertaTokenizer, RobertaModel),
        "unixcoder": (RobertaConfig, RobertaTokenizer, RobertaModel)
    }

    config_class, tokenizer_class, model_class = model_classes[args.model_type]

    config = config_class.from_pretrained(args.model_name_or_path if args.model_name_or_path else args.huggingface_name)
    tokenizer = tokenizer_class.from_pretrained(args.model_name_or_path if args.model_name_or_path else args.huggingface_name)
    model = model_class.from_pretrained(args.model_name_or_path if args.model_name_or_path else args.huggingface_name)

    return config, tokenizer, model
