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
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    parser.add_argument("--train_data_file", default="../../dataset/POJ-104/train.jsonl", type=str,
                        help="The input training data file (a jsonl file).")
    parser.add_argument("--eval_data_file", default="../../dataset/POJ-104/valid.jsonl", type=str,
                        help="An optional input evaluation data file to evaluate the perplexity on (a jsonl file).")
    parser.add_argument("--test_data_file", default="../../dataset/POJ-104/test.jsonl", type=str,
                        help="An optional input test data file to evaluate the perplexity on (a jsonl file).")

    parser.add_argument("--model_type", default="codebert", type=str,
                        help="The model architecture to be fine-tuned.")
    parser.add_argument("--model_name_or_path", default=None, type=str,
                        help="The model checkpoint for weights initialization.")
    parser.add_argument("--visible_devices", default="0", type=str,
                        help="The indices of visible GPUs")
    parser.add_argument("--huggingface_name", default="", type=str,
                        help="Optional pretrained LM name or path if not the same as model_name_or_path")

    parser.add_argument("--block_size", default=-1, type=int,
                        help="Optional input sequence length after tokenization.")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size", default=4, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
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
    parser.add_argument('--label_num', type=int, default=41)
    parser.add_argument('--hyper_lambda', type=float, default=0.5)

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
