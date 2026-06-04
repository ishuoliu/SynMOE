import json
import logging
import torch
import random
import pickle
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import Dataset

from code_ast import code_parser, align_tokens

logger = logging.getLogger(__name__)


class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 code_tokens,
                 code_ids,
                 nl_tokens,
                 nl_ids,
                 url,
                 origin_code=None,
                 code_labels=None,
                 nl_labels=None,
                 ):
        self.code_tokens = code_tokens
        self.code_ids = code_ids
        self.nl_tokens = nl_tokens
        self.nl_ids = nl_ids
        self.url = url
        self.origin_code = origin_code
        self.code_labels = code_labels
        self.nl_labels = nl_labels


def convert_examples_to_features(js, tokenizer, args, is_codebase=False):
    """convert examples to token ids"""
    code = ' '.join(js['code_tokens']) if type(js['code_tokens']) is list else ' '.join(js['code_tokens'].split())
    code_tokens = tokenizer.tokenize(code)[:args.code_length -4]
    code_tokens = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token] + code_tokens + [tokenizer.sep_token]
    code_ids = tokenizer.convert_tokens_to_ids(code_tokens)
    padding_length = args.code_length - len(code_ids)
    code_ids += [tokenizer.pad_token_id] * padding_length

    nl = ' '.join(js['docstring_tokens']) if type(js['docstring_tokens']) is list else ' '.join(js['doc'].split())
    nl_tokens = tokenizer.tokenize(nl)[:args.nl_length - 4]
    nl_tokens = [tokenizer.cls_token, "<encoder-only>", tokenizer.sep_token] + nl_tokens + [tokenizer.sep_token]
    nl_ids = tokenizer.convert_tokens_to_ids(nl_tokens)
    padding_length = args.nl_length - len(nl_ids)
    nl_ids += [tokenizer.pad_token_id] * padding_length

    node_type, node_span = code_parser(js['code'], lang="python")
    clean_code_tokens = [x.replace('\u0120', '') for x in code_tokens]
    clean_nl_tokens = [x.replace('\u0120', '') for x in nl_tokens]

    code_labels, nl_labels, label_num = align_tokens(args, clean_code_tokens, node_type, node_span, clean_nl_tokens)

    # print(len(clean_code_tokens), clean_code_tokens)
    # print(len(clean_nl_tokens), clean_nl_tokens)
    # print(len(code_labels), code_labels)
    # print(len(nl_labels), nl_labels)
    # print(label_num)
    # assert False

    # emb_fn = nn.Embedding(label_num, args.expert_num)
    # code_label_emb = emb_fn(torch.tensor(code_labels))
    # nl_label_emb = emb_fn(torch.tensor(nl_labels))

    # print(type(code_ids))
    # print(code_label_emb.requires_grad)
    # assert False

    # return InputFeatures(code_tokens=code_tokens, code_ids=code_ids,
    #                      nl_tokens=nl_tokens, nl_ids=nl_ids, url=js['url'] if "url" in js else js["retrieval_idx"],
    #                      origin_code=js['code'], code_labels=code_label_emb, nl_labels=nl_label_emb)

    return InputFeatures(code_tokens=code_tokens, code_ids=code_ids,
                         nl_tokens=nl_tokens, nl_ids=nl_ids, url=js['url'] if "url" in js else js["retrieval_idx"],
                         origin_code=js['code'], code_labels=code_labels, nl_labels=nl_labels)


def load_dataset_example(tokenizer, args, file_path=None):
    examples = []
    data = []
    with open(file_path) as f:
        if "jsonl" in file_path:
            for line in f:
                line = line.strip()
                js = json.loads(line)
                if 'function_tokens' in js:
                    js['code_tokens'] = js['function_tokens']
                data.append(js)
        elif "codebase" in file_path or "code_idx_map" in file_path:
            js = json.load(f)
            for key in js:
                temp = {}
                temp['code_tokens'] = key.split()
                temp['code'] = key
                temp["retrieval_idx"] = js[key]
                temp['doc'] = ""
                temp['docstring_tokens'] = ""
                data.append(temp)
        elif "json" in file_path:
            for js in json.load(f):
                data.append(js)

    if args.sampled_num > 0 and "train" in file_path:
        data = random.sample(data, args.sampled_num)

    for idx, js in tqdm(enumerate(data), total=len(data)):
        if file_path == args.codebase_file:
            examples.append(convert_examples_to_features(js, tokenizer, args, is_codebase=True))
        else:
            examples.append(convert_examples_to_features(js, tokenizer, args, is_codebase=False))

    dataset = TextDataset_example(examples, file_path)

    return dataset, examples


class TextDataset_example(Dataset):
    def __init__(self, examples, file_path=None):
        self.examples = examples

        if "train" in file_path:
            for idx, example in enumerate(self.examples[:1]):
                logger.info("*** Example ***")
                logger.info("idx: {}".format(idx))
                logger.info("code_tokens: {}".format([x.replace('\u0120', '_') for x in example.code_tokens]))
                logger.info("code_ids: {}".format(' '.join(map(str, example.code_ids))))
                logger.info("nl_tokens: {}".format([x.replace('\u0120', '_') for x in example.nl_tokens]))
                logger.info("nl_ids: {}".format(' '.join(map(str, example.nl_ids))))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        # return (
        #     torch.tensor(self.examples[i].code_ids),
        #     torch.tensor(self.examples[i].nl_ids),
        #     self.examples[i].code_labels.clone().detach().requires_grad_(True),
        #     self.examples[i].nl_labels.clone().detach().requires_grad_(True)
        # )

        return (
            torch.tensor(self.examples[i].code_ids),
            torch.tensor(self.examples[i].nl_ids),
            torch.tensor(self.examples[i].code_labels),
            torch.tensor(self.examples[i].nl_labels)
        )


