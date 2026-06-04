import json
import logging
import torch
import random
from tqdm import tqdm
from torch.utils.data import Dataset
from code_ast import code_parser, align_tokens

logger = logging.getLogger(__name__)


class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 input_tokens,
                 input_ids,
                 index,
                 label,
                 origin_code=None,
                 token_labels=None,
                 ):
        self.input_tokens = input_tokens
        self.input_ids = input_ids
        self.index = index
        self.label = label
        self.origin_code = origin_code
        self.token_labels = token_labels


def convert_examples_to_features(js ,tokenizer ,args):
    """convert examples to token ids"""
    code = ' '.join(js['code'].split())
    code_tokens = tokenizer.tokenize(code)[:args.block_size-4]
    source_tokens = [tokenizer.cls_token, "<encoder_only>", tokenizer.sep_token] + code_tokens + [tokenizer.sep_token]
    source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
    padding_length = args.block_size - len(source_ids)
    source_ids += [tokenizer.pad_token_id] * padding_length

    node_type, node_span = code_parser(js['code'], lang="cpp")
    clean_source_tokens = [x.replace('\u0120', '') for x in source_tokens]
    code_labels, label_num = align_tokens(args, clean_source_tokens, node_type, node_span)


    # print(len(source_tokens), source_tokens)
    # print(len(clean_source_tokens), clean_source_tokens)
    # print(len(code_labels), code_labels)
    # print(label_num)
    # assert False


    return InputFeatures(input_tokens=source_tokens, input_ids=source_ids,
                         index=js['index'], label=int(js['label']),
                         origin_code=js['code'], token_labels=code_labels)


def load_dataset_example(tokenizer, args, file_path=None):
    print("load_dataset_example")
    examples = []
    data = []
    with open(file_path) as f:
        for line in f:
            line = line.strip()
            js = json.loads(line)
            data.append(js)
    for idx, js in tqdm(enumerate(data), total=len(data)):
        # if idx > 1000:
        #     break

        examples.append(convert_examples_to_features(js, tokenizer, args))

    dataset = TextDataset_example(examples, file_path)
    return dataset, examples


class TextDataset_example(Dataset):
    def __init__(self, examples, file_path=None):
        self.examples = examples

        if 'train' in file_path:
            for idx, example in enumerate(self.examples[:1]):
                logger.info("*** Example ***")
                logger.info("idx: {}".format(idx))
                logger.info("label: {}".format(example.label))
                logger.info("input_tokens: {}".format([x.replace('\u0120', '_') for x in example.input_tokens]))
                logger.info("input_ids: {}".format(' '.join(map(str, example.input_ids))))

        self.label_examples = {}
        for e in self.examples:
            if e.label not in self.label_examples:
                self.label_examples[e.label] = []
            self.label_examples[e.label].append(e)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        label = self.examples[i].label
        index = self.examples[i].index
        labels = list(self.label_examples)
        labels.remove(label)
        while True:
            shuffle_example = random.sample(self.label_examples[label], 1)[0]
            if shuffle_example.index != index:
                p_example = shuffle_example
                break
        n_example = random.sample(self.label_examples[random.sample(labels, 1)[0]], 1)[0]

        return (torch.tensor(self.examples[i].input_ids),
                torch.tensor(p_example.input_ids),
                torch.tensor(n_example.input_ids),
                torch.tensor(label),
                torch.tensor(self.examples[i].token_labels),
                torch.tensor(p_example.token_labels),
                torch.tensor(n_example.token_labels),
                )



# class TextDataset(Dataset):
#     def __init__(self, tokenizer, args, file_path=None):
#         self.examples = []
#         data = []
#         with open(file_path) as f:
#             for line in f:
#                 line = line.strip()
#                 js = json.loads(line)
#                 data.append(js)
#         for js in tqdm(data, total=len(data)):
#             self.examples.append(convert_examples_to_features(js, tokenizer, args))
#         if 'train' in file_path:
#             for idx, example in enumerate(self.examples[:1]):
#                 logger.info("*** Example ***")
#                 logger.info("idx: {}".format(idx))
#                 logger.info("label: {}".format(example.label))
#                 logger.info("input_tokens: {}".format([x.replace('\u0120' ,'_') for x in example.input_tokens]))
#                 logger.info("input_ids: {}".format(' '.join(map(str, example.input_ids))))
#         self.label_examples = {}
#         for e in self.examples:
#             if e.label not in self.label_examples:
#                 self.label_examples[e.label ] =[]
#             self.label_examples[e.label].append(e)
#
#     def __len__(self):
#         return len(self.examples)
#
#     def __getitem__(self, i):
#         label = self.examples[i].label
#         index = self.examples[i].index
#         labels = list(self.label_examples)
#         labels.remove(label)
#         while True:
#             shuffle_example = random.sample(self.label_examples[label] ,1)[0]
#             if shuffle_example.index != index:
#                 p_example = shuffle_example
#                 break
#         n_example = random.sample(self.label_examples[random.sample(labels ,1)[0]] ,1)[0]
#
#         return (torch.tensor(self.examples[i].input_ids) ,torch.tensor(p_example.input_ids),
#                 torch.tensor(n_example.input_ids) ,torch.tensor(label))