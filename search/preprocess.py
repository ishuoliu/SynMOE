import json
import logging
import torch
import pickle
import random
from tqdm import tqdm
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

with open("myDictionary.pkl", "rb") as tf:
    label_dict = pickle.load(tf)


class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 code_tokens,
                 code_ids,
                 nl_tokens,
                 nl_ids,
                 url
                 ):
        self.code_tokens = code_tokens
        self.code_ids = code_ids
        self.nl_tokens = nl_tokens
        self.nl_ids = nl_ids
        self.url = url


def convert_examples_to_features(js, tokenizer, args):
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

    return InputFeatures(code_tokens=code_tokens, code_ids=code_ids,
                         nl_tokens=nl_tokens, nl_ids=nl_ids, url=js['url'] if "url" in js else js["retrieval_idx"])


class TextDataset(Dataset):
    def __init__(self, tokenizer, args, file_path=None):
        self.examples = []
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
                    temp["retrieval_idx"] = js[key]
                    temp['doc'] = ""
                    temp['docstring_tokens'] = ""
                    data.append(temp)
            elif "json" in file_path:
                for js in json.load(f):
                    data.append(js)

        if args.sampled_num > 0 and "train" in file_path:
            data = random.sample(data, args.sampled_num)

        for js in tqdm(data, total=len(data)):
            self.examples.append(convert_examples_to_features(js, tokenizer, args))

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
        return (torch.tensor(self.examples[i].code_ids), torch.tensor(self.examples[i].nl_ids))

#
# def load_dataset_example(tokenizer, args, file_path=None):
#     examples = []
#     data = []
#     with open(file_path) as f:
#         if "jsonl" in file_path:
#             for line in f:
#                 line = line.strip()
#                 js = json.loads(line)
#                 if 'function_tokens' in js:
#                     js['code_tokens'] = js['function_tokens']
#                 data.append(js)
#         elif "codebase" in file_path or "code_idx_map" in file_path:
#             js = json.load(f)
#             for key in js:
#                 temp = {}
#                 temp['code_tokens'] = key.split()
#                 temp["retrieval_idx"] = js[key]
#                 temp['doc'] = ""
#                 temp['docstring_tokens'] = ""
#                 data.append(temp)
#         elif "json" in file_path:
#             for js in json.load(f):
#                 data.append(js)
#
#     for js in tqdm(data, total=len(data)):
#         examples.append(convert_examples_to_features(js, tokenizer, args))
#
#     for idx, each in enumerate(examples):
#         examples[idx].code_tokens = [x.replace('\u0120', '') for x in each.code_tokens]
#         examples[idx].nl_tokens = [x.replace('\u0120', '') for x in each.nl_tokens]
#
#     dataset = TextDataset_example(examples, file_path)
#
#
#
#     # for idx, each in enumerate(examples):
#     #     if idx in [1, 3]:
#     #         continue
#     #
#     #     mid_code_tokens = []
#     #     for x in each.code_tokens:
#     #         if x not in ["<s>", "</s>", "<encoder-only>"]:
#     #             mid_code_tokens.append(x)
#     #
#     #     # print(mid_code_tokens)
#     #     example = " ".join(mid_code_tokens)
#     #
#     #     # print(example)
#     #     lang = "python"
#     #     node_type, node_span = code_parser(example, lang)
#     #     # print(node_span)
#     #
#     #     # make code_labels
#     #     num = 0
#     #     examples[idx].code_labels = []
#     #     for x in each.code_tokens:
#     #         if x in ["<s>", "</s>", "<encoder-only>"]:
#     #             examples[idx].code_labels.append(label_dict["tokenizer"])
#     #         else:
#     #             print(node_span[num], x)
#     #             print(idx)
#     #             assert node_span[num] == x, "Not Match!"
#     #             examples[idx].code_labels.append(label_dict[node_type[num]])
#     #             num += 1
#     #
#     #     padding_length = args.code_length - len(examples[idx].code_labels)
#     #     examples[idx].code_labels += [label_dict["padding"]] * padding_length
#     #
#     #     # make nl_labels
#     #     examples[idx].nl_labels = []
#     #     for x in each.nl_tokens:
#     #         if x in ["<s>", "</s>", "<encoder-only>"]:
#     #             examples[idx].nl_labels.append(label_dict["tokenizer"])
#     #         else:
#     #             examples[idx].nl_labels.append(label_dict["nl"])
#     #
#     #     padding_length = args.nl_length - len(examples[idx].nl_labels)
#     #     examples[idx].nl_labels += [label_dict["padding"]] * padding_length
#
#     return dataset, examples
#
#
# class TextDataset_example(Dataset):
#     def __init__(self, examples, file_path=None):
#         self.examples = examples
#
#         if "train" in file_path:
#             for idx, example in enumerate(self.examples[:1]):
#                 logger.info("*** Example ***")
#                 logger.info("idx: {}".format(idx))
#                 logger.info("code_tokens: {}".format([x.replace('\u0120', '_') for x in example.code_tokens]))
#                 logger.info("code_ids: {}".format(' '.join(map(str, example.code_ids))))
#                 logger.info("nl_tokens: {}".format([x.replace('\u0120', '_') for x in example.nl_tokens]))
#                 logger.info("nl_ids: {}".format(' '.join(map(str, example.nl_ids))))
#
#     def __len__(self):
#         return len(self.examples)
#
#     def __getitem__(self, i):
#         return (torch.tensor(self.examples[i].code_ids), torch.tensor(self.examples[i].nl_ids))
#

