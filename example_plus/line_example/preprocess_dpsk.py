import logging
import gc
import json
import torch
import random
from tqdm import tqdm
from torch.utils.data import Dataset
from code_ast import code_parser, align_tokens

logger = logging.getLogger(__name__)


class TrainDataset(Dataset):
    def __init__(self, args, tokenizer, mode, file_name):
        self.inputs = []
        self.labels = []
        with open(file_name) as f:
            data = f.readlines()

        if args.sampled_num > 0 and "train" in file_name:
            data = random.sample(data, args.sampled_num)

        length = len(data)
        logger.info("Data size: %d" % (length))
        input_ids = []
        code_label_ids = []


        for idx, x in tqdm(enumerate(data), total=length):
            # if idx > 20:
            #     break

            x = x.strip()
            if x.startswith("<s>") and x.endswith("</s>"):
                pass
            else:
                x = "<s> " + x + " </s>"

            try:
                code_tokens = tokenizer.tokenize(x)
                clean_code_tokens = [x.replace('\u0120', '') for x in code_tokens]
                input_ids.extend(tokenizer.convert_tokens_to_ids(code_tokens))
            except Exception:
                pass

            # create label
            if x.startswith("<s>"):
                x = x[3:]
            if x.endswith("</s>"):
                x = x[: -4]

            x = x[: 20000]
            node_type, node_span = code_parser(x, lang="java")
            code_labels, label_num = align_tokens(args, clean_code_tokens, node_type, node_span)



            code_label_ids.extend(code_labels)

            assert len(code_label_ids) == len(input_ids)


        del data
        gc.collect()

        length_token = len(input_ids)
        logger.info(f"tokens: {length_token}")

        for i in range(0, length_token - args.block_size, args.block_size):
            self.inputs.append(input_ids[i: i + args.block_size])
            self.labels.append(code_label_ids[i: i + args.block_size])
        del input_ids
        del code_label_ids
        gc.collect()

        logger.info(f"lines: {len(self.inputs), len(self.labels)}")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, item):
        return (torch.tensor(self.inputs[item]),
                torch.tensor(self.labels[item]))


# class TrainDataset(Dataset):
#     def __init__(self, args, tokenizer, mode, file_name):
#         self.inputs = []
#         with open(file_name) as f:
#             data = f.readlines()
#
#         length = len(data)
#         logger.info("Data size: %d" % (length))
#         input_ids = []
#
#         # max_l = {
#         #     "deepseek-coder": 16384,
#         #     "Qwen2.5-Coder": 32768,
#         # }
#
#         for idx, x in tqdm(enumerate(data), total=length):
#             x = x.strip()
#             if x.startswith("<s>") and x.endswith("</s>"):
#                 pass
#             else:
#                 x = "<s> " + x + " </s>"
#             try:
#                 input_ids.extend(tokenizer.encode(x))
#             except Exception:
#                 pass
#
#         del data
#         gc.collect()
#
#         length_token = len(input_ids)
#         logger.info(f"tokens: {length_token}")
#
#         for i in range(0, length_token - args.block_size, args.block_size):
#             self.inputs.append(input_ids[i: i + args.block_size])
#         del input_ids
#         gc.collect()
#
#         logger.info(f"lines: {len(self.inputs)}")
#
#     def __len__(self):
#         return len(self.inputs)
#
#     def __getitem__(self, item):
#         return torch.tensor(self.inputs[item])



class lineEvalDatasetdpsk(Dataset):
    def __init__(self, args, tokenizer, mode, file_name):
        with open(file_name) as f:
            datas = f.readlines()

        length = len(datas)
        logger.info("Data size: %d" % (length))
        self.inputs = []
        self.gts = []
        self.input_labels = []

        max_source_length = args.block_size - args.max_target_length

        for idx, data in tqdm(enumerate(datas), total=length):
            # if idx > 10:
            #     break


            data = json.loads(data.strip())

            code_tokens = tokenizer.tokenize(data["input"])
            clean_code_tokens = [x.replace('\u0120', '') for x in code_tokens]
            clean_code_tokens.append("</s>")
            code_ids = tokenizer.convert_tokens_to_ids(code_tokens)[-max_source_length:]

            x = data["input"].split()[1:]
            x = " ".join(x)

            node_type, node_span = code_parser(x, lang="java")
            code_labels, label_num = align_tokens(args, clean_code_tokens, node_type, node_span)
            code_labels = code_labels[: -1]
            code_labels = code_labels[-max_source_length:]

            assert len(code_labels) == len(code_ids)

            self.inputs.append(code_ids)
            self.gts.append(data["gt"])
            self.input_labels.append(code_labels)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, item):
        return (torch.tensor(self.inputs[item]),
                self.gts[item],
                torch.tensor(self.input_labels[item]))
