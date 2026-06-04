import logging
import gc
import json
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from code_ast import code_parser, align_tokens_roberta, align_tokens

logger = logging.getLogger(__name__)


class TrainDataset(Dataset):
    def __init__(self, args, tokenizer, mode, file_name):
        self.inputs = []
        self.labels = []
        with open(file_name) as f:
            data = f.readlines()

        length = len(data)
        logger.info("Data size: %d" % (length))
        input_ids = []
        code_label_ids = []


        for idx, x in tqdm(enumerate(data), total=length):
            # if idx > 100:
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


            # print(len(clean_code_tokens), clean_code_tokens)
            # print(len(code_labels), code_labels)
            # print(label_num)
            # assert False

            code_label_ids.extend(code_labels)

            # print(len(code_label_ids))
            # print(len(input_ids))

            assert len(code_label_ids) == len(input_ids)




        # print(input_ids)
        # print(len(input_ids))
        # assert False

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



class lineEvalDatasetUnixcoder(Dataset):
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
            inputs = data["input"].replace("<EOL>", "</s>").split()
            inputs = inputs[1:]
            inputs = " ".join(inputs)
            source_tokens = [x for x in tokenizer.tokenize(inputs) if x != '\u0120']

            source_tokens = ["<s>", "<decoder-only>", "</s>"] + source_tokens[-(max_source_length - 3):]
            source_ids = tokenizer.convert_tokens_to_ids(source_tokens)

            padding_length = max_source_length - len(source_ids)
            source_ids += [tokenizer.pad_token_id] * padding_length

            # print(source_tokens)
            # assert False

            code_tokens = tokenizer.tokenize(inputs)
            clean_code_tokens = [x.replace('\u0120', '') for x in code_tokens]
            clean_code_tokens = ["<s>", "<decoder-only>", "</s>"] + clean_code_tokens
            clean_code_tokens.append("</s>")




            node_type, node_span = code_parser(inputs, lang="java")
            code_labels, label_num = align_tokens_roberta(args, clean_code_tokens, node_type, node_span)

            code_labels = code_labels[3: -1]
            new_code_labels = [50, 50, 50] + code_labels[-(max_source_length - 3):]

            padding_length = max_source_length - len(new_code_labels)
            new_code_labels += [51] * padding_length


            assert len(new_code_labels) == len(source_ids)

            # print(source_ids, len(source_ids))
            # print(new_code_labels, len(new_code_labels))
            # print("--------------")

            self.inputs.append(source_ids)
            self.gts.append(data["gt"])
            self.input_labels.append(new_code_labels)



    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, item):
        return (torch.tensor(self.inputs[item]),
                self.gts[item],
                torch.tensor(self.input_labels[item]))


