import torch
import torch.nn as nn
import torch
import sys
sys.path.append("../../")
from reform_peft_example import (TaskType, get_peft_model, LoraConfig, PrefixTuningConfig,
                         IA3Config, MOELoraConfig, LayerMOELoraConfig, MOEIA3Config,
                         MMOELoraConfigS)


class SelfPEFTModel(nn.Module):
    def __init__(self, encoder, config, tokenizer, args):
        super(SelfPEFTModel, self).__init__()

        # if args.peft_name in ["lora"]:
        #     peft_config = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
        #                              lora_dropout=0.1, target_modules=["query", "value"])
        # elif args.peft_name in ["prefix"]:
        #     peft_config = PrefixTuningConfig(task_type=TaskType.FEATURE_EXTRACTION,
        #                                      inference_mode=False,
        #                                      num_virtual_tokens=20)
        if args.peft_name in ["moelora"]:
            peft_config = MOELoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
                                        expert_num=args.expert_num,
                                        label_num=args.label_num,
                                        hyper_lambda=args.hyper_lambda,
                                        lora_dropout=0.1, target_modules=["query", "value"])
        elif args.peft_name in ["moeia3"]:
            peft_config = MOEIA3Config(peft_type="MOEIA3",
                                    task_type="FEATURE_EXTRACTION",
                                    expert_num=args.expert_num,
                                    label_num=args.label_num,
                                    hyper_lambda=args.hyper_lambda,
                                    target_modules=["key", "value", "output.dense"],
                                    feedforward_modules=["output.dense"])

        else:
            assert False, "Invalid PEFT Name!"

        self.encoder = get_peft_model(encoder, peft_config)
        self.encoder.print_trainable_parameters()

        self.config = config
        self.tokenizer = tokenizer
        self.args = args

    def forward(self, input_ids=None, p_input_ids=None, n_input_ids=None, labels=None,
                token_labels=None, p_token_labels=None, n_token_labels=None):
        # print(input_ids.shape)
        # print(p_input_ids.shape)
        # print(n_input_ids.shape)



        bs, _ = input_ids.size()
        input_ids = torch.cat((input_ids, p_input_ids, n_input_ids), 0)
        token_labels = torch.cat((token_labels, p_token_labels, n_token_labels), 0)


        # print(input_ids.shape)
        # print(input_ids.ne(1).shape)
        # assert False



        outputs = self.encoder(input_ids, attention_mask=input_ids.ne(1), self_labels=token_labels)[0]
        outputs = (outputs * input_ids.ne(1)[:, :, None]).sum(1) / input_ids.ne(1).sum(1)[:, None]
        outputs = torch.nn.functional.normalize(outputs, p=2, dim=1)
        outputs = outputs.split(bs, 0)

        prob_1 = (outputs[0] * outputs[1]).sum(-1) * 20
        prob_2 = (outputs[0] * outputs[2]).sum(-1) * 20
        temp = torch.cat((outputs[0], outputs[1]), 0)
        temp_labels = torch.cat((labels, labels), 0)
        prob_3 = torch.mm(outputs[0], temp.t()) * 20
        mask = labels[:, None] == temp_labels[None, :]
        prob_3 = prob_3 * (1 - mask.float()) - 1e9 * mask.float()

        prob = torch.softmax(torch.cat((prob_1[:, None], prob_2[:, None], prob_3), -1), -1)
        loss = torch.log(prob[:, 0] + 1e-10)
        loss = -loss.mean()
        return loss, outputs[0]