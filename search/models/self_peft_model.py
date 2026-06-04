import copy
import torch.nn as nn
import torch
import sys
sys.path.append("../")
from reform_peft import (TaskType, get_peft_model, LoraConfig, PrefixTuningConfig,
                         IA3Config, MOELoraConfig, LayerMOELoraConfig, MOELoraPlusConfig,
                         MOEIA3Config, MMOELoraConfigS)


class SelfPEFTModel(nn.Module):
    def __init__(self, encoder, args):
        super(SelfPEFTModel, self).__init__()
        # encoder_copy = copy.deepcopy(encoder)

        if args.peft_name in ["lora"]:
            peft_config = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
                                     lora_dropout=0.1, target_modules=["query", "value"])
        elif args.peft_name in ["prefix"]:
            peft_config = PrefixTuningConfig(task_type=TaskType.FEATURE_EXTRACTION,
                                             inference_mode=False,
                                             num_virtual_tokens=20)
        elif args.peft_name in ["moelora"]:
            peft_config = MOELoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
                                        expert_num=args.expert_num,
                                        lora_dropout=0.1, target_modules=["query", "value"])
        elif args.peft_name in ["moeloraplus"]:
            peft_config = MOELoraPlusConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
                                            expert_num=args.expert_num,
                                            lora_dropout=0.1, target_modules=["query", "value"])

        # elif args.peft_name in ["layermoelora"]:
        #     peft_config = LayerMOELoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
        #                                 expert_num=args.expert_num,
        #                                 lora_dropout=0.1, target_modules=["query", "value"])

        elif args.peft_name in ["ia3"]:
            peft_config = IA3Config(peft_type="IA3",
                                    task_type="FEATURE_EXTRACTION",
                                    target_modules=["key", "value", "output.dense"],
                                    feedforward_modules=["output.dense"])
        elif args.peft_name in ["moeia3"]:
            peft_config = MOEIA3Config(peft_type="MOEIA3",
                                    task_type="FEATURE_EXTRACTION",
                                    expert_num=args.expert_num,
                                    target_modules=["key", "value", "output.dense"],
                                    feedforward_modules=["output.dense"])
        else:
            assert False, "Invalid PEFT Name!"

        # self.encoder = get_peft_model(encoder, peft_config)
        # self.encoder.print_trainable_parameters()
        # self.encoder_code = self.encoderxing
        # self.encoder_nl = copy.deepcopy(self.encoder)

        self.encoder_code = get_peft_model(encoder, peft_config)
        self.encoder_code.print_trainable_parameters()
        self.encoder_nl = get_peft_model(copy.deepcopy(encoder), peft_config)
        # self.encoder_nl.print_trainable_parameters()

    def forward(self, code_inputs=None, nl_inputs=None):
        if code_inputs is not None:
            outputs = self.encoder_code(code_inputs, attention_mask=code_inputs.ne(1))[0]
            outputs = (outputs * code_inputs.ne(1)[:, :, None]).sum(1) / code_inputs.ne(1).sum(-1)[:, None]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)
        else:
            outputs = self.encoder_nl(nl_inputs, attention_mask=nl_inputs.ne(1))[0]
            outputs = (outputs * nl_inputs.ne(1)[:, :, None]).sum(1) / nl_inputs.ne(1).sum(-1)[:, None]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)

