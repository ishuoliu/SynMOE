import copy
import torch.nn as nn
import torch
from peft import LoraConfig, TaskType, get_peft_model, PrefixTuningConfig, IA3Config, AdaLoraConfig, LoKrConfig, LoHaConfig


class PEFTModel(nn.Module):
    def __init__(self, encoder, args):
        super(PEFTModel, self).__init__()
        # encoder_copy = copy.deepcopy(encoder)

        if args.peft_name in ["lora"]:
            peft_config = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=64, lora_alpha=32,
                                     lora_dropout=0.1, target_modules=["query", "value"])
        elif args.peft_name in ["prefix"]:
            peft_config = PrefixTuningConfig(task_type=TaskType.FEATURE_EXTRACTION,
                                             inference_mode=False,
                                             num_virtual_tokens=20)
        elif args.peft_name in ["ia3"]:
            peft_config = IA3Config(peft_type="IA3",
                                    task_type="FEATURE_EXTRACTION",
                                    target_modules=["key", "value", "output.dense"],
                                    feedforward_modules=["output.dense"])
        elif args.peft_name in ["adalora"]:
            peft_config = AdaLoraConfig(peft_type="ADALORA", task_type="FEATURE_EXTRACTION", init_r=12, lora_alpha=32,
                                        lora_dropout=0.01)

        elif args.peft_name in ["lokr"]:
            peft_config = LoKrConfig(r=8, alpha=32, task_type="FEATURE_EXTRACTION",
                                     target_modules=["key", "query", "value", "dense"],
                                     rank_dropout=0.0, module_dropout=0.0, init_weights=True)

        elif args.peft_name in ["loha"]:
            peft_config = LoHaConfig(r=8, alpha=32, task_type="FEATURE_EXTRACTION",
                                     target_modules=["key", "query", "value", "dense"],
                                     rank_dropout=0.0, module_dropout=0.0, init_weights=True)

        else:
            assert False, "Invalid PEFT Name!"

        # self.encoder = get_peft_model(encoder, peft_config)
        # self.encoder.print_trainable_parameters()
        # self.encoder_code = self.encoder
        # self.encoder_nl = copy.deepcopy(self.encoder)

        self.encoder_code = get_peft_model(encoder, peft_config)
        self.encoder_code.print_trainable_parameters()
        self.encoder_nl = get_peft_model(copy.deepcopy(encoder), peft_config)


    def forward(self, code_inputs=None, nl_inputs=None):
        if code_inputs is not None:
            outputs = self.encoder_code(code_inputs, attention_mask=code_inputs.ne(1))[0]
            outputs = (outputs * code_inputs.ne(1)[:, :, None]).sum(1) / code_inputs.ne(1).sum(-1)[:, None]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)
        else:
            outputs = self.encoder_nl(nl_inputs, attention_mask=nl_inputs.ne(1))[0]
            outputs = (outputs * nl_inputs.ne(1)[:, :, None]).sum(1) / nl_inputs.ne(1).sum(-1)[:, None]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)

