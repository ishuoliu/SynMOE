import warnings
import torch
import torch.nn as nn
import re
import torch.nn.functional as F
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Union, Any
from transformers.pytorch_utils import Conv1D

from ..import_utils import is_bnb_available
from ..utils import (
    TRANSFORMERS_MODELS_TO_MOEIA3_FEEDFORWARD_MODULES_MAPPING,
    TRANSFORMERS_MODELS_TO_MOEIA3_TARGET_MODULES_MAPPING,
    PeftConfig,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
)
from .ia3 import (
    IA3Config,
    IA3Model,
    IA3Layer,
)

if is_bnb_available():
    import bitsandbytes as bnb


@dataclass
class MOEIA3Config(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`IA3Model`].

    Args:
        target_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to apply the adapter to. If this is specified, only the modules with the specified
            names will be replaced. When passing a string, a regex match will be performed. When passing a list of
            strings, either an exact match will be performed or it is checked if the name of the module ends with any
            of the passed strings. If this is specified as 'all-linear', then all linear/Conv1D modules are chosen,
            excluding the output layer. If this is not specified, modules will be chosen according to the model
            architecture. If the architecture is not known, an error will be raised -- in this case, you should specify
            the target modules manually.
        exclude_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to not apply the adapter. When passing a string, a regex match will be performed.
            When passing a list of strings, either an exact match will be performed or it is checked if the name of the
            module ends with any of the passed strings.
        feedforward_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to be treated as feedforward modules, as in the original paper. These modules will
            have (IA)³ vectors multiplied to the input, instead of the output. `feedforward_modules` must be a name or
            a subset of names present in `target_modules`.
        fan_in_fan_out (`bool`):
            Set this to True if the layer to replace stores weight like (fan_in, fan_out). For example, gpt-2 uses
            `Conv1D` which stores weights like (fan_in, fan_out) and hence this should be set to `True`.
        modules_to_save (`Optional[List[str]]`):
            List of modules apart from (IA)³ layers to be set as trainable and saved in the final checkpoint.
        init_ia3_weights (`bool`):
            Whether to initialize the vectors in the (IA)³ layers, defaults to `True`. Setting this to `False` is
            discouraged.
    """

    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": (
                "List of module names or regex expression of the module names to replace with (IA)³."
                "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$'."
                "This can also be a wildcard 'all-linear' which matches all linear/Conv1D layers except the output layer."
                "If not specified, modules will be chosen according to the model architecture, If the architecture is "
                "not known, an error will be raised -- in this case, you should specify the target modules manually."
            ),
        },
    )
    exclude_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={"help": "List of module names or regex expression of the module names to exclude from (IA)³."},
    )
    feedforward_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or a regex expression of module names which are feedforward"
            "For example, ['output.dense']"
        },
    )
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set this to True if the layer to replace stores weight like (fan_in, fan_out)"},
    )
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from (IA)^3 layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        },
    )
    init_ia3_weights: bool = field(
        default=True,
        metadata={"help": "Whether to initialize the vectors in the (IA)^3 layers."},
    )

    expert_num: int = field(default=2)
    hyper_lambda: float = field(default=0.5)
    label_num: int = field(default=100)

    def __post_init__(self):
        self.peft_type = PeftType.MOEIA3
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) else self.target_modules
        )
        self.exclude_modules = (
            set(self.exclude_modules) if isinstance(self.exclude_modules, list) else self.exclude_modules
        )
        self.feedforward_modules = (
            set(self.feedforward_modules) if isinstance(self.feedforward_modules, list) else self.feedforward_modules
        )

        # check if feedforward_modules is a subset of target_modules. run the check only if both are sets
        if isinstance(self.feedforward_modules, set) and isinstance(self.target_modules, set):
            if not self.feedforward_modules.issubset(self.target_modules):
                raise ValueError("`feedforward_modules` should be a subset of `target_modules`")


class MOEIA3Model(IA3Model):
    """
    Creates a Infused Adapter by Inhibiting and Amplifying Inner Activations ((IA)^3) model from a pretrained
    transformers model. The method is described in detail in https://arxiv.org/abs/2205.05638
    """

    prefix: str = "ia3_"

    def __init__(self, model, config, adapter_name):
        nn.Module.__init__(self)
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    def add_adapter(self, adapter_name, config=None):
        if config is not None:
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_moeia3_config(config, model_config)
            self.peft_config[adapter_name] = config
        self._find_and_replace(adapter_name)
        self._mark_only_adapters_as_trainable(self.model)
        if self.peft_config[adapter_name].inference_mode:   # if inference, also freeze lora layer
            _freeze_adapter(self.model, adapter_name)

    def _find_and_replace(self, adapter_name):
        ia3_config = self.peft_config[adapter_name]
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)
        if loaded_in_8bit and not is_bnb_available():
            raise ImportError(
                "To use IA3 with 8-bit quantization, please install the `bitsandbytes` package. "
                "You can install it with `pip install bitsandbytes`."
            )
        is_target_modules_in_base_model = False

        key_list = [key for key, _ in self.model.named_modules()]
        for key in key_list:
            kwargs = {
                "fan_in_fan_out": ia3_config.fan_in_fan_out,
                "init_ia3_weights": ia3_config.init_ia3_weights,
                "is_feedforward": self._check_target_module_feedforward(ia3_config, key),
                "expert_num": ia3_config.expert_num,
                "hyper_lambda": ia3_config.hyper_lambda,
                "label_num": ia3_config.label_num,
            }

            if isinstance(ia3_config.target_modules, str):
                target_module_found = re.fullmatch(ia3_config.target_modules, key)
            else:
                target_module_found = any(key.endswith(target_key) for target_key in ia3_config.target_modules)
            if target_module_found:
                if not is_target_modules_in_base_model:
                    is_target_modules_in_base_model = True
                parent, target, target_name = _get_submodules(self.model, key)
                bias = target.bias is not None
                if isinstance(target, MOEIA3Layer):
                    target.update_layer(adapter_name, ia3_config.init_ia3_weights)
                else:
                    if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
                        new_module = None
                        pass
                    else:
                        if isinstance(target, torch.nn.Linear):
                            in_features, out_features = target.in_features, target.out_features
                            if kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                                    "Setting fan_in_fan_out to False."
                                )
                                kwargs["fan_in_fan_out"] = ia3_config.fan_in_fan_out = False
                        elif isinstance(target, Conv1D):
                            in_features, out_features = (
                                target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                            )
                            if not kwargs["fan_in_fan_out"]:
                                warnings.warn(
                                    "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                                    "Setting fan_in_fan_out to True."
                                )
                                kwargs["fan_in_fan_out"] = ia3_config.fan_in_fan_out = True
                        else:
                            raise ValueError(
                                f"Target module {target} is not supported. "
                                f"Currently, only `torch.nn.Linear`, `torch.nn.Conv2d`, and `Conv1D` are supported."
                            )
                        new_module = MOEIA3Linear(adapter_name, in_features, out_features, **kwargs)

                    self._replace_module(parent, target_name, new_module, target)


        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {ia3_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _replace_module(self, parent, child_name, new_module, old_module):
        setattr(parent, child_name, new_module)
        new_module.weight = old_module.weight
        if old_module.bias is not None:
            new_module.bias = old_module.bias
        if getattr(old_module, "state", None) is not None:  # synchronize the state and device
            new_module.state = old_module.state
            new_module.to(old_module.weight.device)

        # dispatch to correct device
        for name, module in new_module.named_modules():
            if "ia3_" in name:
                module.to(old_module.weight.device)

    def _mark_only_adapters_as_trainable(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            if self.prefix not in n:
                p.requires_grad = False

    @staticmethod
    def _prepare_moeia3_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_MOEIA3_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = set(
                TRANSFORMERS_MODELS_TO_MOEIA3_TARGET_MODULES_MAPPING[model_config["model_type"]]
            )
        if peft_config.feedforward_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_MOEIA3_FEEDFORWARD_MODULES_MAPPING:
                raise ValueError("Please specify `feedforward_modules` in `peft_config`")
            peft_config.feedforward_modules = set(
                TRANSFORMERS_MODELS_TO_MOEIA3_FEEDFORWARD_MODULES_MAPPING[model_config["model_type"]]
            )
        return peft_config

    @staticmethod
    def _check_target_module_feedforward(ia3_config, key) -> bool:
        """
        A helper private method that checks if the target module `key` matches with a feedforward module specified in
        `ia3_config`
        """
        if isinstance(ia3_config.feedforward_modules, str):
            is_feedforward = bool(re.fullmatch(ia3_config.feedforward_modules, key))
        else:
            is_feedforward = any(key.endswith(target_key) for target_key in ia3_config.feedforward_modules)
        return is_feedforward

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            if name == "model":  # see #1892: prevent infinite recursion if class is not initialized
                raise
            return getattr(self.model, name)



class MOEIA3Layer(IA3Layer):
    # All names of layers that may contain adapter weights
    adapter_layer_names = ("ia3_l",)

    def __init__(self, is_feedforward: bool, in_features: int, out_features: int, expert_num: int):
        super().__init__(is_feedforward, in_features, out_features)
        self.ia3_l = nn.ModuleDict({})
        self.expert_num = expert_num

    def update_layer(self, adapter_name, init_ia3_weights):
        # This code works for linear layers, override for other layer types
        # Actual trainable parameters
        self.ia3_l[adapter_name] = MOEIA3_L(self.is_feedforward, self.in_features, self.out_features, self.expert_num)
        if init_ia3_weights:
            self.reset_ia3_parameters(adapter_name)
        self.to(self.weight.device)

    def reset_ia3_parameters(self, adapter_name):
        if adapter_name in self.ia3_l.keys():
            # initialize learned vector with torch.ones
            for i in range(self.expert_num):
                nn.init.constant_(self.ia3_l[adapter_name].moe_ia3_l[i], 1.0)


class MOEIA3Linear(nn.Linear, MOEIA3Layer):
    # (IA)^3 implemented in a dense layer
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        is_feedforward: bool = False,  # Set to True if the layer is treated as a feedforward layer
        init_ia3_weights: bool = True,  # whether to initialize IA3 weights
        **kwargs,
    ):
        init_ia3_weights = kwargs.pop("init_ia3_weights", True)
        self.expert_num = kwargs.pop("expert_num", True)
        self.hyper_lambda = kwargs.pop("hyper_lambda", True)
        self.label_num = kwargs.pop("label_num", True)

        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        MOEIA3Layer.__init__(self, is_feedforward=is_feedforward, in_features=in_features,
                             out_features=out_features, expert_num=self.expert_num)

        self.ia3_l_gate = nn.ModuleDict({})
        self.ia3_l_gate.update(nn.ModuleDict({adapter_name: Gate(in_features, self.expert_num)}))

        self.fan_in_fan_out = fan_in_fan_out

        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, init_ia3_weights)
        self.active_adapter = adapter_name

        self.emb_fn = nn.Embedding(self.label_num, self.expert_num)  # 71 needs to change
        self.soft_act = nn.Softmax(dim=2)

    def forward(self, x: torch.Tensor, **kwargs):
        dtype = previous_dtype = x.dtype


        # print(kwargs)
        # assert False, "here"
        # print(kwargs)
        # assert kwargs != {}, "empty"
        # print(kwargs['self_labels'].shape)



        hyper_lambda = self.hyper_lambda
        flag = False

        if kwargs == {}:
            # print("11111")
            flag = True
        else:
            # print("22222")
            token_labels = kwargs['self_labels']
            token_label_embs = self.emb_fn(torch.tensor(token_labels))
            token_label_embs = self.soft_act(token_label_embs)
            # print("11: ", token_label_embs.shape)

        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.merged:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        else:
            ia3_scaling = 1
            for active_adapter in [self.active_adapter]:
                if active_adapter not in self.ia3_l.keys():
                    continue
                dtype = self.ia3_l[active_adapter].moe_ia3_l[0].dtype
                expert_weight = self.ia3_l_gate[self.active_adapter](x)

                if flag:
                    new_expert_weight = expert_weight
                else:
                    new_expert_weight = (1 - hyper_lambda) * expert_weight + hyper_lambda * token_label_embs

                # print(expert_weight.shape)
                # assert False

                concat_expert = self.ia3_l[active_adapter].moe_ia3_l[0].flatten().unsqueeze(0)
                for i in range(self.expert_num):
                    if i == 0:
                        pass
                    else:
                        temp_expert = self.ia3_l[active_adapter].moe_ia3_l[i].flatten().unsqueeze(0)
                        concat_expert = torch.cat((concat_expert, temp_expert), 0)

                ia3_scaling *= new_expert_weight.matmul(concat_expert)


            if self.is_feedforward:
                x = x.to(dtype)
                # TODO: weight.dtype can be != self.ia3_l[self.active_adapters].dtype
                # e.g. bf16 vs fp32. Is that okay?
                interm = (x * ia3_scaling).to(previous_dtype)
                result = F.linear(interm, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            else:
                result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
                result_dtype = result.dtype
                result = (result * ia3_scaling).to(result_dtype)
        return result


class MOEIA3_L(nn.Module):
    '''MOE based IA3 block'''

    def __init__(self, is_feedforward, in_features, out_features, expert_num) -> None:
        super().__init__()
        self.is_feedforward = is_feedforward
        self.expert_num = expert_num
        self.in_features, self.out_features = in_features, out_features
        self.moe_ia3_l = nn.ParameterList([])

        if self.is_feedforward:
            weight = torch.randn((1, self.in_features))
        else:
            weight = torch.randn((self.out_features, 1))

        for _ in range(self.expert_num):
            self.moe_ia3_l.append(nn.Parameter(weight))


# class Expert(nn.Module):
#
#     def __init__(self, is_feedforward, in_features, out_features):
#         super().__init__()
#         self.is_feedforward = is_feedforward
#         self.in_features, self.out_features = in_features, out_features
#
#         if self.is_feedforward:
#             self.weight = torch.randn((1, self.in_features))
#         else:
#             self.weight = torch.randn((self.out_features, 1))
#
#         self.mlp = nn.ParameterDict({})
#         self.mlp["default"] = nn.Parameter(self.weight)


class Gate(nn.Module):

    def __init__(self, input_size, expert_num):
        super().__init__()
        # 使用embedding来代替线性层

        self.GateL = nn.Linear(input_size, expert_num, bias=False)
        self.act = nn.Softmax(dim=2)  # 第0维为batch size
        self.expert_num = expert_num

    def forward(self, x):
        y = self.GateL(x)
        y = self.act(y)

        # tmp_y = torch.max(y, 2)[0].unsqueeze(-1).repeat(1, 1, self.expert_num)
        # y_new = y.eq(tmp_y)

        return y

