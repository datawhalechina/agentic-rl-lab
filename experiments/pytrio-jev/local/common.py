from peft import PeftConfig
from pathlib import Path
from transformers import AutoConfig

from calibration_state import model_identity

from local.distillation_ops import source_args
from local.sampling import make_torch_sampler
from local.torch_runtime import adapter_revision, load_adapter, load_base_model
from local.upstream import load_module, parse_original_args


def training_arguments(argv=None):
    """解析原训练参数，校验批大小、轮数和保存间隔后返回脚本及参数。"""
    source = load_module("pytrio-jev", "train.py")
    args = source_args(source, "pytrio-jev", argv, teacher=False, policy=False)
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.max_samples < 0
        or args.save_every < 0
    ):
        raise ValueError(
            "epochs、batch-size 必须大于 0；max-samples、save-every 必须非负"
        )
    return source, args


def inference_arguments(source, argv=None):
    """在原推理参数上增加本地设备、精度和模型版本选项。"""
    def add(parser):
        """向原参数解析器添加本地推理选项。"""
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    return parse_original_args(source, add, argv)


def resolve_identity(args) -> dict:
    """读取配置并固定基座版本，返回基座及适配器身份；不加载模型权重。"""
    if args.weights:
        config = PeftConfig.from_pretrained(args.weights)
        if not Path(args.base_model).is_dir():
            args.base_model = config.base_model_name_or_path or args.base_model
    args.revision = adapter_revision(args.weights, args.revision)
    config = AutoConfig.from_pretrained(args.base_model, revision=args.revision)
    args.revision = getattr(config, "_commit_hash", None) or args.revision
    return model_identity(args.base_model, args.revision, args.weights)


def load_sampler(args, *, identity: dict | None = None):
    """加载已确定版本的基座及可选 adapter，返回本地采样器和 tokenizer。"""
    if identity is None:
        resolve_identity(args)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    if args.weights:
        model = load_adapter(
            model, args.weights, is_trainable=False, torch_device="cpu"
        )
    return (
        make_torch_sampler(model, tokenizer, args, role="single_label_probe"),
        tokenizer,
    )
