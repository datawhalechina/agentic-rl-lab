# 把 ModelInput 的文本、图像 chunk 转为 Transformers 的同一条模型输入。

from base64 import b64decode
from io import BytesIO

import torch
from PIL import Image


def model_input_to_hf(model_input, tokenizer, processor, device):
    """返回 input_ids、attention_mask，以及图像存在时的视觉张量。

    Datum 已经写好 vision_start/vision_end。这里仅展开 image_pad，
    不重新套聊天模板，保证 Datum 的 action mask 和 target 位置不变。
    processor 可为 AutoProcessor，也可为 AutoImageProcessor。
    """
    chunks = getattr(model_input, "chunks", None)
    if chunks is None:
        tokens = list(model_input)
        inputs = torch.tensor([tokens], dtype=torch.long, device=device)
        return {"input_ids": inputs, "attention_mask": torch.ones_like(inputs)}

    if all(hasattr(chunk, "tokens") for chunk in chunks):
        # 纯文本 Datum：与图像路径共用同一条 input_ids 语义，但不触碰图像依赖。
        tokens = [int(value) for chunk in chunks for value in chunk.tokens]
        if not tokens:
            raise ValueError("模型输入为空")
        input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    images, image_chunks = [], []
    for chunk in chunks:
        if hasattr(chunk, "tokens"):
            continue
        if not hasattr(chunk, "data"):
            raise TypeError(f"无法读取模型输入 chunk: {type(chunk).__name__}")
        raw = chunk.data
        if isinstance(raw, str):
            raw = b64decode(raw, validate=True)
        with Image.open(BytesIO(raw)) as image:
            images.append(image.convert("RGB").copy())
        image_chunks.append(chunk)

    visual = {}
    image_lengths = []
    if images:
        if processor is None:
            raise ValueError("图像输入需要模型对应的 image processor")
        image_processor = getattr(processor, "image_processor", processor)
        visual = dict(image_processor(images=images, return_tensors="pt"))
        grid = visual.get("image_grid_thw")
        if grid is None or len(grid) != len(images):
            raise ValueError("视觉处理结果必须含逐图对应的 image_grid_thw")
        merge = int(getattr(image_processor, "merge_size", 2))
        image_lengths = [int(row.prod().item()) // (merge * merge) for row in grid]
        for chunk, length in zip(image_chunks, image_lengths, strict=True):
            expected = getattr(chunk, "expected_tokens", None)
            if expected is not None and int(expected) != length:
                raise ValueError(
                    f"图像 token 数不一致：Datum {expected}，processor {length}；"
                    "请使用同一模型版本和图像处理配置"
                )

    image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>") if images else None
    if images and (image_token is None or image_token == tokenizer.unk_token_id):
        raise ValueError("tokenizer 缺少 <|image_pad|>")
    lengths = iter(image_lengths)
    tokens, token_types = [], []
    for chunk in chunks:
        if hasattr(chunk, "tokens"):
            tokens.extend(int(value) for value in chunk.tokens)
            token_types.extend([0] * len(chunk.tokens))
        else:
            length = next(lengths)
            tokens.extend([int(image_token)] * length)
            token_types.extend([1] * length)
    if not tokens:
        raise ValueError("模型输入为空")
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    result = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        **{
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in visual.items()
        },
    }
    if images:
        # Transformers 的类型语义：0 文本、1 image_pad、2 video_pad。
        # 本输入由 ImageChunk 构造；vision_start/end 仍属于文本类型 0。
        if hasattr(processor, "create_mm_token_type_ids"):
            token_types = processor.create_mm_token_type_ids([tokens])[0]
        result["mm_token_type_ids"] = torch.tensor(
            [token_types], dtype=torch.long, device=device
        )
    return result
