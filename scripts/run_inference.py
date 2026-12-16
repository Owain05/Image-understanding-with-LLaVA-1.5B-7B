"""
LLaVA-1.5-7B 图像理解推理脚本
单张图像问答推理，支持多种提问方式
"""

import argparse
import os
import sys
import torch
from PIL import Image
from pathlib import Path

# 确保LLaVA在路径中
LLAVA_PATH = str(Path(__file__).parent.parent.parent / "LLaVA")
if LLAVA_PATH not in sys.path:
    sys.path.insert(0, LLAVA_PATH)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria


def load_model(model_path: str, device: str = "cuda", load_4bit: bool = True):
    """加载LLaVA-1.5模型"""
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)

    load_kwargs = {}
    if load_4bit:
        load_kwargs["load_4bit"] = True
    else:
        load_kwargs["load_8bit"] = False

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=model_name,
        **load_kwargs
    )
    return tokenizer, model, image_processor, context_len, model_name


def inference_single(
    image_path: str,
    question: str,
    tokenizer,
    model,
    image_processor,
    model_name: str,
    temperature: float = 0.2,
    max_new_tokens: int = 512,
    conv_mode: str = None,
) -> str:
    """对单张图像进行推理"""
    # 加载并预处理图像
    image = Image.open(image_path).convert("RGB")
    image_tensor = image_processor.preprocess(image, return_tensors="pt")["pixel_values"].half().cuda()

    # 确定对话模板
    if conv_mode is None:
        if "llava" in model_name.lower():
            conv_mode = "llava_v1"
        else:
            conv_mode = "vicuna_v1"

    # 构建对话
    conv = conv_templates[conv_mode].copy()

    # 构建用户输入（添加图像token）
    if model.config.mm_use_im_start_end:
        inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
    else:
        inp = DEFAULT_IMAGE_TOKEN + "\n" + question

    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    # Tokenize
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).cuda()

    # 设置停止词
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

    # 推理
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            stopping_criteria=[stopping_criteria],
        )

    # 解码输出
    # With images, LLaVA's generate() returns only the new tokens, so slicing off
    # input_ids.shape[1] tokens (as older examples do) leaves an empty answer.
    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)].strip()

    return outputs


def main():
    parser = argparse.ArgumentParser(description="LLaVA-1.5图像理解推理")
    parser.add_argument("--model-path", type=str, default="liuhaotian/llava-v1.5-7b",
                        help="模型路径")
    parser.add_argument("--image-path", type=str, required=True, help="图像路径")
    parser.add_argument("--question", type=str, default="请描述这张图像。", help="问题")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--load-4bit", action="store_true", default=True, help="4bit量化加载")
    args = parser.parse_args()

    print(f"[INFO] 加载模型: {args.model_path}")
    tokenizer, model, image_processor, context_len, model_name = load_model(
        args.model_path, load_4bit=args.load_4bit
    )
    print(f"[INFO] 模型加载完成: {model_name}")

    print(f"[INFO] 图像: {args.image_path}")
    print(f"[INFO] 问题: {args.question}")

    answer = inference_single(
        image_path=args.image_path,
        question=args.question,
        tokenizer=tokenizer,
        model=model,
        image_processor=image_processor,
        model_name=model_name,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    print(f"\n[回答] {answer}")
    return answer


if __name__ == "__main__":
    main()
