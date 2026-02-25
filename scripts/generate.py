#!/usr/bin/env python3
"""
文本生成脚本
"""

import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model.transformer import GPTModel
from src.data.tokenizer import SimpleTokenizer


def main():
    import argparse
    parser = argparse.ArgumentParser(description="生成文本")
    parser.add_argument("--model", type=str, default="output/final_model.pt", help="模型路径")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json", help="Tokenizer 路径")
    parser.add_argument("--prompt", type=str, default="从前有座山", help="生成提示")
    parser.add_argument("--max-tokens", type=int, default=100, help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.8, help="温度")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k 采样")
    args = parser.parse_args()
    
    # 加载 tokenizer
    print("加载 tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.load(args.tokenizer)
    
    # 创建模型
    print("加载模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = GPTModel(
        vocab_size=len(tokenizer.vocab),
        d_model=512,
        num_layers=8,
        num_heads=8,
        d_ff=2048,
        max_seq_len=256
    )
    
    # 加载权重
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 编码输入
    input_ids = torch.tensor([tokenizer.encode(args.prompt)], device=device)
    
    print(f"\nPrompt: {args.prompt}")
    print("\n生成中...")
    
    # 生成
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k
        )
    
    # 解码输出
    generated_text = tokenizer.decode(output_ids[0].tolist())
    print(f"\n生成结果:\n{generated_text}")


if __name__ == "__main__":
    main()