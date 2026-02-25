#!/usr/bin/env python3
"""
训练脚本
"""

import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.model.transformer import GPTModel
from src.data.tokenizer import SimpleTokenizer
from src.training.trainer import Trainer


def main():
    # 配置
    config = {
        'vocab_size': 10000,
        'd_model': 512,
        'num_layers': 8,
        'num_heads': 8,
        'd_ff': 2048,
        'seq_len': 256,
        'batch_size': 32,
        'epochs': 10,
        'learning_rate': 3e-4,
        'weight_decay': 0.1,
        'output_dir': './output',
        'eval_interval': 500,
        'sample_interval': 1000,
        'save_interval': 2000
    }
    
    print("=" * 60)
    print("从零训练大模型")
    print("=" * 60)
    
    # 加载或训练 tokenizer
    tokenizer_path = "tokenizer.json"
    tokenizer = SimpleTokenizer()
    
    if os.path.exists(tokenizer_path):
        print("加载已有的 tokenizer...")
        tokenizer.load(tokenizer_path)
    else:
        print("训练 tokenizer...")
        # 读取训练文本
        with open("data/train.txt", "r", encoding="utf-8") as f:
            text = f.read()
        tokenizer.train(text, vocab_size=config['vocab_size'])
        tokenizer.save(tokenizer_path)
    
    # 编码数据
    print("准备训练数据...")
    with open("data/train.txt", "r", encoding="utf-8") as f:
        train_text = f.read()
    train_data = tokenizer.encode(train_text)
    
    # 划分验证集
    split_idx = int(len(train_data) * 0.9)
    train_data, val_data = train_data[:split_idx], train_data[split_idx:]
    
    print(f"训练数据: {len(train_data)} tokens")
    print(f"验证数据: {len(val_data)} tokens")
    
    # 创建模型
    print("\n创建模型...")
    model = GPTModel(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        max_seq_len=config['seq_len']
    )
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params / 1e6:.2f}M")
    
    # 创建训练器
    trainer = Trainer(model, tokenizer, config)
    
    # 开始训练
    print("\n开始训练...")
    trainer.train(train_data, val_data)


if __name__ == "__main__":
    main()