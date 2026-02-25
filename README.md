# 从零构建大模型 (LLM From Scratch)

参考《Build a Large Language Model (From Scratch)》方法，使用 PyTorch 从零构建 Transformer 大模型。

## 项目特点

- 🏗️ **从零构建** - 不依赖 transformers 库，手写 Transformer
- 📚 **完整流程** - 数据预处理 → 模型构建 → 训练 → 推理
- 🔬 **原理清晰** - 每个组件都有详细注释
- ⚡ **轻量级** - 支持在单卡 GPU 上训练

## 项目结构

```
llm-from-scratch/
├── src/
│   ├── model/          # 模型架构
│   │   ├── transformer.py
│   │   ├── attention.py
│   │   ├── feedforward.py
│   │   └── embedding.py
│   ├── data/           # 数据处理
│   │   ├── dataset.py
│   │   └── tokenizer.py
│   ├── training/       # 训练
│   │   └── trainer.py
│   └── utils/          # 工具函数
├── scripts/            # 训练脚本
├── notebooks/          # Jupyter 教程
└── configs/            # 配置文件
```

## 模型架构

- **Tokenizer**: BPE (Byte Pair Encoding)
- **Architecture**: Decoder-only Transformer (类似 GPT)
- **Attention**: Multi-Head Self-Attention
- **Activation**: GELU
- **Normalization**: LayerNorm

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 准备数据
python scripts/prepare_data.py

# 训练模型
python scripts/train.py --config configs/gpt-small.yaml

# 推理测试
python scripts/generate.py --prompt "从前有座山"
```

## 模型配置

| 模型 | 参数量 | 层数 | 隐藏维度 | 注意力头数 |
|------|--------|------|----------|------------|
| GPT-Small | 124M | 12 | 768 | 12 |
| GPT-Medium | 350M | 24 | 1024 | 16 |
| GPT-Large | 774M | 36 | 1280 | 20 |

## 许可证

MIT