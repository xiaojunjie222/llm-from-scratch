"""
简单 BPE Tokenizer 实现
"""

import json
import regex as re
from collections import defaultdict


class SimpleTokenizer:
    """
    简单的 BPE Tokenizer
    """
    def __init__(self):
        self.vocab = {}
        self.merges = []
        self.pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    
    def get_stats(self, tokens):
        """统计相邻 token 对的出现频率"""
        pairs = defaultdict(int)
        for word, freq in tokens.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs
    
    def merge_vocab(self, pair, tokens):
        """合并频率最高的 token 对"""
        bigram = re.escape(' '.join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        new_tokens = {}
        for word in tokens:
            new_word = pattern.sub(''.join(pair), word)
            new_tokens[new_word] = tokens[word]
        return new_tokens
    
    def train(self, text, vocab_size=10000):
        """训练 BPE"""
        print(f"Training BPE tokenizer with vocab size {vocab_size}...")
        
        # 预处理文本
        words = self.pattern.findall(text)
        tokens = {' '.join(list(word)) + ' </w>': 1 for word in words}
        
        # BPE 训练
        num_merges = vocab_size - 256  # 保留 256 个单字节
        for i in range(num_merges):
            pairs = self.get_stats(tokens)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            tokens = self.merge_vocab(best, tokens)
            self.merges.append(best)
            if i % 1000 == 0:
                print(f"Merge {i}/{num_merges}")
        
        # 构建词汇表
        self.vocab = {chr(i): i for i in range(256)}
        for i, merge in enumerate(self.merges):
            self.vocab[''.join(merge)] = 256 + i
        
        print(f"Training complete. Vocab size: {len(self.vocab)}")
    
    def encode(self, text):
        """编码文本为 token IDs"""
        words = self.pattern.findall(text)
        ids = []
        for word in words:
            word_tokens = list(word) + ['</w>']
            for merge in self.merges:
                bigram = re.escape(' '.join(merge))
                pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
                word_tokens_str = ' '.join(word_tokens)
                word_tokens_str = pattern.sub(''.join(merge), word_tokens_str)
                word_tokens = word_tokens_str.split()
            
            for token in word_tokens:
                if token in self.vocab:
                    ids.append(self.vocab[token])
                else:
                    # 未知 token，使用字节编码
                    for byte in token.encode('utf-8'):
                        ids.append(byte)
        return ids
    
    def decode(self, ids):
        """解码 token IDs 为文本"""
        inv_vocab = {v: k for k, v in self.vocab.items()}
        tokens = [inv_vocab.get(id, chr(id)) for id in ids]
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        return text.strip()
    
    def save(self, path):
        """保存 tokenizer"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab': self.vocab,
                'merges': self.merges
            }, f, ensure_ascii=False, indent=2)
    
    def load(self, path):
        """加载 tokenizer"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.vocab = data['vocab']
            self.merges = [tuple(merge) for merge in data['merges']]