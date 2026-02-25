"""
训练脚本
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import os


class TextDataset(Dataset):
    """文本数据集"""
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len
    
    def __len__(self):
        return len(self.data) - self.seq_len
    
    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx+self.seq_len], dtype=torch.long)
        y = torch.tensor(self.data[idx+1:idx+self.seq_len+1], dtype=torch.long)
        return x, y


class Trainer:
    """模型训练器"""
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 3e-4),
            weight_decay=config.get('weight_decay', 0.1)
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('max_steps', 10000)
        )
    
    def train(self, train_data, val_data=None):
        """训练模型"""
        print(f"Training on {self.device}")
        
        # 创建数据加载器
        train_dataset = TextDataset(train_data, self.config['seq_len'])
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0
        )
        
        # 训练循环
        self.model.train()
        step = 0
        best_val_loss = float('inf')
        
        for epoch in range(self.config['epochs']):
            print(f"\nEpoch {epoch + 1}/{self.config['epochs']}")
            
            pbar = tqdm(train_loader, desc="Training")
            for batch_idx, (x, y) in enumerate(pbar):
                x, y = x.to(self.device), y.to(self.device)
                
                # 前向传播
                logits, loss = self.model(x, y)
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                self.optimizer.step()
                self.scheduler.step()
                
                # 更新进度条
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'})
                
                step += 1
                
                # 验证
                if val_data is not None and step % self.config.get('eval_interval', 500) == 0:
                    val_loss = self.evaluate(val_data)
                    print(f"\nStep {step}: val_loss = {val_loss:.4f}")
                    
                    # 保存最佳模型
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        self.save_checkpoint(f"{self.config['output_dir']}/best_model.pt")
                
                # 生成样本
                if step % self.config.get('sample_interval', 1000) == 0:
                    self.generate_sample()
                
                # 保存检查点
                if step % self.config.get('save_interval', 2000) == 0:
                    self.save_checkpoint(f"{self.config['output_dir']}/checkpoint_{step}.pt")
        
        # 保存最终模型
        self.save_checkpoint(f"{self.config['output_dir']}/final_model.pt")
        print("\nTraining complete!")
    
    def evaluate(self, val_data):
        """评估模型"""
        self.model.eval()
        val_dataset = TextDataset(val_data, self.config['seq_len'])
        val_loader = DataLoader(val_dataset, batch_size=self.config['batch_size'])
        
        total_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                total_loss += loss.item()
        
        self.model.train()
        return total_loss / len(val_loader)
    
    def generate_sample(self):
        """生成样本文本"""
        self.model.eval()
        prompt = "从前有座山"
        input_ids = torch.tensor([self.tokenizer.encode(prompt)], device=self.device)
        
        with torch.no_grad():
            output_ids = self.model.generate(input_ids, max_new_tokens=50, temperature=0.8)
        
        generated_text = self.tokenizer.decode(output_ids[0].tolist())
        print(f"\nSample generation:\n{generated_text}\n")
        self.model.train()
    
    def save_checkpoint(self, path):
        """保存检查点"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }, path)
        print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"Checkpoint loaded: {path}")