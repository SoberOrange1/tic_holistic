"""
Minimal ViT + temporal TCN stack (cropped-face stream and blendshape stream).
"""
import torch
import torch.nn as nn
from torchvision import transforms
from transformers import ViTFeatureExtractor, ViTModel, ViTConfig
from PIL import Image

from holistic.models.pytorch_tcn import TCN

try:
    from peft import get_peft_model, LoraConfig, TaskType
except ImportError:
    get_peft_model = None
    LoraConfig = None
    TaskType = None


class ViTFrameEncoder(nn.Module):
    def __init__(self, model_name='trpakov/vit-face-expression', device=None, dropout=0.4,
                 use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 32,
                 lora_dropout: float = 0.1, lora_target_modules: list = None):
        super().__init__()
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = ViTConfig.from_pretrained(model_name)
        self.config.hidden_dropout_prob = dropout
        self.model = ViTModel.from_pretrained(model_name, config=self.config)
        self.feature_extractor = ViTFeatureExtractor.from_pretrained(model_name)
        self.use_lora = use_lora and get_peft_model is not None
        if self.use_lora:
            target_modules = lora_target_modules or ["query", "value"]
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION
            )
            self.model = get_peft_model(self.model, lora_config)
        try:
            if hasattr(self.model, 'gradient_checkpointing_enable'):
                self.model.gradient_checkpointing_enable()
            elif hasattr(self.model, 'model') and hasattr(self.model.model, 'gradient_checkpointing_enable'):
                self.model.model.gradient_checkpointing_enable()
        except Exception:
            pass
        self.model.to(self.device)
        self.hidden_dim = self.config.hidden_size

    def forward(self, images):
        device = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        if isinstance(images, Image.Image):
            images = [images]
        if isinstance(images, torch.Tensor):
            pixel_values = images.to(device)
        else:
            inputs = self.feature_extractor(images=images, return_tensors="pt")
            pixel_values = inputs['pixel_values'].to(device)
        with torch.set_grad_enabled(self.training and self.use_lora):
            if self.use_lora and hasattr(self.model, 'model'):
                outputs = self.model.model(pixel_values=pixel_values)
            else:
                outputs = self.model(pixel_values=pixel_values)
            if hasattr(outputs, 'last_hidden_state'):
                cls_embedding = outputs.last_hidden_state[:, 0, :]
            elif isinstance(outputs, dict) and 'last_hidden_state' in outputs:
                cls_embedding = outputs['last_hidden_state'][:, 0, :]
            elif hasattr(outputs, 'pooler_output'):
                cls_embedding = outputs.pooler_output
            else:
                cls_embedding = outputs[0][:, 0, :]
        return cls_embedding


class TemporalTCN(nn.Module):
    def __init__(self, tcn_config: dict):
        super().__init__()
        cfg = dict(tcn_config)
        pooling = cfg.pop('pooling_type', 'none')
        self.tcn = TCN(**cfg)
        self.output_dim = cfg.get('output_projection', cfg['num_channels'][-1])
        self.pooling_type = pooling

    def forward(self, x, interval: tuple = None, return_sequence: bool = False):
        x = self.tcn(x)
        seq = x
        if interval is not None:
            start, end = interval
            x = x[:, :, start:end]
        if self.pooling_type == 'none':
            x_pooled = None
        elif self.pooling_type == 'avg':
            x_pooled = x.mean(dim=-1)
        elif self.pooling_type == 'max':
            x_pooled, _ = x.max(dim=-1)
        elif self.pooling_type == 'interval_avg':
            x_pooled = x.mean(dim=-1) if interval is None else x[:, :, start:end].mean(dim=-1)
        else:
            raise ValueError(f"Unsupported pooling type: {self.pooling_type}")
        if return_sequence:
            return seq, x_pooled
        return x_pooled
