import sys
import os
import gc
import json
from pathlib import Path
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from torchvision import transforms
from transformers import AutoModel, AutoTokenizer, AutoProcessor

# Config
class Config:
    MODEL_NAME = "google/siglip-large-patch16-256"
    MAX_TEXT_LEN = 64
    IMAGE_SIZE = 256

    # Training Hyperparameters
    EPOCHS = 12
    BATCH_SIZE = 4
    ACCUM_STEPS = 4
    NUM_WORKERS = 0
    LR_BACKBONE = 5e-6
    LR_HEAD = 5e-5
    WEIGHT_DECAY = 1e-2

    # Loss Weights
    PRESENCE_WEIGHT = 1.0
    DEPTH_WEIGHT = 0.5
    DEPTH_MARGIN = 0.5

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

def format_candidate_prompt(card: Dict[str, Any]) -> str:
    label = card.get("label_hint", "").strip()
    group = card.get("group_hint", "").strip()
    subgroup = card.get("subgroup_hint", "").strip()
    tags = card.get("tag_hint", "").strip()

    parts = [f"A 2D icon of {label}"]
    if group or subgroup:
        parts.append(f"in category {group}/{subgroup}")
    if tags:
        parts.append(f"with tags: {tags}")
    return ". ".join(parts) + "."

class IconStackDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor, tokenizer, img_base_dir: str, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.tokenizer = tokenizer
        self.img_base_dir = Path(img_base_dir)
        self.is_train = is_train

        self.transform = transforms.Compose([
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ]) if is_train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Adjusting the image path as per the usual layout
        img_path = self.img_base_dir / row["image_path"]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        candidates = json.loads(row["candidate_cards"])
        aliases = [c["alias"] for c in candidates]
        prompts = [format_candidate_prompt(c) for c in candidates]

        presence_target = np.zeros(len(candidates), dtype=np.float32)
        depth_order = {}

        if self.is_train and "target_stack" in row and pd.notna(row["target_stack"]):
            target_stack = row["target_stack"].split()
            for rank, alias in enumerate(target_stack):
                if alias in aliases:
                    cand_idx = aliases.index(alias)
                    presence_target[cand_idx] = 1.0
                    depth_order[cand_idx] = rank

        return {
            "image": image,
            "prompts": prompts,
            "aliases": aliases,
            "presence_target": torch.tensor(presence_target, dtype=torch.float32),
            "depth_order": depth_order,
            "id": row["id"],
            "target_stack": row.get("target_stack", "")
        }

def collate_fn(batch, processor, tokenizer):
    images = [item["image"] for item in batch]
    pixel_values = processor(images=images, return_tensors="pt")["pixel_values"]

    all_prompts = []
    for item in batch:
        all_prompts.extend(item["prompts"])

    text_inputs = tokenizer(
        all_prompts,
        padding="max_length",
        max_length=Config.MAX_TEXT_LEN,
        truncation=True,
        return_tensors="pt"
    )

    batch_dict = {
        "pixel_values": pixel_values,
        "input_ids": text_inputs["input_ids"],
        "presence_targets": torch.stack([item["presence_target"] for item in batch]),
        "depth_orders": [item["depth_order"] for item in batch],
        "aliases_list": [item["aliases"] for item in batch],
        "ids": [item["id"] for item in batch],
        "targets": [item["target_stack"] for item in batch]
    }
    if "attention_mask" in text_inputs:
        batch_dict["attention_mask"] = text_inputs["attention_mask"]
    return batch_dict

class LayeredIconModel(nn.Module):
    def __init__(self, model_name: str = Config.MODEL_NAME):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)

        if hasattr(self.backbone.config, "vision_config"):
            hidden_dim = self.backbone.config.vision_config.hidden_size
            text_dim = self.backbone.config.text_config.hidden_size
        else:
            hidden_dim = self.backbone.config.hidden_size
            text_dim = hidden_dim

        if hidden_dim != text_dim:
            self.text_proj = nn.Linear(text_dim, hidden_dim)
        else:
            self.text_proj = nn.Identity()

        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim*4, dropout=0.1, activation="gelu", batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)

        self.presence_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

        self.depth_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def extract_features(self, pixel_values, input_ids, attention_mask=None):
        B = pixel_values.shape[0]

        vision_outputs = self.backbone.vision_model(pixel_values=pixel_values)
        spatial_img_feats = vision_outputs.last_hidden_state

        text_kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            text_kwargs["attention_mask"] = attention_mask
        text_outputs = self.backbone.text_model(**text_kwargs)

        txt_feats = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") and text_outputs.pooler_output is not None else text_outputs.last_hidden_state[:, 0]
        txt_feats = self.text_proj(txt_feats)

        txt_queries = txt_feats.view(B, 24, -1)

        # Transformer decoder: queries are text features, memory is image features.
        # This gives both cross-attention to the image AND self-attention among the 24 candidates.
        grounded_fused_feats = self.transformer_decoder(tgt=txt_queries, memory=spatial_img_feats)

        flat_feats = grounded_fused_feats.view(B * 24, -1)

        presence_logits = self.presence_mlp(flat_feats).view(B, 24)
        depth_scores = self.depth_mlp(flat_feats).view(B, 24)

        return presence_logits, depth_scores

    def forward(self, pixel_values, input_ids, attention_mask=None):
        return self.extract_features(pixel_values, input_ids, attention_mask)

def sigmoid_focal_loss(inputs, targets, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
    """
    Compute binary focal loss.
    alpha: weighting factor for positive class
    gamma: focusing parameter to down-weight easy examples
    """
    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss

def compute_loss(presence_logits, depth_scores, presence_targets, depth_orders):
    # Use Focal Loss for presence to focus on heavily occluded (hard) icons
    presence_loss = sigmoid_focal_loss(presence_logits, presence_targets, alpha=0.75, gamma=2.0)

    depth_loss = torch.tensor(0.0, device=presence_logits.device)
    pair_count = 0

    B = presence_logits.shape[0]
    for b in range(B):
        order_map = depth_orders[b]
        indices = list(order_map.keys())
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx_a = indices[i]
                idx_b = indices[j]
                rank_a = order_map[idx_a]
                rank_b = order_map[idx_b]

                if rank_a > rank_b:
                    idx_a, idx_b = idx_b, idx_a

                z_back = depth_scores[b, idx_a]
                z_front = depth_scores[b, idx_b]

                depth_loss = depth_loss + F.relu(Config.DEPTH_MARGIN - (z_front - z_back))
                pair_count += 1

    if pair_count > 0:
        depth_loss = depth_loss / pair_count

    total_loss = Config.PRESENCE_WEIGHT * presence_loss + Config.DEPTH_WEIGHT * depth_loss
    return total_loss, presence_loss.item(), depth_loss.item()

def predict_stack_for_sample(presence_probs: np.ndarray, depth_preds: np.ndarray, aliases: List[str]) -> List[str]:
    top6_indices = np.argsort(presence_probs)[-6:]
    sorted_top6 = sorted(top6_indices, key=lambda idx: depth_preds[idx])
    return [aliases[i] for i in sorted_top6]

def main():
    if len(sys.argv) < 3:
        print("Usage: python solution.py <public_dir> <submission_out>")
        sys.exit(1)

    public_dir = Path(sys.argv[1])
    submission_out = Path(sys.argv[2])

    # 1. Load Data
    train_csv = public_dir / "train.csv"
    test_csv = public_dir / "test.csv"

    if train_csv.exists():
        train_df = pd.read_csv(train_csv)
    else:
        train_df = pd.DataFrame() # Fallback if only inferencing

    test_df = pd.read_csv(test_csv)

    processor = AutoProcessor.from_pretrained(Config.MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    model = LayeredIconModel(Config.MODEL_NAME).to(Config.DEVICE)

    # 2. Train and predict...
    if not train_df.empty:
        # Full training loop
        train_ds = IconStackDataset(train_df, processor, tokenizer, public_dir, is_train=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, processor, tokenizer),
            num_workers=0
        )

        optimizer = AdamW([
            {"params": model.backbone.parameters(), "lr": Config.LR_BACKBONE},
            {"params": model.presence_mlp.parameters(), "lr": Config.LR_HEAD},
            {"params": model.depth_mlp.parameters(), "lr": Config.LR_HEAD},
        ], weight_decay=Config.WEIGHT_DECAY)

        total_steps = (len(train_loader) // Config.ACCUM_STEPS) * Config.EPOCHS
        if total_steps == 0:
            total_steps = 1  # prevent ZeroDivisionError when dataset is very small
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

        print(f"Training on {len(train_df)} samples...")
        for epoch in range(1, Config.EPOCHS + 1):
            model.train()
            total_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader):
                pixel_values = batch["pixel_values"].to(Config.DEVICE)
                input_ids = batch["input_ids"].to(Config.DEVICE)
                attention_mask = batch["attention_mask"].to(Config.DEVICE) if "attention_mask" in batch else None
                presence_targets = batch["presence_targets"].to(Config.DEVICE)
                depth_orders = batch["depth_orders"]

                presence_logits, depth_scores = model(pixel_values, input_ids, attention_mask)
                loss, _, _ = compute_loss(presence_logits, depth_scores, presence_targets, depth_orders)

                loss = loss / Config.ACCUM_STEPS
                loss.backward()

                if (step + 1) % Config.ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                total_loss += loss.item() * Config.ACCUM_STEPS
            print(f"Epoch {epoch}/{Config.EPOCHS} Loss: {total_loss/len(train_loader):.4f}")

    # 3. Inference
    test_ds = IconStackDataset(test_df, processor, tokenizer, public_dir, is_train=False)
    test_loader = DataLoader(
        test_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor, tokenizer),
        num_workers=0
    )

    print(f"Inferencing on {len(test_df)} test samples...")
    model.eval()
    submission_rows = []

    with torch.no_grad():
        for batch in test_loader:
            pixel_values = batch["pixel_values"].to(Config.DEVICE)
            input_ids = batch["input_ids"].to(Config.DEVICE)
            attention_mask = batch["attention_mask"].to(Config.DEVICE) if "attention_mask" in batch else None

            presence_logits, depth_scores = model(pixel_values, input_ids, attention_mask)
            presence_probs = torch.sigmoid(presence_logits).cpu().numpy()
            depth_preds = depth_scores.cpu().numpy()

            for b in range(len(batch["ids"])):
                row_id = batch["ids"][b]
                pred_stack = predict_stack_for_sample(
                    presence_probs[b], depth_preds[b], batch["aliases_list"][b]
                )
                submission_rows.append({
                    "id": row_id,
                    "predicted_stack": " ".join(pred_stack)
                })

    submission = pd.DataFrame(submission_rows)
    submission_out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_out, index=False)
    print(f"Saved submission to {submission_out}")

if __name__ == "__main__":
    main()
