"""
Layered Icon Stack Reconstruction - End-to-End Multimodal PyTorch Pipeline
========================================================================
Designed for Kaggle (GPU: T4, P100, V100, or A100).
Trains a Vision-Language Grounding & Occlusion Ranking Network using HuggingFace SigLIP / CLIP.

Key Architecture:
1. Candidate Text Prompting (combining label_hint, group_hint, subgroup_hint, tag_hint).
2. Shared Vision & Text Encoders (SigLIP or CLIP).
3. Dual-Head Output:
   - Presence Head: Multi-label classification (24 logits -> Top 6 candidates).
   - Relative Depth Head: Continuous depth z_i for ordering back-to-front.
4. Loss Functions:
   - Presence: Asymmetric / BCE with Logits Loss.
   - Occlusion Ordering: Pairwise Margin Ranking Loss over target stack pairs.
5. Exact Competition Metric Local Validation.
"""

import os
import gc
import json
import math
import time
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from torchvision import transforms

from transformers import AutoModel, AutoTokenizer, AutoProcessor

from metric import evaluate_dataset, compute_row_score


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Config:
    # Environment & Paths
    KAGGLE_DIR = "/kaggle/input/datasets/chakrabhuanavdeva/layered-icon-stack-reconstruction"
    LOCAL_DIR = "./public"
    DATA_DIR = KAGGLE_DIR if os.path.exists(KAGGLE_DIR) else (LOCAL_DIR if os.path.exists(LOCAL_DIR) else ".")
    TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
    TEST_CSV = os.path.join(DATA_DIR, "test.csv")
    SAMPLE_SUB = os.path.join(DATA_DIR, "sample_submission.csv")
    IMAGE_DIR = DATA_DIR
    
    # Model
    MODEL_NAME = "google/siglip-base-patch16-256"  # or openai/clip-vit-base-patch32, google/siglip-so400m-patch14-384
    MAX_TEXT_LEN = 64
    IMAGE_SIZE = 256
    
    # Training Hyperparameters
    N_SPLITS = 5
    EPOCHS = 10
    BATCH_SIZE = 8
    ACCUM_STEPS = 2
    NUM_WORKERS = 0  # 0 prevents Python 3.12 multiprocessing DataLoader teardown issues
    LR_BACKBONE = 1e-5
    LR_HEAD = 1e-4
    WEIGHT_DECAY = 1e-2
    WARMUP_RATIO = 0.1
    
    # Loss Weights
    PRESENCE_WEIGHT = 1.0
    DEPTH_WEIGHT = 0.5
    DEPTH_MARGIN = 0.5
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42


def format_candidate_prompt(card: Dict[str, Any]) -> str:
    """Builds an informative natural language description for an icon card."""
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


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class IconStackDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor, tokenizer, img_base_dir: str, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.tokenizer = tokenizer
        self.img_base_dir = img_base_dir
        self.is_train = is_train

        # Adding augmentations to handle rotation, recoloring, and visual noise
        self.transform = transforms.Compose([
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ]) if is_train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_base_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)

        # Candidate cards parsing
        candidates = json.loads(row["candidate_cards"])
        aliases = [c["alias"] for c in candidates]
        prompts = [format_candidate_prompt(c) for c in candidates]
        
        # Targets
        presence_target = np.zeros(len(candidates), dtype=np.float32)
        depth_order = {}  # alias -> rank (0 is back, 5 is front)
        
        if self.is_train and "target_stack" in row and pd.notna(row["target_stack"]):
            target_stack = row["target_stack"].split()
            for rank, alias in enumerate(target_stack):
                if alias in aliases:
                    cand_idx = aliases.index(alias)
                    presence_target[cand_idx] = 1.0
                    depth_order[cand_idx] = rank  # 0..5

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
    
    # Flatten all prompts: B * 24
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
    
    presence_targets = torch.stack([item["presence_target"] for item in batch])
    depth_orders = [item["depth_order"] for item in batch]
    aliases_list = [item["aliases"] for item in batch]
    ids = [item["id"] for item in batch]
    targets = [item["target_stack"] for item in batch]
    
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


# ---------------------------------------------------------------------------
# Multimodal Model
# ---------------------------------------------------------------------------
class LayeredIconModel(nn.Module):
    def __init__(self, model_name: str = Config.MODEL_NAME):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        
        # Hidden dimension
        if hasattr(self.backbone.config, "vision_config"):
            hidden_dim = self.backbone.config.vision_config.hidden_size
            text_dim = self.backbone.config.text_config.hidden_size
        else:
            hidden_dim = self.backbone.config.hidden_size
            text_dim = hidden_dim
            
        # Cross-Attention for spatial grounding
        if hidden_dim != text_dim:
            self.text_proj = nn.Linear(text_dim, hidden_dim)
        else:
            self.text_proj = nn.Identity()

        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

        # Projection heads
        self.presence_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )
        
        self.depth_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def extract_features(self, pixel_values, input_ids, attention_mask=None):
        B = pixel_values.shape[0]

        # Vision features: get spatial patches (B, N, hidden_dim)
        vision_outputs = self.backbone.vision_model(pixel_values=pixel_values)
        spatial_img_feats = vision_outputs.last_hidden_state
        
        # Text features: (B * 24, text_dim)
        text_kwargs = {"input_ids": input_ids}
        if attention_mask is not None:
            text_kwargs["attention_mask"] = attention_mask
        text_outputs = self.backbone.text_model(**text_kwargs)

        # We still use the pooled text feature for each candidate prompt
        txt_feats = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") and text_outputs.pooler_output is not None else text_outputs.last_hidden_state[:, 0]
        txt_feats = self.text_proj(txt_feats) # (B * 24, hidden_dim)

        # Reshape to (B, 24, hidden_dim) to act as queries
        txt_queries = txt_feats.view(B, 24, -1)

        # Cross-attention: text queries visual patches
        # spatial_img_feats: (B, N, hidden_dim)
        attn_out, _ = self.cross_attn(query=txt_queries, key=spatial_img_feats, value=spatial_img_feats)
        
        # Add & Norm
        grounded_txt_feats = self.norm(txt_queries + attn_out) # (B, 24, hidden_dim)
        
        # Cross-modal paired representation (B*24, hidden_dim * 2)
        fused = torch.cat([grounded_txt_feats, txt_queries], dim=-1).view(B * 24, -1)
        
        presence_logits = self.presence_mlp(fused).view(B, 24)
        depth_scores = self.depth_mlp(fused).view(B, 24)
        
        return presence_logits, depth_scores

    def forward(self, pixel_values, input_ids, attention_mask=None):
        return self.extract_features(pixel_values, input_ids, attention_mask)


# ---------------------------------------------------------------------------
# Loss Computation
# ---------------------------------------------------------------------------
def compute_loss(presence_logits, depth_scores, presence_targets, depth_orders):
    """
    Computes combined multi-label presence BCE loss and pairwise depth margin ranking loss.
    """
    # 1. Presence Loss: BCEWithLogits
    pos_weight = torch.tensor([18.0 / 6.0], device=presence_logits.device)  # 6 positive, 18 negative
    presence_loss = F.binary_cross_entropy_with_logits(
        presence_logits, presence_targets, pos_weight=pos_weight
    )
    
    # 2. Depth Ranking Loss: Pairwise Margin Loss
    # For every pair (i, j) present in the image where i is behind j (rank_i < rank_j),
    # we penalize if depth_j - depth_i < margin (since depth increases from back to front)
    depth_loss = torch.tensor(0.0, device=presence_logits.device)
    pair_count = 0
    
    B = presence_logits.shape[0]
    for b in range(B):
        order_map = depth_orders[b]  # cand_idx -> rank (0..5)
        indices = list(order_map.keys())
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx_a = indices[i]
                idx_b = indices[j]
                rank_a = order_map[idx_a]
                rank_b = order_map[idx_b]
                
                # Ensure rank_a < rank_b (a is back, b is front)
                if rank_a > rank_b:
                    idx_a, idx_b = idx_b, idx_a
                    
                z_back = depth_scores[b, idx_a]
                z_front = depth_scores[b, idx_b]
                
                # Loss = max(0, margin - (z_front - z_back))
                depth_loss = depth_loss + F.relu(Config.DEPTH_MARGIN - (z_front - z_back))
                pair_count += 1
                
    if pair_count > 0:
        depth_loss = depth_loss / pair_count
        
    total_loss = Config.PRESENCE_WEIGHT * presence_loss + Config.DEPTH_WEIGHT * depth_loss
    return total_loss, presence_loss.item(), depth_loss.item()


# ---------------------------------------------------------------------------
# Training & Validation Loops
# ---------------------------------------------------------------------------
def predict_stack_for_sample(presence_probs: np.ndarray, depth_preds: np.ndarray, aliases: List[str]) -> List[str]:
    """Selects top-6 candidates by presence probability, then sorts them by ascending depth score."""
    # Top 6 by presence probability
    top6_indices = np.argsort(presence_probs)[-6:]  # lowest to highest
    
    # Sort the chosen 6 by their predicted depth (ascending: back to front)
    sorted_top6 = sorted(top6_indices, key=lambda idx: depth_preds[idx])
    
    return [aliases[i] for i in sorted_top6]


def train_one_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss, total_p_loss, total_d_loss = 0.0, 0.0, 0.0
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(pbar):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device) if "attention_mask" in batch else None
        presence_targets = batch["presence_targets"].to(device)
        depth_orders = batch["depth_orders"]
        
        presence_logits, depth_scores = model(pixel_values, input_ids, attention_mask)
        loss, p_loss, d_loss = compute_loss(presence_logits, depth_scores, presence_targets, depth_orders)
        
        loss = loss / Config.ACCUM_STEPS
        loss.backward()
        
        if (step + 1) % Config.ACCUM_STEPS == 0 or (step + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            
        total_loss += loss.item() * Config.ACCUM_STEPS
        total_p_loss += p_loss
        total_d_loss += d_loss
        pbar.set_postfix({"loss": f"{loss.item() * Config.ACCUM_STEPS:.4f}", "p_loss": f"{p_loss:.4f}", "d_loss": f"{d_loss:.4f}"})

    n = len(dataloader)
    return total_loss / n, total_p_loss / n, total_d_loss / n


@torch.no_grad()
def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device) if "attention_mask" in batch else None
        
        presence_logits, depth_scores = model(pixel_values, input_ids, attention_mask)
        
        presence_probs = torch.sigmoid(presence_logits).cpu().numpy()
        depth_preds = depth_scores.cpu().numpy()
        
        for b in range(len(batch["ids"])):
            pred_stack = predict_stack_for_sample(
                presence_probs[b], depth_preds[b], batch["aliases_list"][b]
            )
            all_preds.append(pred_stack)
            all_targets.append(batch["targets"][b])
            
    metrics = evaluate_dataset(all_preds, all_targets)
    return metrics


# ---------------------------------------------------------------------------
# Test Inference & Submission
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_submission(model, test_dataloader, output_csv: str, device):
    model.eval()
    submission_rows = []
    
    for batch in tqdm(test_dataloader, desc="Inference"):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device) if "attention_mask" in batch else None
        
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
            
    sub_df = pd.DataFrame(submission_rows)
    sub_df.to_csv(output_csv, index=False)
    print(f"Submission saved to {output_csv} with {len(sub_df)} rows.")
    return sub_df


# ---------------------------------------------------------------------------
# Main Execution Entrypoint
# ---------------------------------------------------------------------------
def main():
    print(f"Running on Device: {Config.DEVICE}")
    processor = AutoProcessor.from_pretrained(Config.MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    
    train_df = pd.read_csv(Config.TRAIN_CSV)
    print(f"Loaded {len(train_df)} training samples.")
    
    # 80/20 Train/Val Split
    val_df = train_df.sample(frac=0.2, random_state=Config.SEED)
    tr_df = train_df.drop(val_df.index)
    
    train_ds = IconStackDataset(tr_df, processor, tokenizer, Config.IMAGE_DIR, is_train=True)
    val_ds = IconStackDataset(val_df, processor, tokenizer, Config.IMAGE_DIR, is_train=True)
    
    train_loader = DataLoader(
        train_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor, tokenizer),
        num_workers=0
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor, tokenizer),
        num_workers=0
    )
    
    model = LayeredIconModel(Config.MODEL_NAME).to(Config.DEVICE)
    
    # Differential Learning Rates
    optimizer = AdamW([
        {"params": model.backbone.parameters(), "lr": Config.LR_BACKBONE},
        {"params": model.presence_mlp.parameters(), "lr": Config.LR_HEAD},
        {"params": model.depth_mlp.parameters(), "lr": Config.LR_HEAD},
    ], weight_decay=Config.WEIGHT_DECAY)
    
    total_steps = (len(train_loader) // Config.ACCUM_STEPS) * Config.EPOCHS
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    
    print("\nStarting Training...")
    best_score = 0.0
    for epoch in range(1, Config.EPOCHS + 1):
        loss, p_loss, d_loss = train_one_epoch(model, train_loader, optimizer, scheduler, Config.DEVICE)
        val_metrics = evaluate_model(model, val_loader, Config.DEVICE)
        
        print(f"Epoch {epoch:02d}/{Config.EPOCHS:02d} | "
              f"Train Loss: {loss:.4f} (P: {p_loss:.4f}, D: {d_loss:.4f}) | "
              f"Val Score: {val_metrics['mean_row_score']:.4f} | "
              f"P_F1: {val_metrics['mean_PresentF1']:.4f} | "
              f"OP_F1: {val_metrics['mean_OrderedPairF1']:.4f} | "
              f"Exact: {val_metrics['mean_ExactStack']:.4f}")
        
        if val_metrics["mean_row_score"] > best_score:
            best_score = val_metrics["mean_row_score"]
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  --> Saved new best model (Score: {best_score:.4f})")
            
    print("\nTraining Complete. Loading best model for Test Inference...")
    if os.path.exists(Config.TEST_CSV):
        test_df = pd.read_csv(Config.TEST_CSV)
        test_ds = IconStackDataset(test_df, processor, tokenizer, Config.IMAGE_DIR, is_train=False)
        test_loader = DataLoader(
            test_ds,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, processor, tokenizer),
            num_workers=0
        )
        model.load_state_dict(torch.load("best_model.pth"))
        generate_submission(model, test_loader, "submission.csv", Config.DEVICE)


if __name__ == "__main__":
    main()
