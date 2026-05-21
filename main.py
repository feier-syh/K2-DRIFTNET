#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings
warnings.simplefilter("ignore", UserWarning)

import argparse
import pathlib
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import shutil
from typing import List, Optional, Tuple
from collections import deque
import random

# 导入生成器
try:
    from model_channel_shuffle import Generator
except ImportError:
    raise ImportError("请确保 model_channel_shuffle.py 文件存在，且包含 Generator 类")

# 导入数据相关
try:
    from data.mri_data import DataTransform, SliceData
    from data.subsample import create_mask_for_mask_type
except ImportError:
    raise ImportError("请确保 data 模块存在，或调整导入路径")

try:
    from models.evaluation import evaluate_recon
except ImportError:
    def evaluate_recon(*args, **kwargs):
        print("[Warning] evaluate_recon 未找到，跳过评估")


# ==================== 样本队列（论文 A.8）====================

class SampleQueue:
    def __init__(
        self,
        max_per_class: int = 128,
        max_unconditional: int = 1000,
        feature_dim: int = 512,
        num_classes: Optional[int] = None,
        device: str = 'cuda'
    ):
        self.max_per_class = max_per_class
        self.max_unconditional = max_unconditional
        self.feature_dim = feature_dim
        self.device = device
        self.class_queues = {}
        self.unconditional_queue = deque(maxlen=max_unconditional)

    def push(self, features: torch.Tensor, labels: Optional[torch.Tensor] = None):
        features = features.detach().cpu()
        if labels is None:
            for feat in features:
                self.unconditional_queue.append(feat)
        else:
            labels = labels.cpu() if labels.is_cuda else labels
            for feat, label in zip(features, labels):
                label_key = int(label.item())
                if label_key not in self.class_queues:
                    self.class_queues[label_key] = deque(maxlen=self.max_per_class)
                self.class_queues[label_key].append(feat)

    def sample(
        self,
        batch_size: int,
        labels: Optional[torch.Tensor] = None,
        include_unconditional: bool = False,
        num_unconditional: int = 0
    ) -> torch.Tensor:
        samples = []
        if labels is not None:
            labels = labels.cpu().numpy() if labels.is_cuda else labels.numpy()
            for label in labels:
                label_key = int(label)
                if label_key in self.class_queues and len(self.class_queues[label_key]) > 0:
                    queue = self.class_queues[label_key]
                    idx = random.randint(0, len(queue) - 1)
                    samples.append(queue[idx])
                else:
                    if self.class_queues:
                        random_class = random.choice(list(self.class_queues.keys()))
                        queue = self.class_queues[random_class]
                        idx = random.randint(0, len(queue) - 1)
                        samples.append(queue[idx])
                    else:
                        samples.append(torch.zeros(self.feature_dim))
        else:
            all_samples = []
            for queue in self.class_queues.values():
                all_samples.extend(list(queue))
            if all_samples:
                indices = random.choices(range(len(all_samples)), k=batch_size)
                samples = [all_samples[i] for i in indices]
            else:
                samples = [torch.zeros(self.feature_dim) for _ in range(batch_size)]

        if include_unconditional and num_unconditional > 0:
            if len(self.unconditional_queue) > 0:
                indices = random.choices(range(len(self.unconditional_queue)), k=num_unconditional)
                for idx in indices:
                    samples.append(self.unconditional_queue[idx])
            else:
                for _ in range(num_unconditional):
                    samples.append(torch.zeros(self.feature_dim))

        result = torch.stack(samples, dim=0).to(self.device)
        return result

    def get_stats(self) -> dict:
        stats = {
            'unconditional_size': len(self.unconditional_queue),
            'num_classes': len(self.class_queues),
            'total_samples': sum(len(q) for q in self.class_queues.values()) + len(self.unconditional_queue)
        }
        for label, queue in self.class_queues.items():
            stats[f'class_{label}_size'] = len(queue)
        return stats


from mae_pretrain import Encoder  # 请确保 mae_pretrain.py 中存在 Encoder 类

class MAEFeatureEncoder(nn.Module):
    """
    使用预训练 MAE 的编码器作为多尺度特征提取器。
    按照 Drifting Models 论文 Appendix A.5 引入空间和 Patch 级特征提取。
    为避免 OOM，对空间和 patch 特征进行采样，每个 stage 总特征数 ≈ 1000。
    修改点：
        - 每种特征类型独立返回，不拼接
        - 不对特征进行 L2 归一化（后续使用 apply_feature_norm 进行基于距离的归一化）
        - feature_dims 按特征组顺序构造，确保与 forward 返回顺序一致
    """
    def __init__(self, mae_checkpoint_path, args, base_width=64, max_spatial=64):
        super().__init__()
        self.max_spatial = max_spatial
        self.encoder = Encoder(in_ch=1, base_width=base_width)

        print(f"==========> Loading MAE encoder from: {mae_checkpoint_path} <==========")
        if not os.path.exists(mae_checkpoint_path):
            raise FileNotFoundError(f"找不到 MAE 模型文件: {mae_checkpoint_path}")

        state_dict = torch.load(mae_checkpoint_path, map_location=args.device)
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                new_state_dict[k[8:]] = v
            elif k.startswith('module.encoder.'):
                new_state_dict[k[15:]] = v
        if not new_state_dict:
            new_state_dict = state_dict

        self.encoder.load_state_dict(new_state_dict, strict=False)

        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

        self.stage_channels = [base_width, base_width*2, base_width*4, base_width*8]
        # 构造特征组维度列表，顺序与 forward 中 append 的顺序一致
        self.feature_dims = [1]  # 输入层特征
        for c in self.stage_channels:
            # 每个 stage 依次添加：spatial, global_mean, global_std, mean_2, std_2, mean_4, std_4
            self.feature_dims.extend([c] * 7)

    def _sample_features(self, feat, max_samples):
        """对特征 tensor [B, L, C] 进行采样，返回 [B, max_samples, C]"""
        B, L, C = feat.shape
        if L <= max_samples:
            return feat
        indices = torch.randperm(L, device=feat.device)[:max_samples]
        return feat[:, indices, :]

    def forward(self, x):
        """
        返回: 列表，每个元素为 [B, L_i, C_i] 的特征张量，其中 L_i 为特征数量（采样后），C_i 为通道数。
        """
        if x.shape[1] == 2:
            x = torch.sqrt(x[:,0:1]**2 + x[:,1:2]**2 + 1e-8)
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)

        all_features = []

        # 输入层特征 (mean of squares) - 形状 [B, 1, 1]
        x_sq_mean = (x ** 2).mean(dim=[2,3], keepdim=True)  # [B, 1, 1, 1]
        x_sq_mean = x_sq_mean.view(x.size(0), 1, 1)          # [B, 1, 1]
        all_features.append(x_sq_mean)

        feats = self.encoder(x)  # 列表 [stage1, stage2, stage3, stage4]

        for feat in feats:
            B, C, H, W = feat.shape

            # (a) spatial locations
            spatial = feat.permute(0, 2, 3, 1).reshape(B, H*W, C)
            spatial = self._sample_features(spatial, self.max_spatial)
            all_features.append(spatial)

            # (b) global mean
            global_mean = feat.mean(dim=[2,3], keepdim=True).view(B, 1, C)  # [B,1,C]
            all_features.append(global_mean)

            # (c) global std
            global_std = feat.std(dim=[2,3], keepdim=True).view(B, 1, C)    # [B,1,C]
            all_features.append(global_std)

            # (d) 2x2 patches mean
            patches_2x2 = F.unfold(feat, kernel_size=2, stride=2)  # [B, C*4, L_2]
            L_2 = patches_2x2.shape[-1]
            patches_2x2 = patches_2x2.view(B, C, 4, L_2).permute(0, 3, 1, 2)  # [B, L_2, C, 4]
            mean_2 = patches_2x2.mean(dim=-1)   # [B, L_2, C]
            mean_2 = self._sample_features(mean_2, self.max_spatial)
            all_features.append(mean_2)

            # (e) 2x2 patches std
            std_2 = patches_2x2.std(dim=-1)     # [B, L_2, C]
            std_2 = self._sample_features(std_2, self.max_spatial)
            all_features.append(std_2)

            # (f) 4x4 patches mean
            patches_4x4 = F.unfold(feat, kernel_size=4, stride=4)  # [B, C*16, L_4]
            L_4 = patches_4x4.shape[-1]
            patches_4x4 = patches_4x4.view(B, C, 16, L_4).permute(0, 3, 1, 2)  # [B, L_4, C, 16]
            mean_4 = patches_4x4.mean(dim=-1)   # [B, L_4, C]
            mean_4 = self._sample_features(mean_4, self.max_spatial)
            all_features.append(mean_4)

            # (g) 4x4 patches std
            std_4 = patches_4x4.std(dim=-1)     # [B, L_4, C]
            std_4 = self._sample_features(std_4, self.max_spatial)
            all_features.append(std_4)

        return all_features  # 长度固定：1 + 4*7 = 29


# ==================== 漂移场计算核心（支持核类型）====================

def compute_V(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temperature: float,
    mask_self: bool = True,
    kernel_type: str = 'laplacian'
) -> torch.Tensor:
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    N_neg = y_neg.shape[0]
    device = x.device

    dist_pos = torch.cdist(x, y_pos, p=2)          # (N, N_pos)
    dist_neg = torch.cdist(x, y_neg, p=2)          # (N, N_neg)

    if mask_self and N == N_neg:
        mask = torch.eye(N, device=device) * 1e6
        dist_neg = dist_neg + mask

    if kernel_type == 'laplacian':
        logit_pos = -dist_pos / temperature
        logit_neg = -dist_neg / temperature
    elif kernel_type == 'gaussian':
        logit_pos = -(dist_pos ** 2) / temperature
        logit_neg = -(dist_neg ** 2) / temperature
    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    logit = torch.cat([logit_pos, logit_neg], dim=1)

    A_row = torch.softmax(logit, dim=1)
    A_col = torch.softmax(logit, dim=0)
    A = torch.sqrt(A_row * A_col)

    A_pos = A[:, :N_pos]
    A_neg = A[:, N_pos:]

    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)

    drift_pos = torch.mm(W_pos, y_pos)
    drift_neg = torch.mm(W_neg, y_neg)

    V = drift_pos - drift_neg
    return V


def compute_V_multi_temperature(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temperatures: list = [0.02, 0.05, 0.1],
    mask_self: bool = True,
    normalize_each: bool = False,
    kernel_type: str = 'laplacian'
) -> torch.Tensor:
    V_total = torch.zeros_like(x)
    for tau in temperatures:
        V_tau = compute_V(x, y_pos, y_neg, tau, mask_self, kernel_type)
        if normalize_each:
            V_norm = torch.sqrt(torch.mean(V_tau ** 2) + 1e-8)
            V_tau = V_tau / V_norm
        V_total = V_total + V_tau
    return V_total


# ==================== 多特征 Drifting Loss（支持样本队列）====================

class DriftingLoss(nn.Module):
    """
    多特征漂移损失计算模块，支持从样本队列采样正样本以增大有效样本数。
    对每个特征组独立计算漂移损失，并将所有损失求和。
    """
    def __init__(
        self,
        feature_encoder: nn.Module,
        temperatures: list = [0.02, 0.05, 0.1],
        v_scale: float = 1.0,
        apply_feature_norm: bool = False,
        apply_drift_norm: bool = False,
        kernel_type: str = 'laplacian',
        use_queue: bool = True,
        queue_size_per_class: int = 128,
        queue_size_unconditional: int = 1000,
        num_classes: Optional[int] = None,
        device: str = 'cuda',
        apply_post_norm: bool = False,
    ):
        super().__init__()
        self.feature_encoder = feature_encoder
        self.temperatures = temperatures
        self.v_scale = v_scale
        self.apply_feature_norm = apply_feature_norm
        self.apply_drift_norm = apply_drift_norm
        self.kernel_type = kernel_type
        self.use_queue = use_queue
        self.device = device
        self.apply_post_norm = apply_post_norm
        if use_queue:
            self.queues = [
                SampleQueue(
                    max_per_class=queue_size_per_class,
                    max_unconditional=queue_size_unconditional,
                    feature_dim=dim,
                    num_classes=num_classes,
                    device=device
                ) for dim in feature_encoder.feature_dims
            ]
            print(f"[DriftingLoss] 启用样本队列: {len(self.queues)} 个特征组, "
                  f"每类 {queue_size_per_class}, 无条件 {queue_size_unconditional}")
        else:
            self.queues = None

    def update_queues(self, x_pos: torch.Tensor, labels: Optional[torch.Tensor] = None):
        if not self.use_queue or self.queues is None:
            return

        feat_pos_list = self.feature_encoder(x_pos)

        for i, feat_pos in enumerate(feat_pos_list):
            B, L, C = feat_pos.shape
            feat_flat = feat_pos.reshape(B * L, C)
            self.queues[i].push(feat_flat, labels)

    def normalize_feature(self, feat, feat_pos):
        with torch.no_grad():
            dist = torch.cdist(feat, feat_pos, p=2).mean()
            C = feat.shape[-1]
            S = dist / math.sqrt(C) + 1e-8
        return feat / S

    def compute_scale(self, feat, ref):
        with torch.no_grad():
            dist = torch.cdist(feat, ref, p=2).mean()
            C = feat.shape[-1]
            S = dist / math.sqrt(C) + 1e-8
        return S

    def forward(
            self,
            x_gen,
            x_pos,
            x_neg=None,
            labels: Optional[torch.Tensor] = None,
            use_queue_samples: bool = True,
            num_queue_samples: int = 64,
            include_unconditional: bool = False,
            num_unconditional: int = 0
    ):
        if x_neg is None:
            x_neg = x_gen

        # 提取所有特征组
        feat_gen_list = self.feature_encoder(x_gen)  # 每个元素 [B, L, C]
        feat_pos_list = self.feature_encoder(x_pos)
        feat_neg_list = self.feature_encoder(x_neg)

        total_loss = 0.0
        drift_norms = []
        queue_stats = []
        drift_fields = []  # 新增：存储每个特征组的漂移场

        for i, (fg, fp, fn) in enumerate(zip(feat_gen_list, feat_pos_list, feat_neg_list)):
            B, L, C = fg.shape

            # 展平位置维度
            fg_flat = fg.reshape(B * L, C)  # [N_gen, C], N_gen = B*L
            fp_flat = fp.reshape(B * L, C)  # [N_pos, C]
            fn_flat = fn.reshape(B * L, C)  # [N_neg, C]

            # 从队列采样额外的正样本（如果启用）
            if self.use_queue and use_queue_samples and self.queues is not None:
                fp_queue = self.queues[i].sample(
                    batch_size=num_queue_samples,
                    labels=labels[:num_queue_samples] if labels is not None and len(
                        labels) >= num_queue_samples else None,
                    include_unconditional=include_unconditional,
                    num_unconditional=num_unconditional
                )  # [Q, C]
                all_pos = torch.cat([fp_flat, fp_queue], dim=0)  # [N_pos + Q, C]
            else:
                all_pos = fp_flat

            # 所有样本（用于特征归一化）
            all_samples = torch.cat([fg_flat.detach(), all_pos, fn_flat.detach()],
                                    dim=0)  # [N_gen + N_pos+Q + N_neg, C]

            # ----- 特征归一化 (公式21) -----
            if self.apply_feature_norm:
                # 计算平均距离 / sqrt(C)
                with torch.no_grad():
                    # 计算 fg_flat 与所有样本的成对距离
                    dist_mat = torch.cdist(fg_flat, all_samples, p=2)  # [N_gen, N_all]
                    mean_dist = dist_mat.mean()
                    scale = mean_dist / (C ** 0.5)
                    scale = scale.clamp_min(1e-6)
                # 归一化特征
                fg_norm = fg_flat / scale
                all_pos_norm = all_pos / scale
                fn_norm = fn_flat / scale
            else:
                fg_norm = fg_flat
                all_pos_norm = all_pos
                fn_norm = fn_flat

            # ----- 多温度漂移场计算（带漂移归一化）-----
            V_total = torch.zeros_like(fg_norm)
            for tau in self.temperatures:
                # 计算当前温度的漂移场
                V_tau = compute_V(
                    x=fg_norm,
                    y_pos=all_pos_norm,
                    y_neg=fn_norm,
                    temperature=tau,
                    mask_self=(x_neg is x_gen),  # 如果负样本来自生成样本，则屏蔽自相似
                    kernel_type=self.kernel_type
                )

                # 漂移归一化 (公式25)
                if self.apply_drift_norm:
                    with torch.no_grad():
                        # lambda = sqrt( mean( (V_tau^2)/C ) )
                        rms = (V_tau.pow(2).sum(dim=1) / C).mean().sqrt()
                        rms = rms.clamp_min(1e-6)
                    V_tau = V_tau / rms

                V_total = V_total + V_tau
            if self.apply_post_norm:
                with torch.no_grad():
                    # 计算累加后漂移场的 RMS（按 batch 平均）
                    post_rms = (V_total.pow(2).sum(dim=1) / C).mean().sqrt().clamp_min(1e-6)
                V_total = V_total / post_rms
            # 可选的全局缩放因子
            V_total = V_total * self.v_scale

            # 存储当前特征组的漂移场（展平后的 [N_gen, C]）
            drift_fields.append(V_total)

            # ----- 目标与损失 -----
            target = (fg_norm + V_total).detach()
            loss_i = torch.mean((fg_norm - target) ** 2)
            total_loss = total_loss + loss_i

            # 记录调试信息
            with torch.no_grad():
                norm_val = torch.sqrt(torch.mean(V_total ** 2)).item()
                drift_norms.append(norm_val)
                if self.use_queue and self.queues is not None:
                    stats = self.queues[i].get_stats()
                    queue_stats.append(stats['total_samples'])

        info = {
            "loss": total_loss.item(),
            "drift_norms": drift_norms,
            "queue_samples": queue_stats[0] if queue_stats else 0,
        }
        # 修改返回值：增加 drift_fields
        return total_loss, info, drift_fields

# ==================== 辅助损失函数 ====================

def fft_loss(pred, target):
    pred_fft = torch.fft.fft2(pred)
    target_fft = torch.fft.fft2(target)
    return F.mse_loss(torch.abs(pred_fft), torch.abs(target_fft))


# ==================== 训练函数 =====================

def train_recon_fastmri(generator, data_loader, optimizer_G, epoch, args, writer, drifting_loss_fn):
    generator.train()

    num_feature_groups = len(drifting_loss_fn.feature_encoder.feature_dims)
    epoch_loss_G = []
    epoch_loss_mse = []
    epoch_loss_l1 = []
    epoch_loss_fft = []
    epoch_loss_drift = []
    epoch_drift_norms = [[] for _ in range(num_feature_groups)]
    epoch_queue_sizes = []

    for batch_idx, batch in enumerate(data_loader):
        input, target, mean, std, norm, fname, slice_idx, max_val, mask, masked_kspace = batch

        input = input.to(args.device)
        target = target.to(args.device)
        mask = mask.to(args.device)
        masked_kspace = masked_kspace.to(args.device)

        target_abs = torch.sqrt(target[:, 0:1] ** 2 + target[:, 1:2] ** 2 + 1e-8)

        optimizer_G.zero_grad()

        fake = generator(input, masked_kspace, mask)
        fake_abs = torch.sqrt(fake[:, 0:1] ** 2 + fake[:, 1:2] ** 2 + 1e-8)

        loss_mse = F.mse_loss(fake_abs, target_abs) * args.lambda_mse
        loss_l1 = 0
        if args.lambda_l1 > 0:
            loss_l1 = F.l1_loss(fake_abs, target_abs) * args.lambda_l1

        loss_fft = 0
        if args.use_fft:
            loss_fft = fft_loss(fake_abs, target_abs) * args.lambda_fft

        if args.use_queue and drifting_loss_fn.use_queue:
            drifting_loss_fn.update_queues(target, labels=None)

        loss_drift_raw, drift_info, drift_fields = drifting_loss_fn(
            x_gen=fake,
            x_pos=target,
            x_neg=None,
            labels=None,
            use_queue_samples=args.use_queue,
            num_queue_samples=args.num_queue_samples,
            include_unconditional=args.use_unconditional_negatives,
            num_unconditional=args.num_unconditional
        )
        loss_drift = loss_drift_raw * args.lambda_drift

        loss_G = loss_mse + loss_l1 + loss_fft + loss_drift

        loss_G.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=2.0)
        optimizer_G.step()
        # ========== 漂移自适应样条网格：节点更新 ==========
        if args.use_drift_adaptive_knots and drift_fields is not None:
            generator_model = generator.module if hasattr(generator, 'module') else generator
            if hasattr(generator_model, 'update_knots_from_drift'):
                generator_model.update_knots_from_drift(drift_fields)
            else:
                if args.verbose and batch_idx == 0:
                    print("[Warning] Generator does not have update_knots_from_drift method. "
                          "Drift-adaptive spline grids disabled.")

        epoch_loss_G.append(loss_G.item())
        epoch_loss_mse.append(loss_mse.item())
        if args.lambda_l1 > 0:
            epoch_loss_l1.append(loss_l1.item())
        if args.use_fft:
            epoch_loss_fft.append(loss_fft.item())
        epoch_loss_drift.append(loss_drift.item())

        norms = drift_info['drift_norms']
        for i, n in enumerate(norms):
            if i < len(epoch_drift_norms):
                epoch_drift_norms[i].append(n)

        if args.use_queue:
            epoch_queue_sizes.append(drift_info.get('queue_samples', 0))

        if args.verbose and batch_idx % 10 == 0:
            with torch.no_grad():
                # 计算第一个特征组（输入层）的平均特征距离
                feat_real = drifting_loss_fn.feature_encoder(target)[0]  # [B, L, C]
                feat_fake = drifting_loss_fn.feature_encoder(fake)[0]
                B, L, C = feat_fake.shape
                dist_matrix = torch.cdist(feat_fake.view(B*L, C), feat_real.view(B*L, C), p=2)
                avg_dist = dist_matrix.mean().item()

            log_str = (f'Epoch:{epoch} [{batch_idx}/{len(data_loader)}] '
                       f'Loss_G:{loss_G.item():.4f} '
                       f'MSE(w):{loss_mse.item():.4f} ')
            if args.lambda_l1 > 0:
                log_str += f'L1(w):{loss_l1.item():.4f} '
            if args.use_fft:
                log_str += f'FFT(w):{loss_fft.item():.4f} '
            log_str += f'Drift(w):{loss_drift.item():.4f} '
            log_str += f'|V|_list: {[f"{n:.3f}" for n in norms]} '
            log_str += f'Feat_dist: {avg_dist:.4f} '
            log_str += f'Drift_raw:{loss_drift_raw:.4f} '
            if args.use_queue:
                log_str += f'Q_Size:{drift_info.get("queue_samples", 0)}'
            print(log_str)

    avg_G = sum(epoch_loss_G) / len(epoch_loss_G)
    writer.add_scalar('Loss/Generator_Total', avg_G, epoch)
    writer.add_scalar('Loss/MSE_Weighted', sum(epoch_loss_mse) / len(epoch_loss_mse), epoch)
    if epoch_loss_l1:
        writer.add_scalar('Loss/L1_Weighted', sum(epoch_loss_l1) / len(epoch_loss_l1), epoch)
    if epoch_loss_fft:
        writer.add_scalar('Loss/FFT_Weighted', sum(epoch_loss_fft) / len(epoch_loss_fft), epoch)
    writer.add_scalar('Loss/Drift_Weighted', sum(epoch_loss_drift) / len(epoch_loss_drift), epoch)

    for i, norms in enumerate(epoch_drift_norms):
        if norms:
            writer.add_scalar(f'Metrics/Drift_Norm_feat{i}', sum(norms) / len(norms), epoch)

    if args.use_queue and epoch_queue_sizes:
        writer.add_scalar('Queue/Total_Samples', sum(epoch_queue_sizes) / len(epoch_queue_sizes), epoch)

    return avg_G


# ==================== 参数解析 ====================

def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--bs', type=int, default=8, help="batch size")
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--lr-step-size', type=int, default=10)
    parser.add_argument('--lr-gamma', type=float, default=0.7)

    parser.add_argument('--F_path', type=str, default='./data')
    parser.add_argument('--val_sample_rate', type=float, default=1.0)
    parser.add_argument('--train_dataset', type=str, default='F')
    parser.add_argument('--test_dataset', type=str, default='F')
    parser.add_argument('--sequence', type=str, default='PD')
    parser.add_argument('--save_dir', type=pathlib.Path, default='./checkpoints_K2NET_drifting10_full')
    parser.add_argument('--challenge', choices=['singlecoil', 'multicoil'], default='singlecoil')
    parser.add_argument('--sample-rate', type=float, default=1.)
    parser.add_argument('--mask-type', choices=['random', 'equispaced', 'radial'], default='radial')
    parser.add_argument('--accelerations', nargs='+', default=[10], type=int)
    parser.add_argument('--center-fractions', nargs='+', default=[0.08], type=float)

    parser.add_argument('--phase', type=str, default='train')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--gpu', nargs='+', default=[0], type=int)
    parser.add_argument('--continues', action='store_true')
    parser.add_argument('--verbose', action='store_true', default=True)

    parser.add_argument('--pretrained_mae_path', type=str,
                        default='/home/syh/桌面/ReconFormer-main./ReconFormer-main/pretrain_maeencoder/best_encoder.pth',
                        help='用作特征提取器的预训练 MAE 权重路径')

    parser.add_argument('--lambda_mse', type=float, default=1000)
    parser.add_argument('--lambda_l1', type=float, default=0, help='L1权重')
    parser.add_argument('--use_fft', action='store_true', default=True)
    parser.add_argument('--lambda_fft', type=float, default=0.005)

    parser.add_argument('--lambda_drift', type=float, default=0.1, help='漂移损失权重')
    parser.add_argument('--temperatures', nargs='+', type=float, default=[0.02, 0.05, 0.1], help='多温度')
    parser.add_argument('--v_scale', type=float, default=1.0, help='漂移场固定缩放系数')
    parser.add_argument('--lr_kan_mult', type=float, default=0.03)

    parser.add_argument('--use_queue', action='store_true', default=True, help='是否使用样本队列')
    parser.add_argument('--queue_size_per_class', type=int, default=128, help='每个类别的队列大小')
    parser.add_argument('--queue_size_unconditional', type=int, default=1000, help='无条件样本队列大小')
    parser.add_argument('--num_queue_samples', type=int, default=64, help='每次从队列采样的正样本数量')
    parser.add_argument('--use_unconditional_negatives', action='store_true', default=False,
                        help='是否使用无条件样本作为额外负样本')
    parser.add_argument('--num_unconditional', type=int, default=16, help='无条件负样本数量')

    parser.add_argument('--kernel_type', type=str, default='gaussian', choices=['laplacian', 'gaussian'],
                        help='核函数类型，对应初始噪声分布（拉普拉斯或高斯）')
    parser.add_argument('--mae_base_width', type=int, default=640,
                        help='预训练MAE编码器的base_width（与预训练配置一致）')
    parser.add_argument('--apply_post_norm', action='store_true', default=True,
                        help='对累加后的总漂移场进行二次归一化')
    parser.add_argument('--use_drift_adaptive_knots', action='store_true', default=True,
                        help='是否启用漂移自适应样条网格（节点随漂移场动态更新）')
    args = parser.parse_args()
    return args, parser


# ==================== 保存/加载 ====================

def save_networks(generator, epoch, args, is_best=False):
    save_path_G = os.path.join(str(args.save_dir), f'{epoch}_G.pth')
    if len(args.gpu) > 1 and torch.cuda.is_available():
        torch.save(generator.module.cpu().state_dict(), save_path_G)
    else:
        torch.save(generator.cpu().state_dict(), save_path_G)
    generator.to(args.device)
    print(f'Checkpoint saved: {save_path_G}')
    if is_best:
        shutil.copy(save_path_G, os.path.join(str(args.save_dir), 'best_G.pth'))


def load_networks(generator, checkpoint_path, args):
    checkpoint_G = checkpoint_path.replace('.pth', '_G.pth') if '_G' not in checkpoint_path else checkpoint_path
    if not os.path.exists(checkpoint_G):
        checkpoint_G = checkpoint_path
    print(f'Loading G: {checkpoint_G}')
    state_dict_G = torch.load(checkpoint_G, map_location=args.device)
    if len(args.gpu) > 1 and torch.cuda.is_available():
        generator.module.load_state_dict(state_dict_G)
    else:
        generator.load_state_dict(state_dict_G)
    generator.to(args.device)


# ==================== 主函数 ====================

def main():
    os.environ["HDF5_USE_FILE_LOCKING"] = 'FALSE'
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    args, parser = args_parser()
    args.device = torch.device(f'cuda:{args.gpu[0]}' if torch.cuda.is_available() and args.gpu[0] != -1 else 'cpu')

    args.save_dir = str(args.save_dir) if args.save_dir else './checkpoints_drifting'
    os.makedirs(args.save_dir, exist_ok=True)
    args.F_path = args.F_path if args.F_path else './data'

    path_dict = {'F': pathlib.Path(args.F_path)}
    rate_dict = {'F': 1.0}
    args.resolution = 256

    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'summary'))

    def _create_dataset(data_path, data_transform, data_partition, sequence, bs, shuffle, sample_rate=None):
        sample_rate = sample_rate or args.sample_rate
        full_path = data_path / sequence / data_partition
        dataset = SliceData(root=full_path, transform=data_transform, sample_rate=sample_rate,
                            challenge=args.challenge, sequence=sequence)
        return DataLoader(dataset, batch_size=bs, shuffle=shuffle, pin_memory=True, num_workers=4)

    if args.challenge == 'singlecoil':
        mask = create_mask_for_mask_type(args.mask_type, args.center_fractions, args.accelerations)
        train_data_transform = DataTransform(args.resolution, args.challenge, mask, use_seed=False)
        val_data_transform = DataTransform(args.resolution, args.challenge, mask, use_seed=True)

        dataset_train = _create_dataset(path_dict[args.train_dataset], train_data_transform, 'train', args.sequence,
                                        args.bs, True, rate_dict[args.train_dataset])
        dataset_val = _create_dataset(path_dict[args.test_dataset], val_data_transform, 'val', args.sequence, 8, False, 1.0)
    else:
        exit('Error: unrecognized challenge')

    print("\n[Model] Initializing Drifting Generator ...")
    generator = Generator().to(args.device)

    print("\n[Feature Encoder] Initializing MRI Domain Feature Encoder ...")
    feature_encoder = MAEFeatureEncoder(
        mae_checkpoint_path=args.pretrained_mae_path,
        args=args,
        base_width=args.mae_base_width,  # 从命令行参数传入
        max_spatial=64  # 可根据显存调整
    ).to(args.device)

    drifting_loss_fn = DriftingLoss(
        feature_encoder=feature_encoder,
        temperatures=args.temperatures,
        v_scale=args.v_scale,
        apply_feature_norm=True,
        apply_drift_norm=True,
        kernel_type=args.kernel_type,
        use_queue=args.use_queue,
        queue_size_per_class=args.queue_size_per_class,
        queue_size_unconditional=args.queue_size_unconditional,
        num_classes=None,
        device=str(args.device),
        apply_post_norm=args.apply_post_norm,
    ).to(args.device)
    drifting_loss_fn.eval()

    if len(args.gpu) > 1:
        generator = torch.nn.DataParallel(generator, args.gpu)

    g_params_group = []
    for name, param in generator.named_parameters():
        if not param.requires_grad:
            continue
        if 'kan' in name.lower():
            g_params_group.append({'params': param, 'lr': args.lr * args.lr_kan_mult})
        else:
            g_params_group.append({'params': param, 'lr': args.lr})

    optimizer_G = torch.optim.AdamW(g_params_group, weight_decay=1e-4)
    scheduler_G = torch.optim.lr_scheduler.StepLR(optimizer_G, step_size=args.lr_step_size, gamma=args.lr_gamma)

    if args.phase == 'train':
        start_epoch = -1
        best_loss = float('inf')
        patience = 10
        counter = 0

        if args.continues and args.checkpoint:
            load_networks(generator, args.checkpoint, args)
            start_epoch = int(os.path.basename(args.checkpoint).split('_')[0])
            print(f'Continue training from epoch {start_epoch}')

        print("\n========== 开始多特征 Drifting Model 训练（带样本队列）==========")
        print(f"配置: use_queue={args.use_queue}, queue_size={args.queue_size_unconditional}, "
              f"num_queue_samples={args.num_queue_samples}, kernel={args.kernel_type}")

        for epoch in range(start_epoch + 1, args.epochs):
            loss_avg = train_recon_fastmri(
                generator, dataset_train, optimizer_G, epoch, args, writer, drifting_loss_fn
            )

            if loss_avg < best_loss:
                best_loss = loss_avg
                counter = 0
                if epoch > 0:
                    save_networks(generator, epoch, args, is_best=True)
                    print(f'>>> [Best] Epoch {epoch}, Loss: {loss_avg:.4f} 保存最佳模型')
            else:
                counter += 1
                if counter >= patience:
                    print(f'\n[Early Stopping] 连续 {patience} 轮无改善，在 Epoch {epoch} 提前停止')
                    break

            scheduler_G.step()
            torch.cuda.empty_cache()
            save_networks(generator, epoch, args)

            print('Evaluation ...')
            evaluate_recon(generator, dataset_val, args, writer, epoch)
            torch.cuda.empty_cache()

        writer.close()
        print("\n训练完成！")


if __name__ == '__main__':
    main()