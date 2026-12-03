"""实验脚本4：cell 截取数据，多模型对比（MLP/TempCNN/TCN/BiLSTM/BiGRU/Transformer + SVM）。

数据来源：直接读取 ./04_model_ready/{group}_merged.mat（步骤4跨数据集合并+padding产出）。
组名由 --group 指定，或由用户从可用文件中交互选择。

结果保存：./experiment_results/{EXP_NAME}/{group}/seed_{N}/
    EXP_NAME 自动由脚本名推导（去掉数字编号前缀和 _experiment 后缀）
    例：4_frame_alignment_cut_model_experiment.py → frame_alignment_cut_model

用法：
    python 4_frame_alignment_cut_model_experiment.py --group t_200
    python 4_frame_alignment_cut_model_experiment.py   # 交互式选择
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset
from tqdm import tqdm

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# ==================== 实验名（用于结果目录） ====================
def derive_exp_name() -> str:
    """从脚本文件名推导实验名：
    4_frame_alignment_cut_model_experiment.py → frame_alignment_cut_model
    """
    stem = Path(sys.argv[0]).stem          # 4_frame_alignment_cut_model_experiment
    return stem


EXP_NAME = derive_exp_name()

assert torch.cuda.is_available(), "CUDA不可用！请检查驱动"
device = torch.device("cuda:0")

CONFIG = {
    'model_types': ['MLP', 'TempCNN', 'TCN', 'BiLSTM', 'BiGRU', 'Transformer'],
    'hidden_sizes': [1024, 512, 256],
    'temporal_hidden_sizes': [256, 256, 128, 64],
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'dropout': 0.3,
    'batch_size': 256,
    'num_epochs': 100,
    'n_folds': 10,
    'test_ratio': 0.2,
    'seed': [42, 123, 7, 2024, 999, 2025, 314, 2718, 1618, 8888],
    'save_dir': f'./experiment_results/{EXP_NAME}',
    'svm': {
        'C': 1.0,
        'kernel': 'rbf',
        'gamma': 'scale',
        'pca_components': 300,
    },
}


# ==================== 工具 ====================
def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== 数据加载 ====================
def load_merged_mat(file_path: str, groups):
    """读取步骤4合并好的 .mat 文件（扁平结构：Neuron_data + Labels）。"""
    m = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
    neuron = m['Neuron_data']
    labels = m['Labels']
    if labels.ndim > 1:
        labels = labels[:, 0]
    group_name = groups[0]
    print(f"  {group_name}: trials={neuron.shape[0]}, neurons={neuron.shape[1]}, frames={neuron.shape[2]}")
    return {
        group_name: {
            'Neuron_data': neuron.astype(np.float32),
            'Labels': labels.astype(np.int64),
        }
    }


# ==================== AttentionPooling ====================
class AttentionPooling(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        x_norm = self.norm(x)
        weights = torch.softmax(self.attn(x_norm), dim=1)
        return (x * weights).sum(dim=1)


# ==================== MLP ====================
class MultiTaskMLP(nn.Module):
    def __init__(self, input_sizes, hidden_sizes, task_sizes,
                 dropout_rate=0.3, use_batch_norm=True, activation='leaky_relu'):
        super().__init__()
        act_fn = nn.LeakyReLU if activation == 'leaky_relu' else nn.ReLU
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_s, hidden_sizes[0]),
                nn.BatchNorm1d(hidden_sizes[0]) if use_batch_norm else nn.Identity(),
                act_fn(), nn.Dropout(dropout_rate)
            ) for in_s in input_sizes
        ])
        dims = hidden_sizes
        shared = []
        for i in range(len(dims) - 1):
            shared.append(nn.Linear(dims[i], dims[i+1]))
            if use_batch_norm:
                shared.append(nn.BatchNorm1d(dims[i+1]))
            shared.append(act_fn())
            shared.append(nn.Dropout(dropout_rate))
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_sizes[-1], n_cls) for n_cls in task_sizes
        ])

    def forward(self, x, task_idx):
        b = x.shape[0]
        x = x.reshape(b, -1)
        x = self.input_projs[task_idx](x)
        x = self.shared(x)
        return self.heads[task_idx](x)


# ==================== TempCNN ====================
class MultiTaskTempCNN(nn.Module):
    def __init__(self, input_sizes, hidden_sizes, task_sizes,
                 dropout_rate=0.3, use_batch_norm=True, activation='leaky_relu'):
        super().__init__()
        act_fn = nn.LeakyReLU if activation == 'leaky_relu' else nn.ReLU
        h0 = hidden_sizes[0]
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_s, h0, kernel_size=1),
                nn.BatchNorm1d(h0) if use_batch_norm else nn.Identity(),
                act_fn(), nn.Dropout(dropout_rate)
            ) for in_s in input_sizes
        ])
        dilations = [1, 2, 4, 8, 16, 32]
        conv_layers = []
        for d in dilations:
            k = 3
            padding = d * (k - 1) // 2
            conv_layers.extend([
                nn.Conv1d(h0, h0, kernel_size=k, dilation=d, padding=padding),
                nn.BatchNorm1d(h0) if use_batch_norm else nn.Identity(),
                act_fn(), nn.Dropout(dropout_rate)
            ])
        self.features = nn.Sequential(*conv_layers)
        self.attn_pool = AttentionPooling(h0)
        dims = hidden_sizes
        shared = []
        for i in range(len(dims) - 1):
            shared.append(nn.Linear(dims[i], dims[i+1]))
            if use_batch_norm:
                shared.append(nn.BatchNorm1d(dims[i+1]))
            shared.append(act_fn())
            shared.append(nn.Dropout(dropout_rate))
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_sizes[-1], n_cls) for n_cls in task_sizes
        ])

    def forward(self, x, task_idx):
        x = self.input_projs[task_idx](x)
        x = self.features(x)
        x = x.transpose(1, 2)
        x = self.attn_pool(x)
        x = self.shared(x)
        return self.heads[task_idx](x)


# ==================== TCN ====================
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, dilation, dropout):
        super().__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               padding=0, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.LeakyReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               padding=0, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.LeakyReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None

    def forward(self, x):
        pad_len = (self.kernel_size - 1) * self.dilation
        x_padded = F.pad(x, (pad_len, 0))
        out = self.conv1(x_padded)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = F.pad(out, (pad_len, 0))
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        res = x if self.downsample is None else self.downsample(x)
        if out.shape[2] != res.shape[2]:
            res = res[:, :, -out.shape[2]:]
        return out + res


class MultiTaskTCN(nn.Module):
    def __init__(self, input_sizes, hidden_sizes, task_sizes,
                 dropout_rate=0.3, use_batch_norm=True, activation='leaky_relu',
                 kernel_size=3, num_levels=6):
        super().__init__()
        h0 = hidden_sizes[0]
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_s, h0, 1),
                nn.BatchNorm1d(h0) if use_batch_norm else nn.Identity(),
                nn.LeakyReLU(), nn.Dropout(dropout_rate)
            ) for in_s in input_sizes
        ])
        levels = []
        for i in range(num_levels):
            dilation = 2 ** i
            levels.append(TemporalBlock(h0, h0, kernel_size, dilation, dropout_rate))
        self.tcn = nn.Sequential(*levels)
        self.attn_pool = AttentionPooling(h0)
        dims = hidden_sizes
        shared = []
        for i in range(len(dims) - 1):
            shared.append(nn.Linear(dims[i], dims[i+1]))
            if use_batch_norm:
                shared.append(nn.BatchNorm1d(dims[i+1]))
            shared.append(nn.LeakyReLU())
            shared.append(nn.Dropout(dropout_rate))
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_sizes[-1], n_cls) for n_cls in task_sizes
        ])

    def forward(self, x, task_idx):
        x = self.input_projs[task_idx](x)
        x = self.tcn(x)
        x = x.transpose(1, 2)
        x = self.attn_pool(x)
        x = self.shared(x)
        return self.heads[task_idx](x)


# ==================== BiLSTM / BiGRU ====================
class MultiTaskRNN(nn.Module):
    def __init__(self, rnn_type, input_sizes, hidden_sizes, task_sizes,
                 dropout_rate=0.3, use_batch_norm=True, activation='leaky_relu'):
        super().__init__()
        act_fn = nn.LeakyReLU if activation == 'leaky_relu' else nn.ReLU
        h0 = hidden_sizes[0]
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_s, h0, 1),
                nn.BatchNorm1d(h0) if use_batch_norm else nn.Identity(),
                act_fn(), nn.Dropout(dropout_rate)
            ) for in_s in input_sizes
        ])
        rnn_cls = nn.LSTM if rnn_type == 'BiLSTM' else nn.GRU
        self.rnn = rnn_cls(
            input_size=h0, hidden_size=h0, num_layers=2,
            bidirectional=True, batch_first=True, dropout=dropout_rate if 2 > 1 else 0
        )
        self.rnn_proj = nn.Linear(h0 * 2, h0)
        self.attn_pool = AttentionPooling(h0)
        dims = hidden_sizes
        shared = []
        for i in range(len(dims) - 1):
            shared.append(nn.Linear(dims[i], dims[i+1]))
            if use_batch_norm:
                shared.append(nn.BatchNorm1d(dims[i+1]))
            shared.append(act_fn())
            shared.append(nn.Dropout(dropout_rate))
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_sizes[-1], n_cls) for n_cls in task_sizes
        ])
        self.rnn_type = rnn_type

    def forward(self, x, task_idx):
        x = self.input_projs[task_idx](x)
        x = x.transpose(1, 2)
        x, _ = self.rnn(x)
        x = self.rnn_proj(x)
        x = self.attn_pool(x)
        x = self.shared(x)
        return self.heads[task_idx](x)


# ==================== Transformer ====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class MultiTaskTransformer(nn.Module):
    def __init__(self, input_sizes, hidden_sizes, task_sizes, frames=None,
                 dropout_rate=0.3, use_batch_norm=True, activation='leaky_relu',
                 nhead=8, num_layers=4):
        super().__init__()
        act_fn = nn.LeakyReLU if activation == 'leaky_relu' else nn.ReLU
        h0 = hidden_sizes[0]
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_s, h0, kernel_size=1),
                nn.BatchNorm1d(h0) if use_batch_norm else nn.Identity(),
                act_fn(), nn.Dropout(dropout_rate)
            ) for in_s in input_sizes
        ])
        self.pos_enc = PositionalEncoding(h0, max_len=frames or 200)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=h0, nhead=nhead, dim_feedforward=h0 * 2,
            dropout=dropout_rate, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_pool = AttentionPooling(h0)
        dims = hidden_sizes
        shared = []
        for i in range(len(dims) - 1):
            shared.append(nn.Linear(dims[i], dims[i+1]))
            if use_batch_norm:
                shared.append(nn.BatchNorm1d(dims[i+1]))
            shared.append(act_fn())
            shared.append(nn.Dropout(dropout_rate))
        self.shared = nn.Sequential(*shared)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_sizes[-1], n_cls) for n_cls in task_sizes
        ])

    def forward(self, x, task_idx):
        x = self.input_projs[task_idx](x)
        x = x.transpose(1, 2)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.attn_pool(x)
        x = self.shared(x)
        return self.heads[task_idx](x)


# ==================== SVM ====================
class SVMTrainer:
    def __init__(self, C=1.0, kernel='rbf', gamma='scale', random_state=42, pca_components=300):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.random_state = random_state
        self.pca_components = pca_components
        self.scaler = StandardScaler()
        self.pca = None
        self.model = None

    @staticmethod
    def flatten(X):
        return X.reshape(X.shape[0], -1)

    def fit(self, X, y):
        Xf = self.flatten(X)
        Xs = self.scaler.fit_transform(Xf)
        if self.pca_components is not None and Xf.shape[1] > self.pca_components:
            self.pca = PCA(n_components=self.pca_components, random_state=self.random_state)
            Xs = self.pca.fit_transform(Xs)
        self.model = SVC(C=self.C, kernel=self.kernel, gamma=self.gamma,
                         random_state=self.random_state)
        self.model.fit(Xs, y)

    def predict(self, X):
        Xf = self.flatten(X)
        Xs = self.scaler.transform(Xf)
        if self.pca is not None:
            Xs = self.pca.transform(Xs)
        return self.model.predict(Xs)


# ==================== 模型工厂 ====================
def create_model(name, input_sizes, hidden_sizes, task_sizes, frames=None, **common):
    if name == 'MLP':
        return MultiTaskMLP(input_sizes=input_sizes, hidden_sizes=hidden_sizes,
                            task_sizes=task_sizes, **common)
    elif name in ('BiLSTM', 'BiGRU'):
        return MultiTaskRNN(rnn_type=name, input_sizes=input_sizes,
                            hidden_sizes=hidden_sizes, task_sizes=task_sizes, **common)
    elif name == 'TempCNN':
        return MultiTaskTempCNN(input_sizes=input_sizes, hidden_sizes=hidden_sizes,
                                task_sizes=task_sizes, **common)
    elif name == 'TCN':
        return MultiTaskTCN(input_sizes=input_sizes, hidden_sizes=hidden_sizes,
                            task_sizes=task_sizes, **common)
    elif name == 'Transformer':
        return MultiTaskTransformer(input_sizes=input_sizes, hidden_sizes=hidden_sizes,
                                    task_sizes=task_sizes, frames=frames, **common)
    else:
        raise ValueError(f"Unknown model type: {name}")


# ==================== 数据划分 ====================
def make_splits(n_samples, n_folds=10, test_ratio=0.2, seed=42):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n_samples, generator=g).tolist()
    n_test = int(n_samples * test_ratio)
    n_tv = n_samples - n_test
    tv_idx = idx[:n_tv]
    test_idx = idx[n_tv:]
    fold_size = n_tv // n_folds
    folds = []
    for k in range(n_folds):
        s = k * fold_size
        e = (k+1)*fold_size if k < n_folds-1 else n_tv
        fv = tv_idx[s:e]
        ft = tv_idx[:s] + tv_idx[e:]
        folds.append((ft, fv))
    return tv_idx, test_idx, folds


# ==================== 画图 ====================
def plot_model_comparison(group_summaries, group_dir, model_types, group_name):
    means = [group_summaries[m]['test_acc_mean'] for m in model_types]
    stds = [group_summaries[m]['test_acc_std'] for m in model_types]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(model_types, means, yerr=stds, capsize=10,
                  color=['#4C72B0','#55A868','#C44E52','#8172B2','#937860','#DA8BC3','#8C8C8C'],
                  edgecolor='black')
    ax.set_ylabel('Test Accuracy', fontsize=13)
    ax.set_title(f'{group_name} — Model Comparison', fontsize=14)
    ax.set_ylim(0, max(means) * 1.1 + 0.05)
    ax.grid(axis='y', alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f'{m:.4f}', ha='center', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(Path(group_dir) / f'{group_name}_model_comparison.png', dpi=150)
    plt.close()


# ==================== 训练 ====================
def train_one_group(X, Y, group_name, frames, neurons, n_class, cfg):
    if isinstance(cfg.get('seed'), list):
        raise ValueError("cfg['seed'] must be a single int, not a list.")
    set_seed(cfg['seed'])

    n = len(X)
    if n < cfg['n_folds'] * 2:
        print(f"  ⚠ [{group_name}] 数据量太少 (n={n})，跳过训练")
        return {}

    tv_idx, test_idx, folds = make_splits(n, cfg['n_folds'], cfg['test_ratio'], cfg['seed'])
    print(f"  [{group_name}] total={n}, tv={len(tv_idx)}, test={len(test_idx)}")

    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    Yt = torch.tensor(Y, dtype=torch.long).to(device)

    group_summaries = {}
    group_dir = Path(cfg['save_dir']) / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    for model_name in cfg['model_types']:
        print(f"\n  {'─'*50}")
        print(f"  [{group_name}] MODEL: {model_name}")
        print(f"  {'─'*50}")

        model_dir = group_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        all_fold_test_accs = []
        all_fold_test_preds = []
        all_fold_test_true = []

        hs = cfg['hidden_sizes'] if model_name == 'MLP' else cfg.get('temporal_hidden_sizes', cfg['hidden_sizes'])
        batch_size = 128 if model_name in ('TCN') else cfg['batch_size']

        for k, (tr_idx, va_idx) in enumerate(folds):
            print(f"\n  [{group_name}][{model_name}] Fold {k+1}/{cfg['n_folds']}  "
                  f"train={len(tr_idx)} val={len(va_idx)}")

            fold_dir = model_dir / f'fold_{k+1}'
            fold_dir.mkdir(exist_ok=True)

            model = create_model(
                name=model_name,
                input_sizes=[neurons * frames] if model_name == 'MLP' else [neurons],
                hidden_sizes=hs,
                task_sizes=[n_class],
                frames=frames if model_name == 'Transformer' else None,
                dropout_rate=cfg['dropout'],
                use_batch_norm=True,
                activation='leaky_relu'
            ).to(device)

            opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            crit = nn.CrossEntropyLoss()
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)

            tr_idx_tensor = torch.tensor(tr_idx, dtype=torch.long, device=device)
            va_idx_tensor = torch.tensor(va_idx, dtype=torch.long, device=device)

            best_val_loss = float('inf')
            best_state = None

            for epoch in range(cfg['num_epochs']):
                model.train()
                epoch_loss = torch.zeros(1, device=device)
                tn = 0
                perm = torch.randperm(len(tr_idx), device=device)
                for start in range(0, len(tr_idx), batch_size):
                    idx = perm[start:start+batch_size]
                    xb = Xt[tr_idx_tensor[idx]]
                    yb = Yt[tr_idx_tensor[idx]]
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(xb, task_idx=0), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    epoch_loss += loss.detach() * len(yb)
                    tn += len(yb)

                avg_tr_loss = (epoch_loss / tn).item()

                model.eval()
                vloss_gpu = torch.zeros(1, device=device)
                correct_gpu = torch.zeros(1, device=device)
                vn = 0
                with torch.no_grad():
                    for start in range(0, len(va_idx), batch_size):
                        idx = va_idx_tensor[start:start+batch_size]
                        xb = Xt[idx]
                        yb = Yt[idx]
                        logits = model(xb, task_idx=0)
                        l = crit(logits, yb)
                        vloss_gpu += l.detach() * len(yb)
                        correct_gpu += (logits.argmax(1) == yb).sum()
                        vn += len(yb)

                avg_val_loss = (vloss_gpu / max(vn, 1)).item()
                avg_val_acc = (correct_gpu / max(vn, 1)).item()
                sched.step(avg_val_loss)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                if (epoch + 1) % 5 == 0 or epoch == 0:
                    print(f"    Ep{epoch+1}: tr={avg_tr_loss:.4f}  val={avg_val_loss:.4f}  acc={avg_val_acc:.4f}")

            if best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best_state)
            model.eval()

            test_idx_tensor = torch.tensor(test_idx, dtype=torch.long, device=device)
            correct, total = 0, 0
            fold_preds, fold_true = [], []
            with torch.no_grad():
                for start in range(0, len(test_idx), batch_size):
                    idx = test_idx_tensor[start:start+batch_size]
                    xb = Xt[idx]
                    yb = Yt[idx]
                    logits = model(xb, task_idx=0)
                    preds = logits.argmax(1)
                    correct += (preds == yb).sum().item()
                    total += len(yb)
                    fold_preds.extend(preds.cpu().numpy().tolist())
                    fold_true.extend(yb.cpu().numpy().tolist())

            fold_test_acc = correct / total
            all_fold_test_accs.append(fold_test_acc)
            all_fold_test_preds.append(fold_preds)
            all_fold_test_true.append(fold_true)

            cm = confusion_matrix(fold_true, fold_preds, labels=list(range(n_class)))
            np.save(fold_dir / 'confusion_matrix.npy', cm)
            print(f"  Fold {k+1} best_val={best_val_loss:.4f}  test_acc={fold_test_acc:.4f}")

        mean_test = np.mean(all_fold_test_accs)
        std_test = np.std(all_fold_test_accs, ddof=1)

        all_preds_flat = [p for fold_p in all_fold_test_preds for p in fold_p]
        all_true_flat = [t for fold_t in all_fold_test_true for t in fold_t]
        overall_cm = confusion_matrix(all_true_flat, all_preds_flat, labels=list(range(n_class)))
        np.save(model_dir / 'overall_confusion_matrix.npy', overall_cm)

        summary = {
            'group': group_name, 'model': model_name,
            'frames': frames, 'neurons': neurons, 'n_class': n_class,
            'test_size': len(test_idx), 'n_folds': cfg['n_folds'],
            'fold_test_accs': all_fold_test_accs,
            'test_acc_mean': mean_test, 'test_acc_std': std_test,
        }
        with open(model_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        group_summaries[model_name] = summary
        print(f"\n  [{group_name}][{model_name}] TEST={mean_test:.4f}±{std_test:.4f}")

    # ==================== SVM ====================
    print(f"\n  {'─'*50}")
    print(f"  [{group_name}] MODEL: SVM")
    print(f"  {'─'*50}")

    svm_dir = group_dir / 'SVM'
    svm_dir.mkdir(exist_ok=True)

    svm_cfg = cfg.get('svm', {})
    svm_C = svm_cfg.get('C', 1.0)
    svm_kernel = svm_cfg.get('kernel', 'rbf')
    svm_gamma = svm_cfg.get('gamma', 'scale')
    svm_pca = svm_cfg.get('pca_components', 300)

    svm_fold_test_accs = []
    svm_fold_test_preds = []
    svm_fold_test_true = []

    for k, (tr_idx, va_idx) in enumerate(folds):
        Xtr = SVMTrainer.flatten(X[tr_idx])
        ytr = Y[tr_idx].ravel()
        Xte = SVMTrainer.flatten(X[test_idx])
        yte = Y[test_idx].ravel()

        scaler = StandardScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xte_s = scaler.transform(Xte)

        if svm_pca is not None and Xtr_s.shape[1] > svm_pca:
            pca = PCA(n_components=svm_pca, random_state=cfg['seed'])
            Xtr_s = pca.fit_transform(Xtr_s)
            Xte_s = pca.transform(Xte_s)

        clf = SVC(C=svm_C, kernel=svm_kernel, gamma=svm_gamma, random_state=cfg['seed'])
        clf.fit(Xtr_s, ytr)

        test_pred = clf.predict(Xte_s)
        test_acc = np.mean(test_pred == yte)
        svm_fold_test_accs.append(test_acc)
        svm_fold_test_preds.append(test_pred.tolist())
        svm_fold_test_true.append(yte.tolist())

        fold_dir = svm_dir / f'fold_{k+1}'
        fold_dir.mkdir(exist_ok=True)
        cm = confusion_matrix(yte, test_pred, labels=list(range(n_class)))
        np.save(fold_dir / 'confusion_matrix.npy', cm)
        print(f"    Fold {k+1} test_acc={test_acc:.4f}")

    svm_mean_test = np.mean(svm_fold_test_accs)
    svm_std_test = np.std(svm_fold_test_accs, ddof=1)

    svm_summary = {
        'group': group_name, 'model': 'SVM',
        'frames': frames, 'neurons': neurons, 'n_class': n_class,
        'test_size': len(test_idx), 'n_folds': cfg['n_folds'],
        'fold_test_accs': [float(a) for a in svm_fold_test_accs],
        'test_acc_mean': float(svm_mean_test), 'test_acc_std': float(svm_std_test),
        'params': {'C': svm_C, 'kernel': svm_kernel, 'gamma': svm_gamma},
    }
    with open(svm_dir / 'summary.json', 'w') as f:
        json.dump(svm_summary, f, indent=2)

    group_summaries['SVM'] = svm_summary
    print(f"\n  [{group_name}][SVM] TEST={svm_mean_test:.4f}±{svm_std_test:.4f}")

    all_model_types = list(cfg['model_types']) + ['SVM']
    plot_model_comparison(group_summaries, str(group_dir), all_model_types, group_name)

    return group_summaries


# ==================== run_all_groups ====================
def run_all_groups(data_dict, groups, cfg):
    for g in groups:
        if g not in data_dict:
            print(f"  ⚠ 跳过 {g}：无数据")
            continue
        X = data_dict[g]['Neuron_data']
        Y_raw = np.asarray(data_dict[g]['Labels']).ravel()
        classes = np.unique(Y_raw)
        mapping = {c: i for i, c in enumerate(classes)}
        Y = np.array([mapping[y] for y in Y_raw])
        n_class = len(classes)
        _, neurons, frames = X.shape
        print(f"\n===== {g}  trials={len(X)}  neurons={neurons}  frames={frames}  classes={n_class} =====")
        train_one_group(X, Y, group_name=g, frames=frames, neurons=neurons, n_class=n_class, cfg=cfg)


# ==================== 主流程 ====================
def main():
    parser = argparse.ArgumentParser(
        description="实验4：Cell 截取数据多模型对比",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--group", type=str, default=None,
                        help="指定组名，如 t_200（对应 ./04_model_ready/t_200_merged.mat）")
    args = parser.parse_args()

    ready_dir = Path("./04_model_ready")
    if not ready_dir.exists():
        print("错误: ./04_model_ready/ 目录不存在，请先运行 4_model_ready_mat.py")
        sys.exit(1)

    available_files = sorted(ready_dir.glob("*_merged.mat"))
    if not available_files:
        print("错误: ./04_model_ready/ 下没有找到 *_merged.mat 文件")
        sys.exit(1)

    # 确定组
    if args.group:
        target_file = ready_dir / f"{args.group}_merged.mat"
        if not target_file.exists():
            avail = [f.stem.replace("_merged", "") for f in available_files]
            print(f"错误: 文件不存在: {target_file}")
            print(f"可用的组: {avail}")
            sys.exit(1)
        groups = [args.group]
        print(f"使用指定组: {args.group}")
    else:
        avail = [f.stem.replace("_merged", "") for f in available_files]
        print("可用的组合并文件:")
        for i, name in enumerate(avail, 1):
            print(f"  [{i}] {name}")
        while True:
            try:
                choice = input(f"\n请选择组 (输入序号 1-{len(avail)}): ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(avail):
                    groups = [avail[idx]]
                    print(f"已选择: {groups[0]}")
                    break
                else:
                    print(f"  无效序号，请输入 1-{len(avail)}")
            except (ValueError, EOFError):
                print(f"  请输入有效数字")

    # 加载数据
    data_dict = {}
    for g in groups:
        g_file = ready_dir / f"{g}_merged.mat"
        print(f"\n读取 {g_file}:")
        g_data = load_merged_mat(str(g_file), [g])
        data_dict.update(g_data)

    if not data_dict:
        print("错误: 无数据加载成功")
        return

    # 多 seed 训练
    for sd in CONFIG['seed']:
        cfg = CONFIG.copy()
        cfg['seed'] = sd
        cfg['save_dir'] = f"./experiment_results/{EXP_NAME}/{groups[0]}/seed_{sd}"
        Path(cfg['save_dir']).mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*60}\n开始训练 seed={sd}\n{'='*60}")
        run_all_groups(data_dict, groups, cfg)

    print(f"\n所有 seed 训练完成，结果保存在 ./experiment_results/{EXP_NAME}/{groups[0]}/")


if __name__ == '__main__':
    main()
