"""实验脚本3：cell 截取数据，跨数据集合并后训练对比。

Group 名从 .mat 文件 keys 中动态发现（t_40, t_60, t_69, ...），不硬编码。
支持 --duration 参数自动拼路径，和 3_frame_alignment_cut_mat.py 对齐。

用法：
    python 3_frame_alignment_cut_experiment.py
    python 3_frame_alignment_cut_experiment.py --duration 2.0
    python 3_frame_alignment_cut_experiment.py --duration 2.5
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Union

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, Subset, DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from scipy import stats


# ==================== 配置 ====================
SCRIPT_NAME = Path(sys.argv[0]).stem

DATASET_NAMES = ["8_32kHz", "4_16kHz", "7_28kHz"]

CONFIG = {
    'hidden_sizes': [1024, 512, 256],
    'lr': 1e-4,
    'weight_decay': 1e-4,
    'dropout': 0.3,
    'batch_size': 32,
    'num_epochs': 100,
    'n_folds': 10,
    'test_ratio': 0.2,
    'seed': [42, 123, 7, 2024, 999, 2025, 314, 2718, 1618, 8888],
    'save_dir': f'./experiment_results/{SCRIPT_NAME}',
}


# ==================== 路径工具 ====================
def make_dir_suffix(duration_sec: float) -> str:
    return f"{duration_sec:.1f}".replace(".", "_")


def default_cutcell_folder(dataset_name: str, duration_sec: float) -> str:
    suffix = make_dir_suffix(duration_sec)
    return f"./03_cutcell/{dataset_name}_{suffix}"


# ==================== 动态发现 groups ====================
def discover_groups(mat_data):
    """从 mat 文件 keys 中动态发现 t_{N} 格式的 group 名"""
    pattern = re.compile(r'^t_\d+$')
    groups = sorted([k for k in mat_data.keys() if pattern.match(k)],
                    key=lambda x: int(x.split('_')[1]))
    return groups


# ==================== 画图函数 ====================
def plot_training_curves(group_name, all_fold_history, save_dir):
    if not all_fold_history:
        print(f"  ⚠ [{group_name}] 无 fold 历史，跳过训练曲线")
        return
    epochs = all_fold_history[0]['epoch']
    tr_mean = np.mean([h['train_loss'] for h in all_fold_history], axis=0)
    tr_std = np.std([h['train_loss'] for h in all_fold_history], axis=0)
    va_mean = np.mean([h['val_loss'] for h in all_fold_history], axis=0)
    va_std = np.std([h['val_loss'] for h in all_fold_history], axis=0)
    acc_mean = np.mean([h['val_acc'] for h in all_fold_history], axis=0)
    acc_std = np.std([h['val_acc'] for h in all_fold_history], axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].fill_between(epochs, np.array(tr_mean)-np.array(tr_std), np.array(tr_mean)+np.array(tr_std), alpha=0.2)
    axes[0].plot(epochs, tr_mean, label='Train')
    axes[0].set_title(f'{group_name} — Train Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].fill_between(epochs, np.array(va_mean)-np.array(va_std), np.array(va_mean)+np.array(va_std), alpha=0.2)
    axes[1].plot(epochs, va_mean, label='Val', color='C1')
    axes[1].set_title(f'{group_name} — Val Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[2].fill_between(epochs, np.array(acc_mean)-np.array(acc_std), np.array(acc_mean)+np.array(acc_std), alpha=0.2)
    axes[2].plot(epochs, acc_mean, label='Val Acc', color='C2')
    axes[2].set_title(f'{group_name} — Val Accuracy'); axes[2].legend(); axes[2].grid(True, alpha=0.3)
    for ax in axes:
        ax.set_xlabel('Epoch')
    axes[0].set_ylabel('Loss'); axes[1].set_ylabel('Loss'); axes[2].set_ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig(Path(save_dir) / f'{group_name}_curves.png', dpi=150)
    plt.close()


def plot_confusion(cm, group_name, save_dir, class_names=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Blues', values_format='.0f')
    ax.set_title(f'{group_name} — Confusion Matrix (10-fold avg)')
    plt.tight_layout()
    plt.savefig(Path(save_dir) / f'{group_name}_confusion.png', dpi=150)
    plt.close()


def plot_group_comparison(all_summaries, save_dir, groups):
    valid_groups = [g for g in groups if g in all_summaries]
    if len(valid_groups) == 0:
        print("  [plot_group_comparison] No valid groups, skipping.")
        return
    means = [all_summaries[g]['test_acc_mean'] for g in valid_groups]
    stds = [all_summaries[g]['test_acc_std'] for g in valid_groups]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(valid_groups)))
    bars = ax.bar(valid_groups, means, yerr=stds, capsize=10,
                  color=colors, edgecolor='black')
    ax.set_ylabel('Test Accuracy', fontsize=13)
    ax.set_title('Cell Cut Comparison (10-fold, 8:2 test)', fontsize=14)
    ax.set_ylim(0, max(means) * 1.1 + 0.05)
    ax.grid(axis='y', alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{m:.4f}', ha='center', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(Path(save_dir) / 'group_comparison.png', dpi=150)
    plt.close()


# ==================== 模型 ====================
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
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-8)
        x = self.input_projs[task_idx](x)
        x = self.shared(x)
        return self.heads[task_idx](x)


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


# ==================== 训练 ====================
def train_one_group(X, Y, group_name, frames, neurons, n_class, cfg):
    n = len(X)

    if n < cfg['n_folds'] * 2:
        print(f"  ⚠ [{group_name}] 数据量太少 (n={n})，跳过训练")
        return {
            'group': group_name, 'frames': frames, 'neurons': neurons, 'n_class': n_class,
            'test_size': 0, 'n_folds': 0,
            'fold_test_accs': [], 'test_acc_mean': float('nan'), 'test_acc_std': float('nan'),
        }, [], []

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tv_idx, test_idx, folds = make_splits(n, cfg['n_folds'], cfg['test_ratio'], cfg['seed'])

    print(f"  [{group_name}] total={n}, tv={len(tv_idx)}, test={len(test_idx)}")

    Xt = torch.tensor(X, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.long)
    full_ds = TensorDataset(Xt, Yt)
    test_loader = DataLoader(Subset(full_ds, test_idx), batch_size=64, shuffle=False)

    group_dir = Path(cfg['save_dir']) / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    all_fold_history = []
    all_fold_test_accs = []
    all_fold_test_preds = []
    all_fold_test_true = []

    for k, (tr_idx, va_idx) in enumerate(folds):
        print(f"\n  [{group_name}] Fold {k+1}/{cfg['n_folds']}  train={len(tr_idx)} val={len(va_idx)}")
        fold_dir = group_dir / f'fold_{k+1}'
        fold_dir.mkdir(exist_ok=True)

        model = MultiTaskMLP(
            input_sizes=[neurons * frames],
            hidden_sizes=cfg['hidden_sizes'],
            task_sizes=[n_class],
            dropout_rate=cfg['dropout'], use_batch_norm=True, activation='leaky_relu'
        ).to(device)

        opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        crit = nn.CrossEntropyLoss()
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5)

        tr_loader = DataLoader(Subset(full_ds, tr_idx), batch_size=cfg['batch_size'], shuffle=True)
        va_loader = DataLoader(Subset(full_ds, va_idx), batch_size=64, shuffle=False)

        history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_acc': []}
        best_val_loss = float('inf')
        best_state = None

        for epoch in range(cfg['num_epochs']):
            model.train()
            tloss, tn = 0.0, 0
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb, task_idx=0), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                tloss += loss.item() * len(yb)
                tn += len(yb)

            model.eval()
            vloss, vn, correct = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    logits = model(xb, task_idx=0)
                    l = crit(logits, yb)
                    vloss += l.item() * len(yb)
                    vn += len(yb)
                    correct += (logits.argmax(1) == yb).sum().item()
            acc = correct / max(vn, 1)
            sched.step(vloss / max(vn, 1))

            history['epoch'].append(epoch + 1)
            history['train_loss'].append(float(tloss / tn))
            history['val_loss'].append(float(vloss / max(vn, 1)))
            history['val_acc'].append(float(acc))

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"    Ep{epoch+1}: tr={tloss/tn:.4f}  val={vloss/max(vn,1):.4f}  acc={acc:.4f}")

            if vloss / max(vn, 1) < best_val_loss:
                best_val_loss = vloss / max(vn, 1)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is None:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        torch.save(best_state, fold_dir / 'best_model.pt')
        pd.DataFrame(history).to_csv(fold_dir / 'history.csv', index=False)
        all_fold_history.append(history)

        # fold test
        model.eval()
        correct, total = 0, 0
        fold_preds, fold_true = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb, task_idx=0)
                preds = logits.argmax(1)
                correct += (preds == yb).sum().item()
                total += len(yb)
                fold_preds.extend(preds.cpu().numpy().tolist())
                fold_true.extend(yb.cpu().numpy().tolist())
        fold_test_acc = correct / max(total, 1)
        all_fold_test_accs.append(fold_test_acc)
        all_fold_test_preds.append(fold_preds)
        all_fold_test_true.append(fold_true)

        print(f"  Fold {k+1} best_val={best_val_loss:.4f}  test_acc={fold_test_acc:.4f}")

    mean_test = np.mean(all_fold_test_accs) if all_fold_test_accs else float('nan')
    std_test = np.std(all_fold_test_accs) if all_fold_test_accs else float('nan')

    # 混淆矩阵
    if all_fold_test_true:
        all_preds_flat = [p for fold_p in all_fold_test_preds for p in fold_p]
        all_true_flat = [t for fold_t in all_fold_test_true for t in fold_t]
        overall_cm = confusion_matrix(all_true_flat, all_preds_flat, labels=list(range(n_class)))
        np.save(group_dir / 'overall_confusion_matrix.npy', overall_cm)
        plot_confusion(overall_cm, group_name, cfg['save_dir'],
                       class_names=[f'C{i}' for i in range(n_class)])

    summary = {
        'group': group_name, 'frames': frames, 'neurons': neurons, 'n_class': n_class,
        'test_size': len(test_idx), 'n_folds': cfg['n_folds'],
        'fold_test_accs': all_fold_test_accs,
        'test_acc_mean': mean_test, 'test_acc_std': std_test,
    }
    with open(group_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{group_name}] TEST={mean_test:.4f}±{std_test:.4f}")
    return summary, all_fold_history, all_fold_test_accs


def run_all_groups(data_dict, groups, cfg):
    all_summaries = {}
    active_groups = [g for g in groups if g in data_dict and len(data_dict[g]['Neuron_data']) > 0]

    if not active_groups:
        print("  ⚠ 所有组都无数据，退出")
        return {}

    print(f"\n  活跃组: {active_groups}")

    for g in active_groups:
        X = data_dict[g]['Neuron_data']
        Y_raw = np.asarray(data_dict[g]['Labels']).ravel()
        classes = np.unique(Y_raw)
        Y = np.array([{c: i for i, c in enumerate(classes)}[y] for y in Y_raw])
        _, neurons, frames = X.shape
        print(f"\n===== {g}  trials={len(X)}  neurons={neurons}  frames={frames}  classes={len(classes)} =====")

        summary, history, fold_accs = train_one_group(
            X, Y, group_name=g, frames=frames, neurons=neurons, n_class=len(classes), cfg=cfg
        )
        all_summaries[g] = summary

        plot_training_curves(g, history, cfg['save_dir'])

    # 对比表
    if len(active_groups) >= 2:
        rows = [{'Group': g, 'Neurons': all_summaries[g]['neurons'], 'Frames': all_summaries[g]['frames'],
                 'Test Acc (mean)': round(all_summaries[g]['test_acc_mean'], 4),
                 'Test Acc (std)': round(all_summaries[g]['test_acc_std'], 4),
                 'Test N': all_summaries[g]['test_size']} for g in active_groups]
        pd.DataFrame(rows).to_csv(Path(cfg['save_dir']) / 'final_comparison.csv', index=False)
        plot_group_comparison(all_summaries, cfg['save_dir'], active_groups)

    # 配对 t-test
    if len(active_groups) >= 2:
        ttest_rows = []
        for i in range(len(active_groups)):
            for j in range(i+1, len(active_groups)):
                a, b = active_groups[i], active_groups[j]
                accs_a = all_summaries[a]['fold_test_accs']
                accs_b = all_summaries[b]['fold_test_accs']
                if len(accs_a) >= 2 and len(accs_b) >= 2:
                    t, p = stats.ttest_rel(accs_a, accs_b)
                    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
                    print(f"  {a} vs {b}: t={t:.3f}, p={p:.4f}  {sig}")
                    ttest_rows.append({'Comparison': f'{a} vs {b}', 't': round(t, 3), 'p': round(p, 4), 'Sig': sig})
        if ttest_rows:
            pd.DataFrame(ttest_rows).to_csv(Path(cfg['save_dir']) / 'ttest_results.csv', index=False)

    with open(Path(cfg['save_dir']) / 'all_summaries.json', 'w') as f:
        json.dump(all_summaries, f, indent=2)

    return all_summaries


# ==================== 数据加载 ====================
class MATDatasetProcessor:
    def __init__(self, input_folder: Union[str, Path]):
        self.input_folder = Path(input_folder)

    @staticmethod
    def natural_sort_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]

    def find_extract_mat_files(self):
        mat_files = sorted(self.input_folder.glob("*.mat"), key=self.natural_sort_key)
        print(f"找到 {len(mat_files)} 个MAT文件")
        return mat_files

    def load_extract_mat_file(self, file_path: Path, groups):
        try:
            mat_data = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
            result = {}
            for g in groups:
                if g not in mat_data:
                    continue
                d = mat_data[g]
                result[g] = {
                    'Neuron_data': d.Neuron_data,
                    'Labels': d.Labels,
                }
            if not result:
                print(f"  ⚠ {file_path.name} 中无有效 group 数据")
                return None
            return result
        except Exception as e:
            print(f"  ⚠ 加载失败 {file_path.name}: {e}")
            return None

    def process_all_files(self, groups, label_col=0):
        mat_files = self.find_extract_mat_files()
        if not mat_files:
            return {}

        data_dict = {g: {'Neuron_data': [], 'labels': []} for g in groups}

        for mat_file in tqdm(mat_files, desc="处理MAT文件"):
            one = self.load_extract_mat_file(mat_file, groups)
            if one is None:
                continue
            for g, d in one.items():
                if d['Neuron_data'] is not None:
                    data_dict[g]['Neuron_data'].append(d['Neuron_data'])
                if d['Labels'] is not None:
                    data_dict[g]['labels'].append(d['Labels'])

        # 动态发现 groups（如果传入的是空列表，从第一个文件发现）
        if not groups:
            for mf in mat_files:
                try:
                    mat_data = sio.loadmat(mf, squeeze_me=True, struct_as_record=False)
                    groups = discover_groups(mat_data)
                    if groups:
                        print(f"  动态发现 groups: {groups}")
                        break
                except Exception:
                    continue

        final_data_dict = {}
        for g in groups:
            if not data_dict[g]['Neuron_data']:
                continue

            neuron_list = [np.asarray(arr, dtype=np.float64) for arr in data_dict[g]['Neuron_data']]
            label_list = data_dict[g]['labels']

            max_neurons = max(arr.shape[1] for arr in neuron_list)
            max_frames = max(arr.shape[2] for arr in neuron_list)

            padded_arrays = []
            for arr in neuron_list:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                n_trials, n_neurons, n_frames = arr.shape
                if n_neurons < max_neurons:
                    arr = np.pad(arr, ((0, 0), (0, max_neurons - n_neurons), (0, 0)), constant_values=0)
                if n_frames < max_frames:
                    arr = np.pad(arr, ((0, 0), (0, 0), (0, max_frames - n_frames)), constant_values=0)
                padded_arrays.append(arr.astype(np.float32))

            nd = np.concatenate(padded_arrays, axis=0)
            labs = np.concatenate(label_list, axis=0)

            final_data_dict[g] = {
                'Neuron_data': nd,
                'Labels': labs[:, label_col].astype(np.int64) if labs.ndim > 1 else labs.astype(np.int64),
                'Frame_rate': nd.shape[-1],
            }
            print(f"  {g}: trials={nd.shape[0]}, neurons={nd.shape[1]}, frames={nd.shape[2]}")

        return final_data_dict


def process_dataset(input_folder: str, groups, label_col=0):
    processor = MATDatasetProcessor(input_folder=input_folder)
    return processor.process_all_files(groups, label_col=label_col)


# ==================== 主流程 ====================
def main():
    parser = argparse.ArgumentParser(
        description="实验3：Cell 截取数据跨数据集合并训练对比",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--duration", type=float, default=2.5,
                        help="截取时长（秒），决定读取 ./03_cutcell/{dataset}_{suffix}/ 下的数据")
    args = parser.parse_args()

    # 自动拼路径
    input_folders = [default_cutcell_folder(name, args.duration) for name in DATASET_NAMES]

    valid_folders = [f for f in input_folders if Path(f).exists()]
    if not valid_folders:
        print(f"错误: 以下数据集路径都不存在！")
        for f in input_folders:
            print(f"  - {Path(f).resolve()}")
        sys.exit(1)

    print(f"Duration {args.duration}s")
    print(f"将处理 {len(valid_folders)} 个数据集:")
    for f in valid_folders:
        print(f"  - {f}")

    # 动态发现 groups
    discovered_groups = None
    for folder in valid_folders:
        mat_files = sorted(Path(folder).glob("*.mat"))
        for mf in mat_files:
            try:
                mat_data = sio.loadmat(mf, squeeze_me=True, struct_as_record=False)
                discovered_groups = discover_groups(mat_data)
                if discovered_groups:
                    print(f"  从 {mf.name} 动态发现 groups: {discovered_groups}")
                    break
            except Exception:
                continue
        if discovered_groups:
            break

    if not discovered_groups:
        print("错误: 无法从数据中动态发现 groups！")
        sys.exit(1)

    # 跨数据集合并
    pool = defaultdict(list)
    for folder in valid_folders:
        print(f"\n处理: {folder}")
        data_dict = process_dataset(input_folder=folder, groups=discovered_groups)
        if not data_dict:
            continue
        folder_name = Path(folder).name
        for g in data_dict:
            pool[g].append((folder_name, data_dict[g]))

    if not pool:
        print("错误: 无数据")
        return

    merged_data_dict = {}
    for g, sources in pool.items():
        print(f"\n=== 合并 {g}：{len(sources)} 个来源 ===")
        all_X = [s[1]['Neuron_data'] for s in sources]
        all_Y = [s[1]['Labels'] for s in sources]

        max_neurons = max(x.shape[1] for x in all_X)
        max_frames = max(x.shape[2] for x in all_X)

        padded_all_X = []
        for X in all_X:
            n_trials, n_neurons, n_frames = X.shape
            if n_neurons < max_neurons:
                X = np.pad(X, ((0, 0), (0, max_neurons - n_neurons), (0, 0)), constant_values=0)
            if n_frames < max_frames:
                X = np.pad(X, ((0, 0), (0, 0), (0, max_frames - n_frames)), constant_values=0)
            padded_all_X.append(X)

        merged_X = np.concatenate(padded_all_X, axis=0)
        merged_Y = np.concatenate(all_Y, axis=0)
        print(f"  → {merged_X.shape[0]} trials, neurons={merged_X.shape[1]}, frames={merged_X.shape[2]}")

        merged_data_dict[g] = {'Neuron_data': merged_X, 'Labels': merged_Y}

    # 多 seed 训练
    for sd in CONFIG['seed']:
        cfg = CONFIG.copy()
        cfg['seed'] = sd
        cfg['save_dir'] = f"./experiment_results/{SCRIPT_NAME}/seed_{sd}"
        Path(cfg['save_dir']).mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*60}\n开始训练 seed={sd}\n{'='*60}")
        run_all_groups(merged_data_dict, discovered_groups, cfg=cfg)

    print("\n所有 seed 训练完成，结果保存在 ./experiment_results/")


if __name__ == '__main__':
    main()