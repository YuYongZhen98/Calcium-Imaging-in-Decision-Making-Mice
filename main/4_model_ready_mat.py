"""步骤 4：跨数据集合并 + Padding 对齐。

读取步骤3的输出（*cutcell.mat），合并多个数据集，
按最大 neuron / frame 维度 padding 对齐，保存为 .mat。

用法：
    cd main/
    python 4_model_ready_mat.py --groups t_69 t_114 t_200
    python 4_model_ready_mat.py --duration 2.0 --groups t_69 t_114
    python 4_model_ready_mat.py --dataset 8_32kHz 4_16kHz --groups t_69
    python 4_model_ready_mat.py --output ./04_model_ready

输入：./03_cutcell/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*.mat
输出：./04_model_ready/{group}_merged.mat
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio
from tqdm import tqdm


# ==================== 配置 ====================
DATASET_NAMES = ["8_32kHz", "4_16kHz", "7_28kHz"]
DEFAULT_DURATION = 2.5
DEFAULT_GROUPS = ["t_200"]
DEFAULT_INPUT = "./03_cutcell"
DEFAULT_OUTPUT = "./04_model_ready"


def make_dir_suffix(duration_sec: float) -> str:
    return f"{duration_sec:.1f}".replace(".", "_")


def default_input_folders(dataset_names: list, duration_sec: float) -> list:
    suffix = make_dir_suffix(duration_sec)
    return [f"./{DEFAULT_INPUT}/{n}_{suffix}" for n in dataset_names]


# ==================== 工具 ====================
def natural_sort_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def find_mat_files(folder: Path):
    return sorted(folder.glob("*.mat"), key=lambda x: natural_sort_key(x.name))


def load_cutcell_mat(file_path: Path, groups: list):
    """加载步骤3的 cutcell.mat，返回 {group: {'Neuron_data': X, 'Labels': Y}}。"""
    m = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
    result = {}
    for g in groups:
        if g not in m:
            continue
        dset = m[g]
        neuron = dset.Neuron_data
        labels = dset.Labels
        if labels.ndim > 1:
            labels = labels[:, 0]
        result[g] = {
            "Neuron_data": neuron.astype(np.float32),
            "Labels": labels.astype(np.int64),
        }
    return result if result else None


# ==================== 主流程 ====================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="步骤4：跨数据集合并 + Padding",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", nargs="+", default=DATASET_NAMES,
                        choices=DATASET_NAMES,
                        help="要合并的数据集（可多个）")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="截取时长（秒），只决定读取哪个目录")
    parser.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS,
                        help="要处理的组名（如 t_69 t_114 t_200）")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="合并后保存目录")
    args = parser.parse_args()

    input_folders = default_input_folders(args.dataset, args.duration)
    save_dir = Path(args.output)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Duration: {args.duration}s")
    print(f"Datasets: {args.dataset}")
    print(f"Groups: {args.groups}")
    print(f"Output: {save_dir}")

    # 检查输入路径
    for f in input_folders:
        if not Path(f).exists():
            print(f"  ⚠ 路径不存在: {f}")
            sys.exit(1)

    # pool[group] = [(dataset_name, {'Neuron_data': X, 'Labels': Y}), ...]
    pool = defaultdict(list)

    for folder in input_folders:
        folder = Path(folder)
        mat_files = find_mat_files(folder)
        print(f"\n{folder.name}: {len(mat_files)} 个文件")

        dataset_X = {g: [] for g in args.groups}
        dataset_Y = {g: [] for g in args.groups}

        for fp in tqdm(mat_files, desc=folder.name):
            data_dict = load_cutcell_mat(fp, args.groups)
            if data_dict is None:
                continue
            for g in data_dict:
                dataset_X[g].append(data_dict[g]["Neuron_data"])
                dataset_Y[g].append(data_dict[g]["Labels"])

        # 合并当前数据集的所有文件
        for g in args.groups:
            if not dataset_X[g]:
                continue
            X = np.concatenate(dataset_X[g], axis=0)
            Y = np.concatenate(dataset_Y[g], axis=0)
            pool[g].append((folder.name, {"Neuron_data": X, "Labels": Y}))
            print(f"  ✓ {g}: {X.shape[0]} trials, shape={X.shape}")

    # ==================== 跨数据集合并 + padding ====================
    merged_data_dict = {}

    for g, sources in pool.items():
        if not sources:
            continue

        print(f"\n--- {g} ({len(sources)} 个来源) ---")
        all_X = []
        all_Y = []
        for src_name, src_dict in sources:
            X = src_dict["Neuron_data"]
            Y = src_dict["Labels"]
            print(f"  {src_name}: {X.shape[0]} trials, "
                  f"neurons={X.shape[1]}, frames={X.shape[2]}")
            all_X.append(X)
            all_Y.append(Y)

        # Padding 目标
        max_neurons = max(x.shape[1] for x in all_X)
        max_frames = max(x.shape[2] for x in all_X)
        print(f"  统一目标: neurons={max_neurons}, frames={max_frames}")

        padded_all_X = []
        for X in all_X:
            n_trials, n_neurons, n_frames = X.shape
            pad_neurons = max_neurons - n_neurons
            pad_frames = max_frames - n_frames
            if pad_neurons > 0 or pad_frames > 0:
                X = np.pad(
                    X,
                    ((0, 0), (0, pad_neurons), (0, pad_frames)),
                    mode="constant",
                    constant_values=0.0,
                )
            padded_all_X.append(X)

        merged_X = np.concatenate(padded_all_X, axis=0)
        merged_Y = np.concatenate(all_Y, axis=0)

        print(f"  → 合并后: trials={merged_X.shape[0]}, "
              f"neurons={merged_X.shape[1]}, frames={merged_X.shape[2]}")
        print(f"  → Labels: shape={merged_Y.shape}, "
              f"unique_classes={np.unique(merged_Y)}")

        merged_data_dict[g] = {
            "Neuron_data": merged_X,
            "Labels": merged_Y,
        }

    # ==================== 保存 ====================
    for g, data in merged_data_dict.items():
        save_path = save_dir / f"{g}_merged.mat"
        sio.savemat(
            str(save_path),
            {"Neuron_data": data["Neuron_data"], "Labels": data["Labels"]},
        )
        print(f"\n✓ 已保存: {save_path}")
        print(f"  Neuron_data: {data['Neuron_data'].shape}")
        print(f"  Labels: {data['Labels'].shape}")

    print(f"\n完成！共保存 {len(merged_data_dict)} 个合并数据集")


if __name__ == "__main__":
    main()