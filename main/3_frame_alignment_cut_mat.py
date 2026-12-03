"""步骤 3：Cell 截取 — 按方差选择神经元到目标数量。

读取步骤2的输出，对每个文件独立计算神经元活动方差，
优先保留高方差神经元，不足时随机补足，最后补零对齐。

用法：
    cd main/
    python 3_frame_alignment_cut_mat.py                          # 默认 2.5s, target_cells=200
    python 3_frame_alignment_cut_mat.py --duration 2.0           # 2.0s 数据
    python 3_frame_alignment_cut_mat.py --target-cells 40 60 69 86 90 114 150 200 227 242 250   # 多个目标值
    python 3_frame_alignment_cut_mat.py --dataset 8_32kHz        # 只跑一个数据集
    python 3_frame_alignment_cut_mat.py --input DIR --output DIR # 手动指定路径

输入：./02_alignment/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*.mat
输出：./03_cutcell/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*cutcell.mat
"""
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.io as sio
from tqdm import tqdm


# ==================== 配置 ====================
DATASET_NAMES = ["8_32kHz", "4_16kHz", "7_28kHz"]
DEFAULT_INPUT = "./02_alignment"
DEFAULT_OUTPUT = "./03_cutcell"
DEFAULT_DURATION = 2.5
DEFAULT_TARGET_CELLS = [200]


def make_dir_suffix(duration_sec: float) -> str:
    return f"{duration_sec:.1f}".replace(".", "_")


def default_input_folder(dataset_name: str, duration_sec: float) -> str:
    suffix = make_dir_suffix(duration_sec)
    return f"./{DEFAULT_INPUT}/{dataset_name}_{suffix}"


def default_output_folder(dataset_name: str, duration_sec: float) -> str:
    suffix = make_dir_suffix(duration_sec)
    return f"{DEFAULT_OUTPUT}/{dataset_name}_{suffix}"


# ==================== 工具 ====================
def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def load_mat(file_path: Path) -> Dict[str, Any]:
    """加载步骤2输出的 MAT 文件。优先读 B_linear_*，回退到 Neuron_data。"""
    m = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)

    # 动态找 B_linear_* 组（137 / 110 / 其他）
    bl_key = None
    for k in m:
        if k.startswith("B_linear_"):
            bl_key = k
            break

    if bl_key:
        dset = m[bl_key]
        neuron = dset.Neuron_data
        labels = dset.Labels
        frame_rate = int(dset.Frame_rate)
    elif "Neuron_data" in m:
        neuron = m["Neuron_data"]
        labels = m["Labels"]
        frame_rate = int(np.squeeze(m["Frame_rate"]))
    else:
        raise KeyError(f"缺少 Neuron_data / B_linear_*：{file_path.name}")

    return {
        "Neuron_data": neuron,
        "Labels": labels,
        "Frame_rate": frame_rate,
    }


# ==================== Cell 截取 ====================
def select_cells(arr: np.ndarray, target_cells: int, session_idx: int) -> np.ndarray:
    """
    对单个 session 的神经元按方差筛选到 target_cells。

    1. 沿 trial 和 frame 维度计算每个 cell 的方差
    2. 优先保留高方差 cell
    3. 不足时从其余真实 cell 中随机补足
    4. target_cells 超过真实 cell 数时补零
    """
    n_trials, n_cells, n_frames = arr.shape

    cell_variances = np.var(arr, axis=(0, 2))
    sorted_indices = np.argsort(cell_variances)[::-1]

    n_high_var = min(n_cells, target_cells)
    high_var_sorted = sorted_indices[:n_high_var]

    if target_cells <= n_high_var:
        selected_high = high_var_sorted[:target_cells]
        selected_random = np.array([], dtype=int)
    else:
        selected_high = high_var_sorted
        n_random_requested = target_cells - len(selected_high)
        remaining_real = np.setdiff1d(
            np.arange(n_cells), selected_high, assume_unique=False
        )
        rng = np.random.default_rng(target_cells * 1000 + session_idx)
        n_random_real = min(n_random_requested, len(remaining_real))
        if n_random_real > 0:
            selected_random = rng.choice(remaining_real, n_random_real, replace=False)
        else:
            selected_random = np.array([], dtype=int)

    final_indices = np.sort(np.concatenate([selected_high, selected_random]).astype(int))
    cropped = arr[:, final_indices, :]

    n_pad = target_cells - cropped.shape[1]
    if n_pad > 0:
        cropped = np.pad(
            cropped,
            ((0, 0), (0, n_pad), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )

    return cropped


# ==================== 单数据集 ====================
def process_dataset(input_folder: str, output_folder: str,
                    target_cells_list: list):
    in_dir, out_dir = Path(input_folder), Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.mat"), key=lambda p: natural_sort_key(p.name))
    if not files:
        print(f"[跳过] 没有 MAT 文件：{in_dir}")
        return 0

    print(f"\n{in_dir}")
    print(f"  -> {out_dir}   （target_cells={target_cells_list}，共 {len(files)} 个文件）")

    # 逐个文件处理
    ok = 0
    for fp in tqdm(files, desc="处理文件"):
        try:
            d = load_mat(fp)
            arr = np.asarray(d["Neuron_data"], dtype=np.float32)
            labels = d["Labels"]

            # 所有 tc 的结果攒到同一个 dict，最后一次性保存
            save_dict: Dict[str, Any] = {}
            for tc in target_cells_list:
                cropped = select_cells(arr, tc, session_idx=ok)
                save_dict[f"t_{tc}"] = {
                    "Neuron_data": cropped,
                    "Labels": labels,
                    "Original_file": fp.name,
                    "n_neurons": np.int32(cropped.shape[1]),
                    "n_trials": np.int32(cropped.shape[0]),
                    "n_frames": np.int32(cropped.shape[2]),
                }

            out_name = f"{fp.name[:fp.name.lower().find('data') + 4]}cutcell.mat"
            out_path = out_dir / out_name
            sio.savemat(out_path, save_dict, do_compression=True, long_field_names=True)
            tqdm.write(f"  {out_name}: " +
                       ", ".join(f"t_{tc}={save_dict[f't_{tc}']['Neuron_data'].shape}"
                                 for tc in target_cells_list))
            ok += 1

        except Exception as e:
            tqdm.write(f"  [跳过] {fp.name}: {e}")

    return ok


# ==================== 入口 ====================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="步骤3：Cell 截取",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="all",
                        choices=DATASET_NAMES + ["all"], help="处理哪个数据集")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="截取时长（秒），只决定读取哪个目录")
    parser.add_argument("--target-cells", type=int, nargs="+",
                        default=DEFAULT_TARGET_CELLS,
                        help="目标神经元数量（可多个，如 69 114 150）")
    parser.add_argument("--input", default=None, help="单目录模式：输入")
    parser.add_argument("--output", default=None, help="单目录模式：输出")
    args = parser.parse_args()

    print(f"Duration {args.duration}s, target_cells={args.target_cells}")

    if args.input or args.output:
        if not (args.input and args.output):
            sys.exit("错误：--input 和 --output 必须同时使用")
        pairs = [(args.input, args.output)]
    elif args.dataset == "all":
        pairs = [(default_input_folder(n, args.duration),
                  default_output_folder(n, args.duration))
                 for n in DATASET_NAMES]
    else:
        pairs = [(default_input_folder(args.dataset, args.duration),
                  default_output_folder(args.dataset, args.duration))]

    missing = [i for i, _ in pairs if not Path(i).exists()]
    if missing:
        print("以下输入路径不存在：")
        for p in missing:
            print(f"  - {Path(p).resolve()}")
        sys.exit(1)

    total = 0
    for in_dir, out_dir in pairs:
        total += process_dataset(in_dir, out_dir, args.target_cells)

    print(f"\n完成：成功处理 {total} 个文件")


if __name__ == "__main__":
    main()
