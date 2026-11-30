"""步骤 2：帧率对齐 — 线性插值到目标帧数。

目标帧数 = 8_32kHz 在对应时长下的真实帧数，其他数据集插值对齐到该数。
--duration 只决定读取哪个目录，不参与帧数计算。

用法：
    cd main/
    python 2_frame_alignment_mat.py
    python 2_frame_alignment_mat.py --duration 2.0
    python 2_frame_alignment_mat.py --dataset 4_16kHz --duration 2.5

输入：./01_truncate/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*.mat
输出：./02_alignment/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*_all_align_data.mat
"""
import re
import sys
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np
import scipy.io as sio
from scipy import interpolate
from tqdm import tqdm


# ==================== 配置 ====================
DATASET_NAMES = ["8_32kHz", "4_16kHz", "7_28kHz"]
DEFAULT_INPUT = "./01_truncate"
DEFAULT_OUTPUT = "./02_alignment"
DEFAULT_DURATION = 2.5

# 8_32kHz 的真实帧率，用来算目标帧数
TARGET_FRAME_RATE = 55


# ==================== 工具 ====================
def make_dir_suffix(duration_sec: float) -> str:
    return f"{duration_sec:.1f}".replace(".", "_")


def default_input_folder(dataset_name: str, duration_sec: float) -> str:
    suffix = make_dir_suffix(duration_sec)
    return f"./{DEFAULT_INPUT}/{dataset_name}_{suffix}"


def default_output_folder(dataset_name: str, duration_sec: float) -> str:
    suffix = make_dir_suffix(duration_sec)
    return f"{DEFAULT_OUTPUT}/{dataset_name}_{suffix}"


def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def is_hdf5(file_path: Path) -> bool:
    with open(file_path, "rb") as f:
        return f.read(4) == b"\x89HDF"


def load_mat(file_path: Path) -> Dict[str, Any]:
    if is_hdf5(file_path):
        with h5py.File(file_path, "r") as f:
            if "Neuron_data" not in f:
                raise KeyError("缺少 'Neuron_data'")
            neuron = np.transpose(f["Neuron_data"][()], (2, 1, 0))
            labels = f["Labels"][()]
            frame_rate = float(np.array(f["Frame_rate"][()]).squeeze())
    else:
        m = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
        if "Neuron_data" not in m:
            raise KeyError("缺少 'Neuron_data'")
        neuron = m["Neuron_data"]
        labels = m["Labels"]
        frame_rate = float(np.squeeze(m["Frame_rate"]))
    return {"Neuron_data": neuron, "Labels": labels, "Frame_rate": frame_rate}


def make_out_name(file_name: str) -> str:
    idx = file_name.lower().find("data")
    if idx < 0:
        return f"{file_name}_all_align_data.mat"
    return f"{file_name[:idx + 4]}all_align_data.mat"


# ==================== 帧变换 ====================
def linear_interpolation(neuron: np.ndarray, target_len: int,
                         frame_rate: float) -> np.ndarray:
    """线性插值到目标帧数。用文件真实帧率反推时长。"""
    original_len = neuron.shape[-1]
    duration_sec = original_len / frame_rate
    interp_to = int(56 * duration_sec - 1)
    remove_n = interp_to - target_len

    if remove_n < 0:
        raise ValueError(
            f"target_len({target_len}) 超过插值帧数 interp_to({interp_to})；"
            f"原始 {original_len} 帧，帧率 {frame_rate}fps，推得 {duration_sec}s"
        )

    if remove_n == 0:
        src = np.linspace(0, 1, original_len)
        dst = np.linspace(0, 1, target_len)
        return interpolate.interp1d(src, neuron, kind="linear", axis=-1)(dst)

    src = np.linspace(0, 1, original_len)
    dst = np.linspace(0, 1, interp_to)
    interp = interpolate.interp1d(src, neuron, kind="linear", axis=-1)(dst)

    odds = list(range(1, interp_to, 2))
    mid = len(odds) // 2
    drop = odds[mid - remove_n // 2: mid + remove_n // 2 + (remove_n % 2)]
    return np.delete(interp, drop, axis=-1)


# ==================== 单文件 ====================
def process_single_file(file_path: Path, out_dir: Path, target_len: int) -> str:
    data = load_mat(file_path)
    baseline = data["Neuron_data"]

    # 8_32kHz 本身就是目标帧数，不需要插值（但两组都存，保持一致）
    if abs(baseline.shape[-1] - target_len) <= 2:
        aligned = baseline.copy()
    else:
        aligned = linear_interpolation(baseline, target_len, data["Frame_rate"])

    group_aligned = f"B_linear_{target_len}"
    save_all = {
        "A_baseline": {
            "Neuron_data": baseline.astype(np.float32),
            "Labels": data["Labels"],
            "Frame_rate": np.int32(data["Frame_rate"]),
            "Method": "none",
            "Deconvolved": np.int32(0),
            "Original_file": file_path.name,
            "n_trials": np.int32(baseline.shape[0]),
            "n_neurons": np.int32(baseline.shape[1]),
        },
        group_aligned: {
            "Neuron_data": aligned.astype(np.float32),
            "Labels": data["Labels"],
            "Frame_rate": np.int32(target_len),
            "Method": "linear",
            "Deconvolved": np.int32(0),
            "Original_file": file_path.name,
            "n_trials": np.int32(aligned.shape[0]),
            "n_neurons": np.int32(aligned.shape[1]),
        },
        "Labels": data["Labels"],
    }

    out_path = out_dir / make_out_name(file_path.name)
    sio.savemat(out_path, save_all, do_compression=True, long_field_names=True)
    return f"{baseline.shape[-1]} -> {aligned.shape[-1]} 帧"


def process_dataset(input_folder: str, output_folder: str,
                    target_len: int):
    in_dir, out_dir = Path(input_folder), Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.mat"), key=lambda p: natural_sort_key(p.name))
    if not files:
        print(f"[跳过] 没有 MAT 文件：{in_dir}")
        return 0, 0

    print(f"\n{in_dir}")
    print(f"  -> {out_dir}   （目标 {target_len} 帧，共 {len(files)} 个文件）")

    ok = fail = 0
    for fp in tqdm(files, desc=in_dir.name):
        try:
            info = process_single_file(fp, out_dir, target_len)
            ok += 1
            tqdm.write(f"  {fp.name}: {info}")
        except Exception as e:
            fail += 1
            tqdm.write(f"  [失败] {fp.name}: {e}")
    return ok, fail


# ==================== 入口 ====================
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="步骤2：帧率对齐",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="all",
                        choices=DATASET_NAMES + ["all"], help="处理哪个数据集")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help="截取时长（秒），只决定读取哪个目录")
    parser.add_argument("--input", default=None, help="单目录模式：输入")
    parser.add_argument("--output", default=None, help="单目录模式：输出")
    args = parser.parse_args()

    # 目标帧数 = 8_32kHz 在该 duration 下的真实帧数
    target_len = int(TARGET_FRAME_RATE * args.duration)
    print(f"Duration {args.duration}s -> 目标帧数 {target_len} "
          f"(基于 {TARGET_FRAME_RATE}fps)")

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

    total_ok = total_fail = 0
    for in_dir, out_dir in pairs:
        ok, fail = process_dataset(in_dir, out_dir, target_len)
        total_ok += ok
        total_fail += fail

    print(f"\n完成：成功 {total_ok}，失败 {total_fail}")
    sys.exit(1 if total_fail else 0)


if __name__ == "__main__":
    main()