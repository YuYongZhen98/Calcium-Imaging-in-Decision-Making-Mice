"""步骤 1：把原始钙成像数据截到固定时间窗（默认 1.0s~3.5s，共 2.5s）。

用法：
    cd main/
    python 1_truncate_time_2_5_mat.py                  # 用默认配置跑全部 3 个数据集
    python 1_truncate_time_2_5_mat.py --duration 2.0  # 截 2.0s，输出目录自动变为 *_2_0
    python 1_truncate_time_2_5_mat.py --input ../data/02_compact_label_data/8_32kHz --output ./01_truncate/8_32kHz_2_0

输入：../data/02_compact_label_data/{8_32kHz,4_16kHz,7_28kHz}/*.mat
输出：./01_truncate/{8_32kHz,4_16kHz,7_28kHz}_{后缀}/*_{后缀}_truncate_data.mat
"""
import re
import sys
from pathlib import Path
from typing import Any, Dict

import h5py
import numpy as np
import scipy.io as sio
from tqdm import tqdm


# ==================== 配置 ====================
DEFAULT_START = 1.0
DEFAULT_DURATION = 2.5

DEFAULT_INPUT_FOLDERS = [
    "../data/02_compact_label_data/8_32kHz",
    "../data/02_compact_label_data/4_16kHz",
    "../data/02_compact_label_data/7_28kHz",
]

DEFAULT_OUTPUT = "./01_truncate"


# ==================== 工具 ====================
def make_dir_suffix(duration_s: float) -> str:
    """2.5 -> '2_5', 2.0 -> '2_0'"""
    return f"{duration_s:.1f}".replace(".", "_")


def default_output_folder(input_folder: str, duration_s: float) -> str:
    """根据输入目录名和持续时间自动生成输出目录"""
    suffix = make_dir_suffix(duration_s)
    base = Path(input_folder).name  # e.g. "8_32kHz"
    return f"./{DEFAULT_OUTPUT}/{base}_{suffix}"


def natural_sort_key(s: str):
    """按数字大小排序，保证 session 顺序是 1,2,...,10 而不是 1,10,11..."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def is_hdf5(file_path: Path) -> bool:
    with open(file_path, "rb") as f:
        return f.read(4) == b"\x89HDF"


def load_mat(file_path: Path) -> Dict[str, Any]:
    """读取一个 MAT 文件，统一返回 (trials, cells, frames) 排布的数组和标签。"""
    if is_hdf5(file_path):
        with h5py.File(file_path, "r") as f:
            if "Neuron_data" not in f:
                raise KeyError(f"{file_path.name} 中缺少 'Neuron_data'")
            # 原始排布 (cells, frames, trials) -> (trials, cells, frames)
            neuron = np.transpose(f["Neuron_data"][()], (2, 1, 0))
            labels = f["Labels"][()]
            frame_rate = float(np.array(f["Frame_rate"][()]).squeeze())
    else:
        m = sio.loadmat(file_path, squeeze_me=True, struct_as_record=False)
        if "Neuron_data" not in m:
            raise KeyError(f"{file_path.name} 中缺少 'Neuron_data'")
        neuron = m["Neuron_data"]
        labels = m["Labels"]
        frame_rate = float(np.squeeze(m["Frame_rate"]))

    return {
        "Neuron_data": neuron,
        "Labels": labels,
        "Frame_rate": frame_rate,
    }


def truncate(data: Dict[str, Any], start_s: float, duration_s: float) -> np.ndarray:
    """按帧率截取时间维到 [start_s, start_s + duration_s]。"""
    neuron = data["Neuron_data"]
    n_frames = neuron.shape[2]
    start = int(start_s * data["Frame_rate"])
    end = start + int(duration_s * data["Frame_rate"])

    if n_frames < end:
        end = n_frames
        if end <= start:
            raise ValueError(f"截取区间为空：帧率 {data['Frame_rate']}，共 {n_frames} 帧")

    truncated = neuron[:, :, start:end]
    print(f"    {n_frames} -> {truncated.shape[2]} 帧")
    return truncated


def make_out_name(file_name: str, duration_s: float) -> str:
    """xxx_extract_data.mat -> xxx_2_5_truncate_data.mat"""
    suffix = make_dir_suffix(duration_s)
    key = "extract_data"
    idx = file_name.lower().find(key)
    if idx < 0:
        return f"{file_name}_{suffix}_truncate_data.mat"
    return f"{file_name[:idx]}{suffix}_truncate_data.mat"


# ==================== 主流程 ====================
def process_dataset(input_folder: str, output_folder: str,
                    start_s: float = DEFAULT_START,
                    duration_s: float = DEFAULT_DURATION):
    in_dir, out_dir = Path(input_folder), Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(in_dir.glob("*.mat"), key=lambda p: natural_sort_key(p.name))
    if not files:
        print(f"[跳过] 没有 MAT 文件：{in_dir}")
        return 0, 0

    print(f"\n{'='*60}\n{in_dir}  ->  {out_dir}\n共 {len(files)} 个文件\n{'='*60}")

    ok = fail = 0
    for fp in tqdm(files, desc=in_dir.name):
        try:
            data = load_mat(fp)
            truncated = truncate(data, start_s, duration_s)
            out_name = make_out_name(fp.name, duration_s)
            out_path = out_dir / out_name
            # 字段名仍叫 Neuron_data，存的是截断后的数据（下游步骤③读此字段名）
            sio.savemat(
                out_path,
                {
                    "Neuron_data": truncated,
                    "Labels": data["Labels"],
                    "Original_file": fp.name,
                    "Frame_rate": data["Frame_rate"],
                },
                do_compression=True,
                long_field_names=True,
            )
            ok += 1
        except Exception as e:
            print(f"\n[失败] {fp.name}: {e}")
            fail += 1

    return ok, fail


def main():
    import argparse
    parser = argparse.ArgumentParser(description="步骤1：时间窗截取")
    parser.add_argument("--start", type=float, default=DEFAULT_START,
                        help=f"截取起始时间（秒），默认 {DEFAULT_START}")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help=f"截取时长（秒），默认 {DEFAULT_DURATION}")
    parser.add_argument("--input", type=str, default=None,
                        help="只处理单个输入目录（覆盖默认列表）")
    parser.add_argument("--output", type=str, default=None,
                        help="单个输出目录（需配合 --input 使用）")
    args = parser.parse_args()

    duration = args.duration
    start = args.start

    # 构建 (input, output) 对
    if args.input:
        out = args.output if args.output else default_output_folder(args.input, duration)
        pairs = [(args.input, out)]
    else:
        pairs = [(i, default_output_folder(i, duration)) for i in DEFAULT_INPUT_FOLDERS]

    # 检查输入路径
    missing = [i for i, o in pairs if not Path(i).exists()]
    if missing:
        print("以下输入路径不存在：")
        for p in missing:
            print(f"  - {Path(p).resolve()}")
        sys.exit(1)

    # 跑
    total_ok = total_fail = 0
    for in_dir, out_dir in pairs:
        ok, fail = process_dataset(in_dir, out_dir, start, duration)
        total_ok += ok
        total_fail += fail

    print(f"\n完成：成功 {total_ok}，失败 {total_fail}")
    if total_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()