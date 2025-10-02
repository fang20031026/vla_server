#!/usr/bin/env python3

import argparse
import logging
import shutil
import json
from pathlib import Path
from typing import Iterable


def configure_logger(verbosity: int) -> logging.Logger:
    logger = logging.getLogger("xdof_v1_to_v2_batch")
    logger.setLevel(logging.DEBUG if verbosity > 0 else logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if verbosity > 0 else logging.INFO)
    formatter = logging.Formatter("%(asctime)s - [%(levelname)s] - %(message)s")
    handler.setFormatter(formatter)
    if not logger.handlers:
        logger.addHandler(handler)
    return logger


def discover_subdatasets(
    root_dir: Path,
    include_files: bool = False,
) -> list[Path]:
    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"root_dir 不存在或不是目录: {root_dir}")

    children: Iterable[Path] = root_dir.iterdir()
    subdatasets: list[Path] = []
    for child in sorted(children):
        if child.is_dir():
            subdatasets.append(child)
        elif include_files and child.is_file():
            subdatasets.append(child)
    return subdatasets


def _preview_parquet(parquet_path: Path, logger: logging.Logger, max_rows: int = 3) -> None:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        logger.info(f"schema: {table.schema}")
        logger.info(f"{parquet_path.name} 帧数(长度): {table.num_rows}")
        df = table.to_pandas()
        logger.info(f"前 {max_rows} 行:\n{df.head(max_rows)}")
    except Exception as e:
        logger.warning(f"pyarrow 读取失败，尝试 pandas: {e}")
        try:
            import pandas as pd
            df = pd.read_parquet(parquet_path)
            logger.info(f"列: {list(df.columns)}")
            logger.info(f"前 {max_rows} 行:\n{df.head(max_rows)}")
        except Exception as e2:
            logger.error(f"pandas 读取失败: {e2}")


def _remove_prompt_column_from_parquet(parquet_path: Path, logger: logging.Logger, dry_run: bool) -> bool:
    """移除 parquet 中名为 'prompt' 的列；返回是否发生修改。"""
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        if 'prompt' not in table.column_names:
            return False
        if dry_run:
            logger.info(f"dry-run: 将从 {parquet_path.name} 中移除列 'prompt'")
            return True
        idx = table.schema.get_field_index('prompt')
        if idx == -1:
            return False
        new_table = table.remove_column(idx)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"移除 prompt 失败: {parquet_path} -> {e}")
        return False


def _expand_vec14_to_vec25(vec: list | None) -> list | None:
    if vec is None:
        return None
    # Ensure plain python list
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    else:
        vec = list(vec)
    if len(vec) == 25:
        return vec
    if len(vec) != 14:
        return vec
    out = [0.0] * 25
    # 0..6: chassis(3) + torso(4) paddings already 0.0
    # 7..12: left_arm 6
    out[7:13] = vec[0:6]
    # 13: left_arm_state_6 padding 0.0
    # 14: left_gripper
    out[14] = vec[6]
    # 15..20: right_arm 6
    out[15:21] = vec[7:13]
    # 21: right_arm_state_6 padding 0.0
    # 22: right_gripper
    out[22] = vec[13]
    # 23..24: head paddings already 0.0
    return out


def _expand_joint_columns_in_parquet(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
    columns: list[str] | None = None,
) -> bool:
    """将 joints 列由 14 维扩展为 25 维（按零填充位置）。返回是否发生修改。"""
    if columns is None:
        columns = [
            "joints_dict.joints_position_state",
            "joints_dict.joints_position_command",
        ]
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        changed = False
        new_columns = []
        for name in table.column_names:
            if name in columns:
                col = table[name]
                pylist = col.to_pylist()
                new_pylist = []
                any_row_changed = False
                for row in pylist:
                    new_row = _expand_vec14_to_vec25(row)
                    if new_row is not row and new_row != row:
                        any_row_changed = True
                    new_pylist.append(new_row)
                if any_row_changed:
                    changed = True
                    arr = pa.array(new_pylist, type=pa.list_(pa.float64()))
                    new_columns.append(arr)
                else:
                    new_columns.append(col)
            else:
                new_columns.append(table[name])
        if changed:
            if dry_run:
                logger.info(f"dry-run: 将在 {parquet_path.name} 中扩展 joints 列为 25 维")
                return True
            new_table = pa.table(new_columns, names=table.column_names)
            tmp_path = parquet_path.with_suffix('.parquet.tmp')
            pq.write_table(new_table, tmp_path)
            tmp_path.replace(parquet_path)
        return changed
    except Exception as e:
        logger.exception(f"扩展 joints 列失败: {parquet_path} -> {e}")
        return False


def _expand_vec20_to_vec34_cartesian(vec: list | None) -> list | None:
    if vec is None:
        return None
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    else:
        vec = list(vec)
    if len(vec) == 34:
        return vec
    if len(vec) != 20:
        return vec
    # padding 9 + original 20 + padding 5
    return [0.0] * 9 + vec + [0.0] * 5


def _pad_cartesian_columns_in_parquet(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
    columns: list[str] | None = None,
) -> bool:
    if columns is None:
        columns = [
            "cartesian_so3_dict.cartesian_pose_state",
            "cartesian_so3_dict.cartesian_pose_command",
        ]
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        changed = False
        new_columns = []
        for name in table.column_names:
            if name in columns:
                col = table[name]
                pylist = col.to_pylist()
                new_pylist = []
                any_row_changed = False
                for row in pylist:
                    new_row = _expand_vec20_to_vec34_cartesian(row)
                    if new_row is not row and new_row != row:
                        any_row_changed = True
                    new_pylist.append(new_row)
                if any_row_changed:
                    changed = True
                    arr = pa.array(new_pylist, type=pa.list_(pa.float64()))
                    new_columns.append(arr)
                else:
                    new_columns.append(col)
            else:
                new_columns.append(table[name])
        if changed:
            if dry_run:
                logger.info(f"dry-run: 将在 {parquet_path.name} 中将 cartesian 列 padding 到 34 维")
                return True
            new_table = pa.table(new_columns, names=table.column_names)
            tmp_path = parquet_path.with_suffix('.parquet.tmp')
            pq.write_table(new_table, tmp_path)
            tmp_path.replace(parquet_path)
        return changed
    except Exception as e:
        logger.exception(f"padding cartesian 列失败: {parquet_path} -> {e}")
        return False

def _print_joint_columns(parquet_path: Path, logger: logging.Logger, max_rows: int = 3) -> None:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        for col_name in [
            "joints_dict.joints_position_state",
            "joints_dict.joints_position_command",
        ]:
            if col_name in table.column_names:
                pylist = table[col_name].to_pylist()
                head = pylist[:max_rows]
                shapes = [len(row) if row is not None else None for row in head]
                logger.info(
                    f"{parquet_path.name} 列 {col_name} 前{max_rows}行长度: {shapes}"
                )
                logger.info(
                    f"{parquet_path.name} 列 {col_name} 前{max_rows}行数据: {head}"
                )
            else:
                logger.info(f"{parquet_path.name} 缺少列 {col_name}")
    except Exception as e:
        logger.exception(f"打印 joints 列失败: {parquet_path} -> {e}")


def _print_cartesian_columns(parquet_path: Path, logger: logging.Logger, max_rows: int = 3) -> None:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        for col_name in [
            "cartesian_so3_dict.cartesian_pose_state",
            "cartesian_so3_dict.cartesian_pose_command",
        ]:
            if col_name in table.column_names:
                pylist = table[col_name].to_pylist()
                head = pylist[:max_rows]
                shapes = [len(row) if row is not None else None for row in head]
                logger.info(
                    f"{parquet_path.name} 列 {col_name} 前{max_rows}行长度: {shapes}"
                )
                logger.info(
                    f"{parquet_path.name} 列 {col_name} 前{max_rows}行数据: {head}"
                )
            else:
                logger.info(f"{parquet_path.name} 缺少列 {col_name}")
    except Exception as e:
        logger.exception(f"打印 cartesian 列失败: {parquet_path} -> {e}")


def _sync_grippers_from_cartesian(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
) -> bool:
    """
    将 joints 的抓取器值用 cartesian 中对应抓取器值替换：
    - joints_state[14] = cart_state[18], joints_state[22] = cart_state[28]
    - joints_cmd[14]   = cart_cmd[18],   joints_cmd[22]   = cart_cmd[28]
    假设已完成 joints(25) 与 cartesian(34) 的扩展/填充。
    返回是否发生修改。
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)

        js_key = "joints_dict.joints_position_state"
        jc_key = "joints_dict.joints_position_command"
        cs_key = "cartesian_so3_dict.cartesian_pose_state"
        cc_key = "cartesian_so3_dict.cartesian_pose_command"

        required = [js_key, jc_key, cs_key, cc_key]
        if not all(k in table.column_names for k in required):
            return False

        js = table[js_key].to_pylist()
        jc = table[jc_key].to_pylist()
        cs = table[cs_key].to_pylist()
        cc = table[cc_key].to_pylist()

        changed = False
        new_js = []
        new_jc = []
        for vec_js, vec_jc, vec_cs, vec_cc in zip(js, jc, cs, cc):
            # 默认直接复用原引用，若变更再复制
            out_js = vec_js
            out_jc = vec_jc
            # 保护性检查
            if (
                isinstance(vec_js, list) and len(vec_js) == 25 and
                isinstance(vec_cs, list) and len(vec_cs) == 34
            ):
                # 左抓: joints[14] <- cart[18]; 右抓: joints[22] <- cart[28]
                val_l = vec_cs[18]
                val_r = vec_cs[28]
                if vec_js[14] != val_l or vec_js[22] != val_r:
                    out_js = list(vec_js)
                    out_js[14] = val_l
                    out_js[22] = val_r
                    changed = True
            if (
                isinstance(vec_jc, list) and len(vec_jc) == 25 and
                isinstance(vec_cc, list) and len(vec_cc) == 34
            ):
                val_l = vec_cc[18]
                val_r = vec_cc[28]
                if vec_jc[14] != val_l or vec_jc[22] != val_r:
                    out_jc = list(vec_jc)
                    out_jc[14] = val_l
                    out_jc[22] = val_r
                    changed = True
            new_js.append(out_js)
            new_jc.append(out_jc)

        if not changed:
            return False
        if dry_run:
            logger.info(f"dry-run: 将在 {parquet_path.name} 中用 cartesian 抓取器覆盖 joints 抓取器")
            return True

        cols = []
        for name in table.column_names:
            if name == js_key:
                cols.append(pa.array(new_js, type=pa.list_(pa.float64())))
            elif name == jc_key:
                cols.append(pa.array(new_jc, type=pa.list_(pa.float64())))
            else:
                cols.append(table[name])
        new_table = pa.table(cols, names=table.column_names)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"同步抓取器失败: {parquet_path} -> {e}")
        return False

def _expand_task_index_to_two(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
) -> bool:
    """
    将 task_index 由标量或长度1的列表，转换为长度2的列表 [v, v]。
    如果已是长度2则跳过。
    返回是否发生修改。
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        col_name = "task_index"
        if col_name not in table.column_names:
            return False
        col = table[col_name]
        pylist = col.to_pylist()
        new_pylist = []
        changed = False
        for v in pylist:
            if isinstance(v, list):
                if len(v) == 2:
                    new_pylist.append(v)
                elif len(v) == 1:
                    new_pylist.append([v[0], v[0]])
                    changed = True
                else:
                    # 意外长度，保留不变
                    new_pylist.append(v)
            else:
                # 标量 -> [v, v]
                new_pylist.append([v, v])
                changed = True
        if not changed:
            return False
        if dry_run:
            logger.info(f"dry-run: 将在 {parquet_path.name} 中将 task_index 扩展为长度2")
            return True
        new_arr = pa.array(new_pylist, type=pa.list_(pa.int64()))
        cols = []
        for name in table.column_names:
            if name == col_name:
                cols.append(new_arr)
            else:
                cols.append(table[name])
        new_table = pa.table(cols, names=table.column_names)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"扩展 task_index 失败: {parquet_path} -> {e}")
        return False


def _add_sub_task_index(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
) -> bool:
    """
    新增/更新 sub_task_index 列：长度为2的 int64 列表，
    [frame_index, (episode_length - 1 - frame_index)].
    frame_index 优先取列 'frame_index'，否则退化到 'index' 或按行号。
    返回是否发生修改。
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)

        n = table.num_rows
        # 选择参考索引列
        base_col_name = None
        if 'frame_index' in table.column_names:
            base_col_name = 'frame_index'
        elif 'index' in table.column_names:
            base_col_name = 'index'

        def _extract_scalar(v):
            if isinstance(v, list):
                return int(v[0]) if v else 0
            try:
                return int(v)
            except Exception:
                return 0

        if base_col_name is not None:
            base_vals = [
                _extract_scalar(v) for v in table[base_col_name].to_pylist()
            ]
        else:
            base_vals = list(range(n))

        computed = [[fi, (n - 1 - fi)] for fi in base_vals]

        existing = None
        if 'sub_task_index' in table.column_names:
            existing = table['sub_task_index'].to_pylist()

        if existing == computed:
            return False

        if dry_run:
            logger.info(f"dry-run: 将在 {parquet_path.name} 中新增/更新 sub_task_index 列")
            return True

        new_arr = pa.array(computed, type=pa.list_(pa.int64()))
        cols = []
        names = []
        replaced = False
        for name in table.column_names:
            if name == 'sub_task_index':
                cols.append(new_arr)
                names.append(name)
                replaced = True
            else:
                cols.append(table[name])
                names.append(name)
        if not replaced:
            cols.append(new_arr)
            names.append('sub_task_index')
        new_table = pa.table(cols, names=names)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"新增/更新 sub_task_index 失败: {parquet_path} -> {e}")
        return False

def _print_columns_at_index(parquet_path: Path, index: int, logger: logging.Logger) -> None:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        cols = [
            "joints_dict.joints_position_state",
            "joints_dict.joints_position_command",
            "cartesian_so3_dict.cartesian_pose_state",
            "cartesian_so3_dict.cartesian_pose_command",
            "task_index",
            "index",
            "frame_index",
            "sub_task_index",
        ]
        for col in cols:
            if col in table.column_names:
                data = table[col].to_pylist()
                if 0 <= index < len(data):
                    logger.info(f"{parquet_path.name} {col}[{index}]: {data[index]}")
                else:
                    logger.info(f"{parquet_path.name} {col}[{index}] 超出范围 (0..{len(data)-1})")
            else:
                logger.info(f"{parquet_path.name} 缺少列 {col}")
    except Exception as e:
        logger.exception(f"按索引打印列失败: {parquet_path} -> {e}")

def convert_one_subdataset(sub_path: Path, dry_run: bool, logger: logging.Logger, inspect_index: int | None = None) -> None:
    logger.info(f"****************开始处理子数据集: {sub_path}****************")
    if dry_run:
        logger.info(f"dry-run: 预览模式 -> {sub_path}")

    # 这里后续将接入实际的 v1 -> v2 转换逻辑。
    # 目前作为占位：仅做存在性与基本结构打印，确保批处理框架可用。
    if sub_path.is_dir():
        # 若不存在 lerobot_so3_data_30hz，则创建并移动子目录下所有内容进去
        target_dir = sub_path / "lerobot_so3_data_30hz"
        if not target_dir.exists():
            logger.info("未发现 lerobot_so3_data_30hz，正在创建并迁移内容...")
            if not dry_run:
                target_dir.mkdir(parents=True, exist_ok=True)
                moved = 0
                for child in sorted(sub_path.iterdir()):
                    if child.name == target_dir.name:
                        continue
                    try:
                        shutil.move(str(child), str(target_dir / child.name))
                        moved += 1
                    except Exception as move_exc:
                        logger.exception(f"移动失败: {child} -> {target_dir / child.name}: {move_exc}")
                logger.info(f"已迁移 {moved} 个条目至 {target_dir}")
            else:
                logger.info("dry-run: 将创建 lerobot_so3_data_30hz 并移动所有顶层文件/文件夹")
        else:
            logger.info("已存在 lerobot_so3_data_30hz，跳过创建与迁移")
        
        # 规范化 episodes.jsonl：删除 episode_chunk，增加 objects=null（若缺失），并确保 objects 在 length 之前
        meta_dir = target_dir / "meta"
        episodes_path = meta_dir / "episodes.jsonl"
        if episodes_path.exists():
            try:
                changed = False
                new_lines: list[str] = []
                with episodes_path.open("r", encoding="utf-8") as rf:
                    for raw in rf:
                        line = raw.rstrip("\n")
                        if not line.strip():
                            new_lines.append(raw)
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            new_lines.append(raw)
                            continue
                        # 移除 episode_chunk
                        if "episode_chunk" in obj:
                            del obj["episode_chunk"]
                            changed = True
                        # 确保 objects 存在
                        if "objects" not in obj:
                            obj["objects"] = None
                            changed = True
                        # 重新组织键顺序，确保 objects 在 length 之前
                        original_keys = list(obj.keys())
                        reordered: dict = {}
                        if "episode_index" in obj:
                            reordered["episode_index"] = obj["episode_index"]
                        if "tasks" in obj:
                            reordered["tasks"] = obj["tasks"]
                        reordered["objects"] = obj.get("objects", None)
                        if "length" in obj:
                            reordered["length"] = obj["length"]
                        # 追加其他键
                        for k, v in obj.items():
                            if k not in reordered and k not in ("episode_chunk",):
                                reordered[k] = v
                        # 如果键顺序不同，也视为需要写回
                        if list(reordered.keys()) != original_keys:
                            changed = True
                        new_lines.append(json.dumps(reordered, ensure_ascii=False) + "\n")
                if changed:
                    if dry_run:
                        logger.info(f"dry-run: 将规范化 {episodes_path}")
                    else:
                        tmp_path = episodes_path.with_suffix(".jsonl.tmp")
                        with tmp_path.open("w", encoding="utf-8") as wf:
                            wf.writelines(new_lines)
                        tmp_path.replace(episodes_path)
                        logger.info(f"已规范化文件: {episodes_path}")
                else:
                    logger.info("episodes.jsonl 已符合目标格式，跳过")
            except Exception as e:
                logger.exception(f"规范化 episodes.jsonl 失败: {episodes_path} -> {e}")
        else:
            logger.warning(f"未找到 episodes.jsonl，跳过: {episodes_path}")
        
        # 规范化 info.json：按示例的顶层键顺序重排，并以4空格缩进写回
        info_path = meta_dir / "info.json"
        if info_path.exists():
            try:
                with info_path.open("r", encoding="utf-8") as rf:
                    info_obj = json.load(rf)
                # 强制设置 robot_type 为 ARX R5
                current_robot_type = info_obj.get("robot_type")
                if current_robot_type != "ARX R5":
                    if dry_run:
                        logger.info(f"dry-run: 将 robot_type 从 {current_robot_type!r} 设置为 'ARX R5'")
                    else:
                        info_obj["robot_type"] = "ARX R5"
                # 从 features 中移除 prompt；并调整 joints 字段的 shape 与 names
                feats = info_obj.get("features")
                if isinstance(feats, dict):
                    if "prompt" in feats:
                        if dry_run:
                            logger.info("dry-run: 将从 features 中移除 'prompt'")
                        else:
                            feats.pop("prompt", None)

                    # joints_position_state -> shape: [25], names: 指定列表
                    state_key = "joints_dict.joints_position_state"
                    if state_key in feats and isinstance(feats[state_key], dict):
                        new_state_names = [
                            "chassis_padding_0",
                            "chassis_padding_1",
                            "chassis_padding_2",
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "left_arm_state_0",
                            "left_arm_state_1",
                            "left_arm_state_2",
                            "left_arm_state_3",
                            "left_arm_state_4",
                            "left_arm_state_5",
                            "left_arm_padding_6",
                            "left_gripper_state_0",
                            "right_arm_state_0",
                            "right_arm_state_1",
                            "right_arm_state_2",
                            "right_arm_state_3",
                            "right_arm_state_4",
                            "right_arm_state_5",
                            "right_arm_padding_6",
                            "right_gripper_state_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['joints_dict.joints_position_state'] 的 shape->[25], names 为指定列表")
                        else:
                            feats[state_key]["dtype"] = "float64"
                            feats[state_key]["shape"] = [25]
                            feats[state_key]["names"] = new_state_names

                    # joints_position_command -> shape: [25], names: 指定列表
                    cmd_key = "joints_dict.joints_position_command"
                    if cmd_key in feats and isinstance(feats[cmd_key], dict):
                        new_cmd_names = [
                            "chassis_padding_0",
                            "chassis_padding_1",
                            "chassis_padding_2",
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "left_arm_action_0",
                            "left_arm_action_1",
                            "left_arm_action_2",
                            "left_arm_action_3",
                            "left_arm_action_4",
                            "left_arm_action_5",
                            "left_arm_padding_6",
                            "left_gripper_action_0",
                            "right_arm_action_0",
                            "right_arm_action_1",
                            "right_arm_action_2",
                            "right_arm_action_3",
                            "right_arm_action_4",
                            "right_arm_action_5",
                            "right_arm_padding_6",
                            "right_gripper_action_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['joints_dict.joints_position_command'] 的 shape->[25], names 为指定列表")
                        else:
                            feats[cmd_key]["dtype"] = "float64"
                            feats[cmd_key]["shape"] = [25]
                            feats[cmd_key]["names"] = new_cmd_names

                    # cartesian_so3_dict.cartesian_pose_state -> shape: [34], names: 指定列表
                    cart_state_key = "cartesian_so3_dict.cartesian_pose_state"
                    if cart_state_key in feats and isinstance(feats[cart_state_key], dict):
                        new_cart_state_names = [
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "torso_padding_4",
                            "torso_padding_5",
                            "torso_padding_6",
                            "torso_padding_7",
                            "torso_padding_8",
                            "left_arm_state_0",
                            "left_arm_state_1",
                            "left_arm_state_2",
                            "left_arm_state_3",
                            "left_arm_state_4",
                            "left_arm_state_5",
                            "left_arm_state_6",
                            "left_arm_state_7",
                            "left_arm_state_8",
                            "left_gripper_state_0",
                            "right_arm_state_0",
                            "right_arm_state_1",
                            "right_arm_state_2",
                            "right_arm_state_3",
                            "right_arm_state_4",
                            "right_arm_state_5",
                            "right_arm_state_6",
                            "right_arm_state_7",
                            "right_arm_state_8",
                            "right_gripper_state_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                            "chassis_padding_x",
                            "chassis_padding_y",
                            "chassis_padding_yaw",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['cartesian_so3_dict.cartesian_pose_state'] 的 shape->[34], names 为指定列表")
                        else:
                            feats[cart_state_key]["dtype"] = "float64"
                            feats[cart_state_key]["shape"] = [34]
                            feats[cart_state_key]["names"] = new_cart_state_names

                    # cartesian_so3_dict.cartesian_pose_command -> shape: [34], names: 指定列表
                    cart_cmd_key = "cartesian_so3_dict.cartesian_pose_command"
                    if cart_cmd_key in feats and isinstance(feats[cart_cmd_key], dict):
                        new_cart_cmd_names = [
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "torso_padding_4",
                            "torso_padding_5",
                            "torso_padding_6",
                            "torso_padding_7",
                            "torso_padding_8",
                            "left_arm_action_0",
                            "left_arm_action_1",
                            "left_arm_action_2",
                            "left_arm_action_3",
                            "left_arm_action_4",
                            "left_arm_action_5",
                            "left_arm_action_6",
                            "left_arm_action_7",
                            "left_arm_action_8",
                            "left_gripper_action_0",
                            "right_arm_action_0",
                            "right_arm_action_1",
                            "right_arm_action_2",
                            "right_arm_action_3",
                            "right_arm_action_4",
                            "right_arm_action_5",
                            "right_arm_action_6",
                            "right_arm_action_7",
                            "right_arm_action_8",
                            "right_gripper_action_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                            "chassis_padding_x",
                            "chassis_padding_y",
                            "chassis_padding_yaw",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['cartesian_so3_dict.cartesian_pose_command'] 的 shape->[34], names 为指定列表")
                        else:
                            feats[cart_cmd_key]["dtype"] = "float64"
                            feats[cart_cmd_key]["shape"] = [34]
                            feats[cart_cmd_key]["names"] = new_cart_cmd_names

                    # task_index -> shape: [2], names: [coarse_instruction, fine_instruction]
                    task_key = "task_index"
                    if task_key in feats and isinstance(feats[task_key], dict):
                        if dry_run:
                            logger.info("dry-run: 将更新 features['task_index'] 的 shape->[2], names=['coarse_instruction','fine_instruction']")
                        else:
                            feats[task_key]["dtype"] = "int64"
                            feats[task_key]["shape"] = [2]
                            feats[task_key]["names"] = [
                                "coarse_instruction",
                                "fine_instruction",
                            ]
                    else:
                        if dry_run:
                            logger.info("dry-run: 将新增 features['task_index'] 并设置 shape->[2], names 指定")
                        else:
                            feats[task_key] = {
                                "dtype": "int64",
                                "shape": [2],
                                "names": [
                                    "coarse_instruction",
                                    "fine_instruction",
                                ],
                            }

                    # 新增/更新 sub_task_index -> shape: [2], names: [sub_task_start, sub_task_end]
                    sub_task_key = "sub_task_index"
                    if sub_task_key in feats and isinstance(feats[sub_task_key], dict):
                        if dry_run:
                            logger.info("dry-run: 将更新 features['sub_task_index'] 的 shape->[2], names=['sub_task_start','sub_task_end']")
                        else:
                            feats[sub_task_key]["dtype"] = "int64"
                            feats[sub_task_key]["shape"] = [2]
                            feats[sub_task_key]["names"] = [
                                "sub_task_start",
                                "sub_task_end",
                            ]
                    else:
                        if dry_run:
                            logger.info("dry-run: 将新增 features['sub_task_index'] 并设置 shape->[2], names 指定")
                        else:
                            feats[sub_task_key] = {
                                "dtype": "int64",
                                "shape": [2],
                                "names": [
                                    "sub_task_start",
                                    "sub_task_end",
                                ],
                            }
                desired_order = [
                    "codebase_version",
                    "robot_type",
                    "total_episodes",
                    "total_frames",
                    "total_tasks",
                    "total_videos",
                    "total_chunks",
                    "chunks_size",
                    "fps",
                    "splits",
                    "data_path",
                    "video_path",
                    "features",
                ]
                ordered = {}
                for k in desired_order:
                    if k in info_obj:
                        ordered[k] = info_obj[k]
                for k, v in info_obj.items():
                    if k not in ordered:
                        ordered[k] = v
                # 仅当顺序或结构不同才写回
                need_write = list(info_obj.keys()) != list(ordered.keys())
                if need_write:
                    if dry_run:
                        logger.info(f"dry-run: 将按4空格缩进与目标顺序写回 {info_path}")
                    else:
                        with info_path.open("w", encoding="utf-8") as wf:
                            json.dump(ordered, wf, ensure_ascii=False, indent=4)
                        logger.info(f"已规范化文件: {info_path}")
                else:
                    # 即使顺序一致，也确保缩进为4空格（可能之前是紧凑或其它缩进）
                    if dry_run:
                        logger.info(f"dry-run: 将统一缩进为4空格 -> {info_path}")
                    else:
                        with info_path.open("w", encoding="utf-8") as wf:
                            json.dump(ordered, wf, ensure_ascii=False, indent=4)
                        logger.info(f"已统一缩进: {info_path}")
            except Exception as e:
                logger.exception(f"规范化 info.json 失败: {info_path} -> {e}")
        else:
            logger.warning(f"未找到 info.json，跳过: {info_path}")

        # 预览每个 chunk 下的 episode_000000.parquet
        data_dir = target_dir / "data"
        if data_dir.exists():
            for chunk_dir in sorted(data_dir.glob("chunk-*")):
                if not chunk_dir.is_dir():
                    continue
                if chunk_dir.name == "chunk-000":
                    ep0 = chunk_dir / "episode_000000.parquet"
                    if not ep0.exists():
                        logger.warning(f"未找到 {ep0}，跳过该 chunk")
                        continue
                    try:
                        logger.info(f"预览 {ep0}")
                        _preview_parquet(ep0, logger, max_rows=3)
                    except Exception as e:
                        logger.exception(f"读取预览失败: {ep0} -> {e}")
                    # 按需移除 prompt 列
                    removed = _remove_prompt_column_from_parquet(ep0, logger, dry_run=dry_run)
                    if removed and not dry_run:
                        logger.info(f"已从 {ep0.name} 移除 'prompt'")
                    # 扩展 joints 列为 25 维
                    expanded = _expand_joint_columns_in_parquet(ep0, logger, dry_run=dry_run)
                    if expanded and not dry_run:
                        logger.info(f"已扩展 joints 列到 25 维: {ep0.name}")
                    # padding cartesian 列为 34 维
                    padded = _pad_cartesian_columns_in_parquet(ep0, logger, dry_run=dry_run)
                    if padded and not dry_run:
                        logger.info(f"已 padding cartesian 列到 34 维: {ep0.name}")
                    # 同步抓取器值（joints <- cartesian）
                    synced = _sync_grippers_from_cartesian(ep0, logger, dry_run=dry_run)
                    if synced and not dry_run:
                        logger.info(f"已用 cartesian 抓取器覆盖 joints 抓取器: {ep0.name}")
                    # 扩展 task_index 列为 2 维
                    expanded = _expand_task_index_to_two(ep0, logger, dry_run=dry_run)
                    if expanded and not dry_run:
                        logger.info(f"已扩展 task_index 列为 2 维: {ep0.name}")
                    # 新增 sub_task_index 列
                    added = _add_sub_task_index(ep0, logger, dry_run=dry_run)
                    if added and not dry_run:
                        logger.info(f"已新增 sub_task_index 列: {ep0.name}")
                    # 打印修改后的 state 与 command
                    if not dry_run:
                        # _print_joint_columns(ep0, logger, max_rows=100)
                        # _print_cartesian_columns(ep0, logger, max_rows=100)
                        if inspect_index is not None:
                            _print_columns_at_index(ep0, inspect_index, logger)

            # 对该数据集下所有 episode_*.parquet 执行移除 'prompt'
            total_files = 0
            changed_files = 0
            for ep_path in sorted(data_dir.glob("chunk-*/episode_*.parquet")):
                total_files += 1
                changed = False
                if _remove_prompt_column_from_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _expand_joint_columns_in_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _pad_cartesian_columns_in_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _sync_grippers_from_cartesian(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _expand_task_index_to_two(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _add_sub_task_index(ep_path, logger, dry_run=dry_run):
                    changed = True
                if changed:
                    changed_files += 1
            logger.info(f"'prompt' 列处理完成：{changed_files}/{total_files} 个文件需要修改")
        else:
            logger.warning(f"未找到数据目录: {data_dir}")

        expected_meta = sub_path / "meta_data"
        expected_data = sub_path / "data"
        if expected_meta.exists() or expected_data.exists():
            logger.info("检测到可能的旧版 LeRobot 数据目录结构(meta_data/ 与 data/)")
        else:
            logger.info("未检测到标准旧版结构，后续将按自定义适配处理")
    else:
        logger.info("当前子项为文件，将在后续版本支持文件级数据集")

    # 占位：标记处理完成
    logger.info(f"完成子数据集处理: {sub_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "批量遍历 xdof 旧版 LeRobot 数据集的子数据集，并为 v1->v2 转换做准备。"
        )
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("/home/xavierzeng/workspace/data/xdof/xdof_lerobot_fix"),
        help="包含多个子数据集的根目录（默认即为 xdof 路径）",
    )
    parser.add_argument(
        "--include-files",
        action="store_true",
        help="将根目录下的文件也视为子数据集（默认仅目录）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览将被处理的子数据集，不执行具体转换",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="增加日志详细程度（可叠加，例如 -vv）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="调试模式：仅处理第一个子数据集",
    )
    parser.add_argument(
        "--inspect-index",
        type=int,
        default=None,
        help="在预览示例文件中打印该帧索引的 joints/cartesian 值",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logger(args.verbose)

    logger.info(f"根目录: {args.root_dir}")
    subdatasets = discover_subdatasets(args.root_dir, include_files=args.include_files)
    if not subdatasets:
        logger.warning("未发现任何子数据集")
        return

    logger.info(f"发现 {len(subdatasets)} 个子数据集")
    if args.debug and subdatasets:
        logger.info(f"debug 模式：仅处理第一个子数据集 -> {subdatasets[0].name}")
        subdatasets = subdatasets[:1]
    for idx, sub_path in enumerate(subdatasets, start=1):
        logger.info(f"[{idx}/{len(subdatasets)}] -> {sub_path.name}")
        try:
            convert_one_subdataset(sub_path=sub_path, dry_run=args.dry_run, logger=logger, inspect_index=args.inspect_index)
        except Exception as exc:
            logger.exception(f"处理子数据集失败: {sub_path} -> {exc}")


if __name__ == "__main__":
    main()


