"""Split a LeRobot dataset into multiple smaller datasets by episode index."""

import argparse
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from src.utils.logging import setup_logging


@dataclass(frozen=True)
class EpisodeJob:
    old_episode_index: int
    new_episode_index: int
    new_global_start_index: int
    expected_length: int | None


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _video_path_patterns(info: dict[str, Any]) -> list[tuple[str, str]]:
    patterns: list[tuple[str, str]] = []
    video_path = info.get("video_path")
    if isinstance(video_path, str) and video_path:
        patterns.append(("video_path", video_path))
    for key, value in info.items():
        if key.startswith("video_") and key.endswith("_path") and isinstance(value, str) and value:
            patterns.append((key, value))
    return patterns


def _get_video_keys(info: dict[str, Any]) -> list[str]:
    features = info.get("features", {})
    if not isinstance(features, dict):
        return []
    video_keys: list[str] = []
    for key, ft in features.items():
        if not isinstance(ft, dict):
            continue
        if ft.get("dtype") == "video":
            video_keys.append(key)
    return video_keys


def _replace_column(table: pa.Table, name: str, values: Any) -> pa.Table:
    if name not in table.column_names:
        raise KeyError(f"列不存在: {name}")
    col_idx = table.column_names.index(name)
    col_type = table.schema.field(name).type
    return table.set_column(col_idx, name, pa.array(values, type=col_type))


def _parse_split_points(split_episode_ids: list[int], total_episodes: int) -> list[int]:
    if total_episodes <= 0:
        raise ValueError("total_episodes 必须 > 0")
    cleaned = sorted(set(int(x) for x in split_episode_ids))
    if len(cleaned) != len(split_episode_ids):
        raise ValueError(f"split_episode_ids 包含重复值: {split_episode_ids}")
    if any(x <= 0 for x in cleaned):
        raise ValueError("拆分点必须 > 0（拆分点作为下一个文件的第一个 episode）")
    if any(x >= total_episodes for x in cleaned):
        raise ValueError(f"拆分点必须 < total_episodes({total_episodes})，得到: {cleaned}")
    return cleaned


def split_lerobot_dataset(
    input_dir: Path,
    output_root_dir: Path,
    split_episode_ids: list[int],
    chunk_size: int | None,
    max_workers: int,
    output_name_prefix: str | None,
    repo_id: str | None = None,
) -> list[Path]:
    input_dir = input_dir.resolve()
    output_root_dir = output_root_dir.resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    if not (input_dir / "meta" / "info.json").exists():
        raise FileNotFoundError(f"未找到 meta/info.json: {input_dir / 'meta' / 'info.json'}")
    if not (input_dir / "meta" / "tasks.jsonl").exists():
        raise FileNotFoundError(f"未找到 meta/tasks.jsonl: {input_dir / 'meta' / 'tasks.jsonl'}")
    if not (input_dir / "meta" / "episodes.jsonl").exists():
        raise FileNotFoundError(f"未找到 meta/episodes.jsonl: {input_dir / 'meta' / 'episodes.jsonl'}")

    info_in = _read_json(input_dir / "meta" / "info.json")
    episodes_in = _read_jsonl(input_dir / "meta" / "episodes.jsonl")
    total_episodes = len(episodes_in)
    if isinstance(info_in.get("total_episodes"), int) and info_in["total_episodes"] != total_episodes:
        logging.warning(
            f"info.json total_episodes={info_in['total_episodes']} 与 episodes.jsonl 条数={total_episodes} 不一致，使用后者。"
        )

    split_points = _parse_split_points(split_episode_ids, total_episodes=total_episodes)
    boundaries = [0] + split_points + [total_episodes]
    segments = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    out_chunk_size = int(chunk_size) if chunk_size is not None else int(info_in.get("chunks_size", 1000))
    if out_chunk_size <= 0:
        raise ValueError(f"chunk_size 必须 > 0，得到: {out_chunk_size}")

    output_name_prefix = (output_name_prefix or input_dir.name).strip()
    if not output_name_prefix:
        raise ValueError("output_name_prefix 不能为空")

    video_keys = _get_video_keys(info_in)
    video_patterns = _video_path_patterns(info_in)

    out_dirs: list[Path] = []
    for start_ep, end_ep in segments:
        seg_name = f"{output_name_prefix}_ep{start_ep:06d}-{end_ep - 1:06d}"
        # If repo_id is specified, create repo_id subdirectory under segment directory
        if repo_id:
            out_dir = output_root_dir / seg_name / repo_id
        else:
            out_dir = output_root_dir / seg_name
        if out_dir.exists():
            raise FileExistsError(f"输出目录已存在（请先删除或换名字）: {out_dir}")
        out_dirs.append(out_dir)

    for seg_idx, (start_ep, end_ep) in enumerate(segments):
        out_dir = out_dirs[seg_idx]
        logging.info(f"拆分段 {seg_idx}: episodes [{start_ep}, {end_ep}) -> {out_dir}")

        (out_dir / "data").mkdir(parents=True, exist_ok=False)
        (out_dir / "meta").mkdir(parents=True, exist_ok=False)
        if video_patterns:
            (out_dir / "videos").mkdir(parents=True, exist_ok=False)

        shutil.copy2(input_dir / "meta" / "tasks.jsonl", out_dir / "meta" / "tasks.jsonl")
        if (input_dir / "meta" / "merge_info.json").exists():
            shutil.copy2(input_dir / "meta" / "merge_info.json", out_dir / "meta" / "merge_info.json")

        info_out = deepcopy(info_in)
        info_out["chunks_size"] = out_chunk_size
        info_out["total_episodes"] = end_ep - start_ep
        info_out["total_chunks"] = int((info_out["total_episodes"] + out_chunk_size - 1) // out_chunk_size)
        info_out["splits"] = {"train": f"0:{info_out['total_episodes']}"}

        if video_patterns and video_keys:
            info_out["total_videos"] = int(info_out["total_episodes"] * len(video_keys))
        else:
            info_out["total_videos"] = 0

        data_path_fmt = info_in.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        if not isinstance(data_path_fmt, str) or not data_path_fmt:
            raise ValueError("info.json 中 data_path 非法")
        in_chunk_size = int(info_in.get("chunks_size", out_chunk_size))
        if in_chunk_size <= 0:
            raise ValueError(f"输入 info.json chunks_size 非法: {in_chunk_size}")

        segment_episodes_out: list[dict[str, Any]] = []
        jobs: list[EpisodeJob] = []
        global_index_cursor = 0
        for old_ep in range(start_ep, end_ep):
            new_ep = old_ep - start_ep
            old_chunk = int(old_ep // in_chunk_size)
            src_parquet = input_dir / data_path_fmt.format(episode_chunk=old_chunk, episode_index=old_ep)
            if not src_parquet.exists():
                raise FileNotFoundError(f"源 parquet 不存在: {src_parquet}")

            ep_len = int(pq.ParquetFile(src_parquet).metadata.num_rows)

            ep_meta = deepcopy(episodes_in[old_ep])
            meta_len = ep_meta.get("length")
            if isinstance(meta_len, int) and meta_len != ep_len:
                logging.warning(
                    f"episode_{old_ep:06d} 长度不一致: episodes.jsonl={meta_len}, parquet_metadata={ep_len}；以 parquet 为准。"
                )
            ep_meta["length"] = ep_len
            ep_meta["episode_index"] = new_ep
            ep_meta["episode_chunk"] = int(new_ep // out_chunk_size)
            segment_episodes_out.append(ep_meta)
            jobs.append(
                EpisodeJob(
                    old_episode_index=old_ep,
                    new_episode_index=new_ep,
                    new_global_start_index=global_index_cursor,
                    expected_length=ep_len,
                )
            )
            global_index_cursor += ep_len

        def process_one(job: EpisodeJob) -> int:
            old_ep = job.old_episode_index
            new_ep = job.new_episode_index
            old_chunk = int(old_ep // in_chunk_size)
            new_chunk = int(new_ep // out_chunk_size)

            src_parquet = input_dir / data_path_fmt.format(episode_chunk=old_chunk, episode_index=old_ep)
            dst_parquet = out_dir / data_path_fmt.format(episode_chunk=new_chunk, episode_index=new_ep)
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)

            if not src_parquet.exists():
                raise FileNotFoundError(f"源 parquet 不存在: {src_parquet}")

            table = pq.read_table(src_parquet)
            ep_len = int(table.num_rows)
            if ep_len != job.expected_length:
                logging.warning(
                    f"episode_{old_ep:06d} 长度不一致: parquet_metadata={job.expected_length}, parquet={ep_len}；以 parquet 为准。"
                )

            table = _replace_column(table, "episode_index", np.full(ep_len, new_ep, dtype=np.int64))
            table = _replace_column(
                table,
                "index",
                np.arange(job.new_global_start_index, job.new_global_start_index + ep_len, dtype=np.int64),
            )
            pq.write_table(table, dst_parquet)

            for _, video_path_fmt in video_patterns:
                if not isinstance(video_path_fmt, str) or not video_path_fmt:
                    continue
                for video_key in video_keys:
                    src_video = input_dir / video_path_fmt.format(
                        episode_chunk=old_chunk, video_key=video_key, episode_index=old_ep
                    )
                    if not src_video.exists():
                        continue
                    dst_video = out_dir / video_path_fmt.format(
                        episode_chunk=new_chunk, video_key=video_key, episode_index=new_ep
                    )
                    dst_video.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_video, dst_video)

            return ep_len

        total_frames = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for ep_len in tqdm(executor.map(process_one, jobs), total=len(jobs), desc=f"写入 {out_dir.name}"):
                total_frames += int(ep_len)

        info_out["total_frames"] = int(total_frames)
        _write_json(out_dir / "meta" / "info.json", info_out)
        _write_jsonl(out_dir / "meta" / "episodes.jsonl", segment_episodes_out)

        split_info = {
            "split_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_dataset": str(input_dir),
            "output_dataset": str(out_dir),
            "split_episode_ids": split_points,
            "segment": {
                "start_episode_index": start_ep,
                "end_episode_index_exclusive": end_ep,
                "num_episodes": end_ep - start_ep,
            },
        }
        _write_json(out_dir / "meta" / "split_info.json", split_info)

        logging.info(
            f"✅ 完成: {out_dir} (episodes={info_out['total_episodes']}, frames={info_out['total_frames']}, chunks={info_out['total_chunks']})"
        )

    return out_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="按 episode_index 拆分 LeRobot 数据集（拆分点作为下一个输出数据集的第一个 episode）")
    parser.add_argument("--input-dir", type=str, required=True, help="输入数据集目录（包含 meta/data/videos 的 repo_id 目录）")
    parser.add_argument("--output-root-dir", type=str, required=True, help="输出根目录（会在其下创建多个数据集目录）")
    parser.add_argument("--split-episode-ids", type=int, nargs="+", required=True, help="拆分点 episode_index 列表，例如: 100 200")
    parser.add_argument("--chunk-size", type=int, default=None, help="输出 chunks_size（默认复用输入 info.json 的 chunks_size）")
    parser.add_argument("--max-workers", type=int, default=16, help="并发线程数（parquet 读写+视频拷贝）")
    parser.add_argument("--output-name-prefix", type=str, default=None, help="输出数据集目录名前缀（默认使用 input-dir 的目录名）")
    parser.add_argument("--repo-id", type=str, default=None, help="在输出目录下创建 repo_id 子文件夹（如 lerobot_so3_data_30hz）")
    args = parser.parse_args()

    split_lerobot_dataset(
        input_dir=Path(args.input_dir),
        output_root_dir=Path(args.output_root_dir),
        split_episode_ids=list(args.split_episode_ids),
        chunk_size=args.chunk_size,
        max_workers=int(args.max_workers),
        output_name_prefix=args.output_name_prefix,
        repo_id=args.repo_id,
    )


if __name__ == "__main__":
    setup_logging(level="info")
    main()
