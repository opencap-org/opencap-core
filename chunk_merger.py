"""
Standalone, low-RAM, low-disk chunked LiDAR downloader & merger for OpenCap workers.

Designed with Python standard library + ffmpeg only so it can be shared verbatim
between `opencap-core-mono` and multicam `opencap-core`.

Optimization highlights for 1-hour+ recordings (60+ chunks):
- Streams `depth.bin`, `confidence.bin`, `imu.csv`, and `odometry.csv` directly
  from input chunk ZIPs into the output ZIP64 archive without extracting giant
  binary files to temporary disk.
- Only extracts `recording.mov` per chunk (~22 MB/min) for lossless `ffmpeg -c copy`
  concatenation, then deletes per-chunk `.mov` files before writing the output ZIP.
- Uses `ZIP_STORED` by default (since the merged archive is local scratch on the
  processing machine and immediately unpacked), cutting merge time ~25-40x vs
  re-deflating gigabytes of depth frames. Pass `compress_sidecars=True` if you
  need a compact archive for long-term storage.
- Downloads chunks in parallel (`max_workers=4`) in `download_and_merge_chunked_video`.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile


COPY_BUFFER_BYTES = 4 * 1024 * 1024  # 4 MiB streaming buffer


def _default_download_file(url, dest_path):
    with urllib.request.urlopen(url, timeout=300) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out, length=COPY_BUFFER_BYTES)


def _index_zip_members(zf):
    """
    Map canonical basename -> ZipInfo for both flat (`recording.mov`) and
    single-directory-wrapped (`chunk_0000/recording.mov`) chunk ZIPs.
    """
    members = {}
    for info in zf.infolist():
        if info.is_dir() or info.filename.startswith("__MACOSX/"):
            continue
        base = os.path.basename(info.filename)
        if base and base not in members:
            members[base] = info
    return members


def _concat_mov_files(mov_paths, dest_mov_path, work_dir):
    if len(mov_paths) == 1:
        shutil.move(mov_paths[0], dest_mov_path)
        return

    concat_list_path = os.path.join(work_dir, "concat_list.txt")
    with open(concat_list_path, "w", encoding="utf-8") as f:
        for p in mov_paths:
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat_list_path,
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        dest_mov_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg concat failed (exit {result.returncode}): {result.stderr.strip()}"
        )


def _merge_depth_metadata_from_zips(chunk_zips):
    merged = None
    timestamps = []
    source_frame_numbers = []
    total_frames = 0
    total_conf_frames = 0
    total_conf_missing = 0
    has_conf_block = False

    for zpath in chunk_zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            members = _index_zip_members(zf)
            info = members.get("depth_metadata.json")
            if info is None:
                continue
            meta = json.loads(zf.read(info).decode("utf-8"))

        if merged is None:
            merged = dict(meta)
        ts = meta.get("timestamps")
        if isinstance(ts, list):
            timestamps.extend(ts)
        sfn = meta.get("source_frame_numbers")
        if isinstance(sfn, list):
            source_frame_numbers.extend(sfn)
        fc = meta.get("frame_count")
        if isinstance(fc, int):
            total_frames += fc
        elif isinstance(ts, list):
            total_frames += len(ts)
        conf = meta.get("confidence")
        if isinstance(conf, dict):
            has_conf_block = True
            if isinstance(conf.get("frame_count"), int):
                total_conf_frames += conf["frame_count"]
            if isinstance(conf.get("missing_frame_count"), int):
                total_conf_missing += conf["missing_frame_count"]

    if merged is None:
        return None

    for chunk_only_key in ("chunk_index", "chunk_start_depth_frame", "chunk_start_rgb_frame"):
        merged.pop(chunk_only_key, None)

    if timestamps:
        merged["timestamps"] = timestamps
    if source_frame_numbers:
        merged["source_frame_numbers"] = source_frame_numbers
    merged["frame_count"] = total_frames if total_frames > 0 else len(timestamps)

    if has_conf_block and isinstance(merged.get("confidence"), dict):
        merged["confidence"] = dict(merged["confidence"])
        merged["confidence"]["frame_count"] = total_conf_frames or merged["frame_count"]
        merged["confidence"]["missing_frame_count"] = total_conf_missing

    return json.dumps(merged, indent=2).encode("utf-8")


def _stream_binary_member_into_zip(chunk_zips, member_name, out_zf, compress_type):
    has_any = False
    for zpath in chunk_zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            if member_name in _index_zip_members(zf):
                has_any = True
                break
    if not has_any:
        return

    out_info = zipfile.ZipInfo(member_name)
    out_info.compress_type = compress_type
    with out_zf.open(out_info, "w", force_zip64=True) as out_stream:
        for zpath in chunk_zips:
            with zipfile.ZipFile(zpath, "r") as zf:
                info = _index_zip_members(zf).get(member_name)
                if info is None:
                    continue
                with zf.open(info, "r") as in_stream:
                    shutil.copyfileobj(in_stream, out_stream, length=COPY_BUFFER_BYTES)


def _stream_csv_member_into_zip(chunk_zips, member_name, out_zf, compress_type):
    has_any = False
    for zpath in chunk_zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            if member_name in _index_zip_members(zf):
                has_any = True
                break
    if not has_any:
        return

    out_info = zipfile.ZipInfo(member_name)
    out_info.compress_type = compress_type
    wrote_header = False
    with out_zf.open(out_info, "w", force_zip64=True) as out_stream:
        for zpath in chunk_zips:
            with zipfile.ZipFile(zpath, "r") as zf:
                info = _index_zip_members(zf).get(member_name)
                if info is None:
                    continue
                with zf.open(info, "r") as in_stream:
                    header = in_stream.readline()
                    if not header:
                        continue
                    if not wrote_header:
                        out_stream.write(header)
                        if not header.endswith(b"\n"):
                            out_stream.write(b"\n")
                        wrote_header = True
                    last_byte = b"\n"
                    while True:
                        buf = in_stream.read(COPY_BUFFER_BYTES)
                        if not buf:
                            break
                        out_stream.write(buf)
                        last_byte = buf[-1:]
                    if last_byte != b"\n":
                        out_stream.write(b"\n")


def merge_chunk_zips(
    chunk_zip_paths,
    output_zip_path,
    work_dir=None,
    compress_sidecars=False,
):
    """
    Stream-merge an ordered list of LiDAR chunk ZIPs into a single canonical LiDAR ZIP64 archive.

    `compress_sidecars=False` (default) uses `ZIP_STORED` for instant local worker merges;
    set `compress_sidecars=True` to deflate non-.mov sidecars (level 1) for compact storage.
    """
    if not chunk_zip_paths:
        raise ValueError("chunk_zip_paths must not be empty")

    cleanup_work_dir = work_dir is None
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="opencap_chunk_merge_")

    parent_dir = os.path.dirname(os.path.abspath(output_zip_path))
    os.makedirs(parent_dir, exist_ok=True)
    fd, tmp_zip_path = tempfile.mkstemp(prefix=".merged_", suffix=".zip", dir=parent_dir)
    os.close(fd)

    sidecar_compress = zipfile.ZIP_DEFLATED if compress_sidecars else zipfile.ZIP_STORED
    compresslevel = 1 if compress_sidecars else None

    try:
        # 1. Extract ONLY recording.mov per chunk and concat losslessly via ffmpeg.
        mov_paths = []
        for idx, zpath in enumerate(chunk_zip_paths):
            with zipfile.ZipFile(zpath, "r") as zf:
                info = _index_zip_members(zf).get("recording.mov")
                if info is None:
                    continue
                mov_dest = os.path.join(work_dir, f"chunk_{idx:04d}.mov")
                with zf.open(info, "r") as src, open(mov_dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=COPY_BUFFER_BYTES)
                mov_paths.append(mov_dest)

        if not mov_paths:
            raise ValueError("No recording.mov found in any chunk archive")

        merged_mov_path = os.path.join(work_dir, "recording.mov")
        _concat_mov_files(mov_paths, merged_mov_path, work_dir)
        for p in mov_paths:
            if p != merged_mov_path and os.path.exists(p):
                os.remove(p)

        # 2. Stream everything directly into the output ZIP64 archive.
        zip_kwargs = {"allowZip64": True}
        if compresslevel is not None:
            zip_kwargs["compresslevel"] = compresslevel

        with zipfile.ZipFile(tmp_zip_path, "w", **zip_kwargs) as out_zf:
            out_zf.write(merged_mov_path, arcname="recording.mov", compress_type=zipfile.ZIP_STORED)
            os.remove(merged_mov_path)

            for bin_name in ("depth.bin", "confidence.bin"):
                _stream_binary_member_into_zip(chunk_zip_paths, bin_name, out_zf, sidecar_compress)

            merged_meta_bytes = _merge_depth_metadata_from_zips(chunk_zip_paths)
            if merged_meta_bytes is not None:
                meta_info = zipfile.ZipInfo("depth_metadata.json")
                meta_info.compress_type = sidecar_compress
                out_zf.writestr(meta_info, merged_meta_bytes)

            for csv_name in ("imu.csv", "odometry.csv"):
                _stream_csv_member_into_zip(chunk_zip_paths, csv_name, out_zf, sidecar_compress)

            for single_name in ("camera_matrix.csv", "vicon_sync.json"):
                for zpath in chunk_zip_paths:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        info = _index_zip_members(zf).get(single_name)
                        if info is not None:
                            single_info = zipfile.ZipInfo(single_name)
                            single_info.compress_type = sidecar_compress
                            out_zf.writestr(single_info, zf.read(info))
                            break

        os.replace(tmp_zip_path, output_zip_path)
        return output_zip_path
    except Exception:
        if os.path.exists(tmp_zip_path):
            os.remove(tmp_zip_path)
        raise
    finally:
        if cleanup_work_dir and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


def download_and_merge_chunked_video(
    chunk_urls,
    output_zip_path,
    download_fn=None,
    work_dir=None,
    max_download_workers=4,
    compress_sidecars=False,
):
    """
    Download an ordered list of presigned chunk URLs in parallel and stream-merge
    them into `output_zip_path`.
    """
    if not chunk_urls:
        raise ValueError("chunk_urls must not be empty")

    downloader = download_fn or _default_download_file
    cleanup_work_dir = work_dir is None
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="opencap_chunk_dl_")

    try:
        chunk_zip_paths = [
            os.path.join(work_dir, f"chunk_{idx:04d}.zip")
            for idx in range(len(chunk_urls))
        ]
        workers = max(1, min(int(max_download_workers), len(chunk_urls)))
        if workers == 1:
            for url, dest in zip(chunk_urls, chunk_zip_paths):
                downloader(url, dest)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(downloader, url, dest)
                    for url, dest in zip(chunk_urls, chunk_zip_paths)
                ]
                for fut in futures:
                    fut.result()

        merge_work_dir = os.path.join(work_dir, "merge")
        os.makedirs(merge_work_dir, exist_ok=True)
        return merge_chunk_zips(
            chunk_zip_paths,
            output_zip_path,
            work_dir=merge_work_dir,
            compress_sidecars=compress_sidecars,
        )
    finally:
        if cleanup_work_dir and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)
