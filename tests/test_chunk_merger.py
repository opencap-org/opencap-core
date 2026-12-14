"""End-to-end local test for chunk_merger.py using real ffmpeg-generated .mov clips."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from chunk_merger import download_and_merge_chunked_video, merge_chunk_zips


def _generate_mov(dest_path, duration_sec=1.0, fps=30, color="blue"):
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s=320x240:r={fps}:d={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        dest_path,
    ]
    subprocess.run(cmd, check=True)


def _probe_frame_count(mov_path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        mov_path,
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return int(out)


class ChunkMergerEndToEndTests(unittest.TestCase):
    def test_merge_three_lidar_chunks(self):
        work_dir = tempfile.mkdtemp(prefix="opencap_test_merge_")
        try:
            chunk_zips = []
            colors = ["red", "green", "blue"]
            frames_per_chunk = 30
            depth_bytes_per_frame = 256 * 192 * 2  # float16
            conf_bytes_per_frame = 256 * 192  # uint8

            for idx, color in enumerate(colors):
                cdir = os.path.join(work_dir, f"src_{idx}")
                os.makedirs(cdir, exist_ok=True)

                _generate_mov(os.path.join(cdir, "recording.mov"), duration_sec=1.0, fps=30, color=color)

                with open(os.path.join(cdir, "depth.bin"), "wb") as f:
                    f.write(bytes([idx + 1]) * (frames_per_chunk * depth_bytes_per_frame))
                with open(os.path.join(cdir, "confidence.bin"), "wb") as f:
                    f.write(bytes([idx + 10]) * (frames_per_chunk * conf_bytes_per_frame))

                start_frame = idx * frames_per_chunk
                meta = {
                    "width": 256,
                    "height": 192,
                    "dtype": "float16",
                    "frame_count": frames_per_chunk,
                    "timestamps": [round(idx + i / 30.0, 4) for i in range(frames_per_chunk)],
                    "source_frame_numbers": list(range(start_frame, start_frame + frames_per_chunk)),
                }
                with open(os.path.join(cdir, "depth_metadata.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f)

                with open(os.path.join(cdir, "imu.csv"), "w", encoding="utf-8") as f:
                    f.write("t,ax,ay,az\n")
                    for row in range(5):
                        f.write(f"{idx}.{row},0.1,0.2,9.8\n")

                with open(os.path.join(cdir, "odometry.csv"), "w", encoding="utf-8") as f:
                    f.write("t,x,y,z\n")
                    for row in range(4):
                        f.write(f"{idx}.{row},1.0,2.0,3.0\n")

                with open(os.path.join(cdir, "camera_matrix.csv"), "w", encoding="utf-8") as f:
                    f.write("fx,fy,cx,cy\n1000,1000,640,360\n")

                if idx == 0:
                    with open(os.path.join(cdir, "vicon_sync.json"), "w", encoding="utf-8") as f:
                        json.dump({"offset_ms": 12.5}, f)

                zpath = os.path.join(work_dir, f"chunk_{idx:04d}.zip")
                # Wrap chunk 0 inside a `chunk_0000/` directory (matching iPhone ZipHelper)
                # and keep later chunks flat to verify both layouts work seamlessly.
                prefix = f"chunk_{idx:04d}/" if idx == 0 else ""
                with zipfile.ZipFile(zpath, "w", allowZip64=True) as zf:
                    for name in os.listdir(cdir):
                        zf.write(os.path.join(cdir, name), arcname=prefix + name)
                chunk_zips.append(zpath)

            # Simulate worker downloading presigned URLs via custom download_fn.
            fake_urls = [f"https://mock-s3.local/chunk_{i:04d}.zip" for i in range(3)]
            url_to_local = dict(zip(fake_urls, chunk_zips))

            def fake_download(url, dest):
                shutil.copyfile(url_to_local[url], dest)

            merged_zip = os.path.join(work_dir, "merged_trial.mov")
            download_and_merge_chunked_video(fake_urls, merged_zip, download_fn=fake_download)

            self.assertTrue(os.path.isfile(merged_zip))
            self.assertTrue(zipfile.is_zipfile(merged_zip))

            extract_dir = os.path.join(work_dir, "verified")
            with zipfile.ZipFile(merged_zip, "r") as zf:
                infos = {info.filename: info for info in zf.infolist()}
                self.assertEqual(infos["recording.mov"].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos["depth.bin"].compress_type, zipfile.ZIP_STORED)
                zf.extractall(extract_dir)

            # Verify merged .mov has exact sum of frames (3 * 30 = 90).
            merged_frames = _probe_frame_count(os.path.join(extract_dir, "recording.mov"))
            self.assertEqual(merged_frames, 90)

            # Verify depth.bin and confidence.bin byte lengths.
            self.assertEqual(
                os.path.getsize(os.path.join(extract_dir, "depth.bin")),
                3 * frames_per_chunk * depth_bytes_per_frame,
            )
            self.assertEqual(
                os.path.getsize(os.path.join(extract_dir, "confidence.bin")),
                3 * frames_per_chunk * conf_bytes_per_frame,
            )

            # Verify merged depth_metadata.json.
            with open(os.path.join(extract_dir, "depth_metadata.json"), "r", encoding="utf-8") as f:
                merged_meta = json.load(f)
            self.assertEqual(merged_meta["frame_count"], 90)
            self.assertEqual(len(merged_meta["timestamps"]), 90)
            self.assertEqual(merged_meta["source_frame_numbers"], list(range(90)))
            self.assertEqual(merged_meta["width"], 256)

            # Verify single header + all rows in imu.csv (1 header + 15 rows = 16 lines) and odometry.csv (1 + 12 = 13 lines).
            with open(os.path.join(extract_dir, "imu.csv"), "r", encoding="utf-8") as f:
                imu_lines = [line.strip() for line in f if line.strip()]
            self.assertEqual(imu_lines[0], "t,ax,ay,az")
            self.assertEqual(len(imu_lines), 16)

            with open(os.path.join(extract_dir, "odometry.csv"), "r", encoding="utf-8") as f:
                odo_lines = [line.strip() for line in f if line.strip()]
            self.assertEqual(odo_lines[0], "t,x,y,z")
            self.assertEqual(len(odo_lines), 13)

            # Verify camera_matrix.csv and vicon_sync.json preserved.
            self.assertTrue(os.path.isfile(os.path.join(extract_dir, "camera_matrix.csv")))
            with open(os.path.join(extract_dir, "vicon_sync.json"), "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["offset_ms"], 12.5)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
