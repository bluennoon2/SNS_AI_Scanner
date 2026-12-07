"""Prepare a selected YouTube interval for the CPU BAM/NII models."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.io import wavfile

import frontend

MAX_DURATION_SECONDS = 500


def youtube_video_url(url):
    parts = urlsplit(url.strip())
    host = parts.netloc.lower()
    video_id = ""
    if parts.scheme in ("https", "http"):
        if host == "youtu.be":
            video_id = parts.path.removeprefix("/")
        elif host in ("youtube.com", "www.youtube.com", "m.youtube.com"):
            if parts.path == "/watch":
                video_id = parse_qs(parts.query).get("v", [""])[0]
            elif parts.path.startswith("/shorts/"):
                video_id = parts.path.removeprefix("/shorts/")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("유튜브 영상 링크를 입력하세요.")
    return f"https://www.youtube.com/watch?v={video_id}"


def parse_time(value):
    if re.fullmatch(r"[0-9]+(?::[0-5][0-9]){0,2}", value):
        seconds = 0
        for part in value.split(":"):
            seconds = seconds * 60 + int(part)
        return seconds
    raise argparse.ArgumentTypeError("초, 분:초 또는 시:분:초 형식으로 입력하세요.")


def run(command, *, timeout):
    return subprocess.run(
        command, check=True, stdin=subprocess.DEVNULL, capture_output=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    ).stdout.strip()


def prepare_youtube_audio(url, start, end, *, yt_dlp="yt-dlp", ffmpeg="ffmpeg"):
    """Return the float32 model waveform and interval metadata."""
    duration = end - start
    if start < 0 or not 0 < duration <= MAX_DURATION_SECONDS:
        raise ValueError("시작·종료 시각을 확인하세요. 선택 구간은 최대 500초입니다.")
    url = youtube_video_url(url)
    ffmpeg_path = shutil.which(ffmpeg)
    if ffmpeg_path is None:
        raise ValueError(f"FFmpeg를 찾을 수 없습니다: {ffmpeg}")
    downloader = [
        yt_dlp, "--ignore-config", "--no-playlist", "--js-runtimes", "node",
        "--ffmpeg-location", ffmpeg_path,
    ]

    timing = {}
    started = perf_counter()
    info = json.loads(run([*downloader, "--dump-single-json", "--", url], timeout=60))
    video_duration = info.get("duration")
    if info.get("is_live") or not video_duration or end > video_duration:
        raise ValueError("영상 길이 안에서 분석 구간을 선택하세요.")
    timing["video_info"] = perf_counter() - started

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        started = perf_counter()
        downloaded_path = run([
            *downloader, "--no-simulate", "--print", "after_move:filepath",
            "-f", "bestaudio",
            "-o", str(work / "source.%(ext)s"), "--", url,
        ], timeout=180)
        timing["download_audio"] = perf_counter() - started

        started = perf_counter()
        pcm_path = work / "source.wav"
        run([
            ffmpeg_path, "-nostdin", "-loglevel", "error", "-ss", str(start),
            "-i", downloaded_path, "-map", "0:a:0", "-t", str(duration),
            "-c:a", "pcm_s16le", str(pcm_path),
        ], timeout=30)
        rate, pcm = wavfile.read(pcm_path, mmap=True)
        decoded_duration = len(pcm) / rate
        del pcm
        # Compressed streams can end a few samples early at packet boundaries.
        if duration - decoded_duration > 0.1:
            raise ValueError(f"추출한 음원이 선택 구간보다 짧습니다 ({decoded_duration:.3f}초).")
        timing["clip_decode_pcm"] = perf_counter() - started

        started = perf_counter()
        canonical, _ = frontend.canonical(pcm_path)
        timing["canonicalize"] = perf_counter() - started

    started = perf_counter()
    trim_start, _, _ = frontend.edge_trim(canonical)
    waveform = frontend.frontend(canonical)
    timing["trim_normalize"] = perf_counter() - started
    return waveform, {
        "url": url,
        "video_duration_seconds": video_duration,
        "start_seconds": start,
        "end_seconds": end,
        "decoded_seconds": decoded_duration,
        "sample_rate_hz": frontend.SR,
        "canonical_samples": len(canonical),
        "model_samples": len(waveform),
        "model_start_seconds": start + trim_start / frontend.SR,
        "timing_seconds": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="유튜브 영상 URL")
    parser.add_argument("--start", type=parse_time, required=True)
    parser.add_argument("--end", type=parse_time, required=True)
    parser.add_argument("--output", type=Path, required=True, help="모델 입력을 저장할 .npy 경로")
    parser.add_argument("--yt-dlp", default="yt-dlp")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.output.suffix != ".npy":
        parser.error("--output 경로는 .npy로 끝나야 합니다.")

    started = perf_counter()
    try:
        waveform, report = prepare_youtube_audio(
            args.url, args.start, args.end, yt_dlp=args.yt_dlp, ffmpeg=args.ffmpeg,
        )
        save_started = perf_counter()
        with args.output.open("xb") as output:
            np.save(output, waveform, allow_pickle=False)
        report["timing_seconds"]["save"] = perf_counter() - save_started
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"{Path(exc.cmd[0]).name} 오류: {exc.stderr.strip()}\n")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")

    report["timing_seconds"]["total"] = perf_counter() - started
    report["output"] = str(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
