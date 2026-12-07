"""Analyze a selected YouTube interval with CPU BAM and per-segment NII."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from time import perf_counter

import demo_core as dc
from youtube_audio import parse_time, prepare_youtube_audio


def analyze_interval(waveform, model_start_seconds, boundary, nii):
    started = perf_counter()
    bounds = dc.peaks(boundary.prob(waveform))
    segments = dc.segments(bounds, len(waveform))
    split_at = perf_counter()
    threshold = json.loads((dc.ROOT / "demo/demo_calibration.json").read_text())["t_seg"]
    results = []
    for start, end in segments:
        score = nii.score(waveform[start:end])
        results.append({
            "start_seconds": model_start_seconds + start / dc.SR,
            "end_seconds": model_start_seconds + end / dc.SR,
            "score": score,
            "flagged": score >= threshold,
        })
    return results, {"bam": split_at - started, "nii": perf_counter() - split_at}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--start", required=True, type=parse_time)
    parser.add_argument("--end", required=True, type=parse_time)
    args = parser.parse_args()
    started = perf_counter()
    waveform, report = prepare_youtube_audio(args.url, args.start, args.end)
    load_start = perf_counter()
    torch.set_num_threads(4)
    # The upstream BAM loader prints its model path. Keep stdout valid JSON.
    with redirect_stdout(sys.stderr):
        boundary, nii = dc.Boundary(), dc.Nii()
    timing = report["timing_seconds"]
    timing["model_load"] = perf_counter() - load_start
    report["segments"], inference = analyze_interval(waveform, report["model_start_seconds"], boundary, nii)
    timing.update(inference)
    timing["total"] = perf_counter() - started
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
