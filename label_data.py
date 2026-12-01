"""Label normalized jazz rhythm-section windows with a YAML configuration."""
import argparse
import bisect
import json
import math
import tempfile
from pathlib import Path

import yaml


def nearest(values, target):
    index = bisect.bisect_left(values, target)
    return min(values[max(0, index - 1):index + 1], key=lambda value: abs(value - target))


def label_divisions(events, beats, downbeats, config):
    candidates = {time: "downbeat" for time in downbeats}
    for left, right in zip(beats, beats[1:]):
        for name, count in sorted(config["divisions_per_beat"].items(), key=lambda item: item[1]):
            for index in range(count):
                time = left + (right - left) * index / count
                candidates.setdefault(time, name)
        candidates.setdefault(right, "beat")
    grid = sorted(candidates)
    result = []
    for event in events:
        onset = event["onset_s"]
        position = nearest(grid, onset)
        offset = onset - position
        name = candidates[position] if abs(offset) <= config["division_tolerance_seconds"] else "off_grid"
        result.append({**event, "division": name, "grid_s": position, "offset_s": offset})
    return result


def label_expectancy(events, seed_end, end, config):
    pairs = [(event["onset_s"], event["id"]) for event in events if event["onset_s"] < seed_end]
    unique = []
    for time, event_id in pairs:
        if not unique or unique[-1][0] != time:
            unique.append((time, []))
        unique[-1][1].append(event_id)
    intervals = []
    for (left, left_ids), (right, right_ids) in zip(unique, unique[1:]):
        period = right - left
        if config["min_interval_seconds"] <= period <= config["max_interval_seconds"]:
            intervals.append((period, right, left_ids, right_ids))
    intervals = intervals[-config["interval_history"]:]
    targets = [event["onset_s"] for event in events if event["onset_s"] >= seed_end]
    rate = config["grid_hz"]
    cutoff = config["minimum_contribution"]
    bins = []
    for index in range(math.ceil((end - seed_end) * rate)):
        time = seed_end + index / rate
        contributions = []
        for period, anchor, start_ids, end_ids in intervals:
            step = max(1, round((time - anchor) / period))
            distance = (time - (anchor + step * period)) / config["kernel_seconds"]
            weight = math.exp(-0.5 * distance ** 2) * config["projection_decay"] ** (step - 1)
            if weight >= cutoff:
                contributions.append({"start_event_ids": start_ids, "end_event_ids": end_ids,
                                      "interval_s": period, "weight": weight})
        raw = sum(term["weight"] for term in contributions)
        for term in contributions:
            term["weight"] /= raw
        observed = bool(targets) and abs(nearest(targets, time) - time) <= config["onset_match_seconds"]
        bins.append({"time_s": time, "raw_expectancy": raw, "observed_onset": observed,
                     "attribution": contributions})
    peak = max((item["raw_expectancy"] for item in bins), default=0.0)
    for item in bins:
        score = item["raw_expectancy"] / peak if peak else None
        observed = item["observed_onset"]
        outcome = "neutral"
        if score is not None and score >= config["expected_threshold"]:
            outcome = "confirmation" if observed else "omission"
        elif score is not None and observed and score <= config["surprise_threshold"]:
            outcome = "surprise"
        item.update(expectancy=score, outcome=outcome)
    return bins


def label_window(window, data, config):
    seed_end = data["seed_seconds"]
    end = seed_end + data["continuation_seconds"]
    events = sorted(window["events"], key=lambda event: event["onset_s"])
    if len({event["id"] for event in events}) != len(events):
        raise ValueError("Event IDs must be unique within a window.")
    for event in events:
        if event["instrument"] not in {"drums", "bass"} or not 0 <= event["onset_s"] < end:
            raise ValueError("Each event must be drums or bass with an onset inside the window.")
    beats = window["beats_s"]
    if len(beats) < 2 or any(not math.isfinite(time) for time in beats) or any(
        left >= right for left, right in zip(beats, beats[1:])
    ):
        raise ValueError("At least two finite, strictly increasing beat times are required.")
    return {**window, "events": label_divisions(events, beats, window["downbeats_s"], config),
            "expectancy_bins": label_expectancy(events, seed_end, end, config)}


def write_labels(source, output, data, config):
    song_splits = {}
    window_ids = set()
    try:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            window = json.loads(line)
            split = window["split"]
            if split not in data["split_fractions"] or song_splits.setdefault(window["song_id"], split) != split:
                raise ValueError("Each song must belong to a single valid split.")
            if window["window_id"] in window_ids:
                raise ValueError("Window IDs must be unique.")
            window_ids.add(window["window_id"])
            result = label_window(window, data, config)
            output.write(json.dumps(result, allow_nan=False) + "\n")
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Input line {line_number}: {error}") from error
    if not window_ids:
        raise ValueError("Input contains no windows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = settings["data"]
    config = settings["labeling"]
    if any(value <= 0 for value in (data["seed_seconds"], data["continuation_seconds"],
                                     config["grid_hz"], config["kernel_seconds"],
                                     config["minimum_contribution"], config["interval_history"])):
        parser.error("Window lengths, grid rate, kernel width and interval/weight limits must be positive.")
    if not 0 < config["projection_decay"] <= 1 or not 0 <= config["surprise_threshold"] < config["expected_threshold"] <= 1:
        parser.error("Invalid decay or expectancy thresholds.")
    source_path, output_path = Path(data["input_jsonl"]), Path(data["labels_jsonl"])
    if source_path.resolve() == output_path.resolve():
        parser.error("Input and output paths must differ.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with source_path.open(encoding="utf-8") as source, tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as output:
            temporary_path = Path(output.name)
            write_labels(source, output, data, config)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
