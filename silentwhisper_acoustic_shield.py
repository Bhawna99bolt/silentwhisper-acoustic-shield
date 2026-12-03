# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.
"""SilentWhisper Acoustic Shield: standard-library acoustic analysis and haptic cues.

Audio input contract: mono, signed 16-bit little-endian PCM.  The analyzer
uses Goertzel probes with IEC 61672 A-weighting response correction.  This is
a practical band-limited front-end, not a type-approved sound-level meter.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import wave


SUPPORTED_SAMPLE_RATES = (8000, 16000, 44100, 48000)
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CALIBRATION_OFFSET_DB = 94.0
DEFAULT_MIC_DISTANCE_MM = 40.0
DEFAULT_BYSTANDER_DISTANCE_MM = 300.0
SPEECH_BAND_LOW_HZ = 100.0
SPEECH_BAND_HIGH_HZ = 6000.0
_EPSILON = 1.0e-20


def _validate_sample_rate(sample_rate):
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError("sample_rate must be an integer")
    if sample_rate not in SUPPORTED_SAMPLE_RATES:
        raise ValueError(
            "unsupported sample rate {}; supported rates are {}".format(
                sample_rate, ", ".join(str(x) for x in SUPPORTED_SAMPLE_RATES)
            )
        )


def _validate_pcm(pcm_bytes):
    if not isinstance(pcm_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("pcm_bytes must be bytes-like")
    if len(pcm_bytes) == 0:
        raise ValueError("PCM frame must not be empty")
    if len(pcm_bytes) % 2:
        raise ValueError("16-bit PCM data length must be even")


def _a_weighting_db(frequency_hz):
    """IEC 61672 nominal A-weighting response in dB at a frequency."""
    f = float(frequency_hz)
    if f <= 0.0:
        return float("-inf")
    f2 = f * f
    numerator = (12194.0 ** 2) * (f2 ** 2)
    denominator = (
        (f2 + 20.6 ** 2)
        * math.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    if denominator <= 0.0:
        return float("-inf")
    ra = numerator / denominator
    return 20.0 * math.log10(ra) + 2.0


def _goertzel_power(samples, sample_rate, frequency_hz):
    """Return squared magnitude of a Goertzel probe (not normalized)."""
    n = len(samples)
    if n < 2:
        return 0.0
    k = int(0.5 + (n * float(frequency_hz) / float(sample_rate)))
    k = max(0, min(k, n // 2))
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)
    q1 = 0.0
    q2 = 0.0
    for sample in samples:
        q0 = coeff * q1 - q2 + sample
        q2 = q1
        q1 = q0
    power = q1 * q1 + q2 * q2 - coeff * q1 * q2
    return max(0.0, power)


def _spectral_analysis(samples, sample_rate):
    """Return A-weighted and unweighted band powers using fixed probes."""
    n = len(samples)
    nyquist = sample_rate / 2.0
    # Probe the usable spectrum, while applying the requested A-weighted
    # speech-front-end correction only to 100..6000 Hz bins.
    step = max(25.0, float(sample_rate) / max(2.0, float(n)))
    frequencies = []
    f = step
    upper = max(step, nyquist - step)
    while f <= upper:
        frequencies.append(f)
        f += step
    if not frequencies:
        frequencies = [min(1000.0, nyquist * 0.5)]

    unweighted = 0.0
    weighted = 0.0
    speech = 0.0
    total = 0.0
    for frequency in frequencies:
        power = _goertzel_power(samples, sample_rate, frequency)
        # A finite-duration sinusoid's Goertzel magnitude is proportional to
        # N^2; common normalization cancels in the ratio and dBFS conversion.
        normalized_power = power / (float(n) * float(n))
        total += normalized_power
        unweighted += normalized_power
        if SPEECH_BAND_LOW_HZ <= frequency <= min(SPEECH_BAND_HIGH_HZ, nyquist):
            speech += normalized_power
            weight = 10.0 ** (_a_weighting_db(frequency) / 10.0)
            weighted += normalized_power * weight
    # The input is normalized to full-scale peak. Convert probe power to
    # approximate RMS power; the factor of two is the sinusoid RMS correction.
    scale = 2.0
    return weighted * scale, unweighted * scale, speech * scale, total * scale


def analyze_pcm_frame(
    pcm_bytes,
    sample_rate=DEFAULT_SAMPLE_RATE,
    calibration_offset_db=DEFAULT_CALIBRATION_OFFSET_DB,
):
    """Analyze one raw mono signed-16-bit little-endian PCM frame.

    Returns a dictionary containing ``spl_dba``, ``unweighted_dbfs``,
    ``speech_band_energy_ratio`` and useful frame metadata.  The calibration
    offset defines dB SPL = measured dBFS + calibration_offset_db.
    """
    _validate_sample_rate(sample_rate)
    _validate_pcm(pcm_bytes)
    if not isinstance(calibration_offset_db, (int, float)):
        raise TypeError("calibration_offset_db must be numeric")
    if not math.isfinite(float(calibration_offset_db)):
        raise ValueError("calibration_offset_db must be finite")

    count = len(pcm_bytes) // 2
    samples = struct.unpack("<{}h".format(count), bytes(pcm_bytes))
    normalized = [sample / 32768.0 for sample in samples]
    weighted_power, unweighted_power, speech_power, total_power = (
        _spectral_analysis(normalized, sample_rate)
    )
    weighted_rms = math.sqrt(max(weighted_power, _EPSILON))
    unweighted_rms = math.sqrt(max(unweighted_power, _EPSILON))
    weighted_dbfs = 20.0 * math.log10(max(weighted_rms, 1.0e-10))
    unweighted_dbfs = 20.0 * math.log10(max(unweighted_rms, 1.0e-10))
    ratio = speech_power / max(total_power, _EPSILON)
    ratio = min(1.0, max(0.0, ratio))
    return {
        "spl_dba": round(weighted_dbfs + float(calibration_offset_db), 3),
        "unweighted_dbfs": round(unweighted_dbfs, 3),
        "speech_band_energy_ratio": round(ratio, 6),
        "weighted_dbfs": round(weighted_dbfs, 3),
        "sample_rate": sample_rate,
        "channels": 1,
        "sample_width_bytes": 2,
        "frame_samples": count,
        "frame_duration_ms": round(1000.0 * count / sample_rate, 3),
    }


def analyze_whisper_wav(
    wav_path,
    calibration_offset_db=DEFAULT_CALIBRATION_OFFSET_DB,
):
    """Analyze a mono 16-bit PCM WAV file and return aggregate frame metrics."""
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(wav_path)
    with wave.open(wav_path, "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        compression = wav_file.getcomptype()
        if channels != 1:
            raise ValueError("WAV must be mono (1 channel)")
        if sample_width != 2:
            raise ValueError("WAV must use 16-bit samples (sampwidth=2)")
        if compression != "NONE":
            raise ValueError("WAV must contain uncompressed PCM")
        _validate_sample_rate(sample_rate)
        frames = wav_file.readframes(wav_file.getnframes())
    if not frames:
        raise ValueError("WAV contains no audio frames")

    # 50 ms windows, rounded to at least 2 samples.
    frame_samples = max(2, int(round(sample_rate * 0.050)))
    frame_bytes = frame_samples * 2
    results = []
    for offset in range(0, len(frames) - 1, frame_bytes):
        chunk = frames[offset:offset + frame_bytes]
        if len(chunk) < 4:
            break
        results.append(
            analyze_pcm_frame(chunk, sample_rate, calibration_offset_db)
        )
    if not results:
        results.append(analyze_pcm_frame(frames, sample_rate, calibration_offset_db))

    mean_spl_power = sum(10.0 ** (item["spl_dba"] / 10.0) for item in results) / len(results)
    mean_unweighted_power = sum(
        10.0 ** (item["unweighted_dbfs"] / 10.0) for item in results
    ) / len(results)
    return {
        "spl_dba": round(10.0 * math.log10(max(mean_spl_power, _EPSILON)), 3),
        "unweighted_dbfs": round(
            10.0 * math.log10(max(mean_unweighted_power, _EPSILON)), 3
        ),
        "speech_band_energy_ratio": round(
            sum(item["speech_band_energy_ratio"] for item in results) / len(results), 6
        ),
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frames_analyzed": len(results),
        "duration_ms": round(1000.0 * len(frames) / 2.0 / sample_rate, 3),
        "calibration_offset_db": float(calibration_offset_db),
    }


def _validate_distance(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("{} must be numeric".format(name))
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError("{} must be a positive finite number".format(name))


def _loudness_zone(spl_dba):
    if spl_dba < 40.0:
        return "too_faint"
    if spl_dba <= 60.0:
        return "silent_whisper_optimal"
    if spl_dba <= 70.0:
        return "natural_whisper_leak"
    return "normal_speech_exposed"


def evaluate_privacy_bubble(
    spl_dba,
    mic_distance_mm=DEFAULT_MIC_DISTANCE_MM,
    bystander_distance_mm=DEFAULT_BYSTANDER_DISTANCE_MM,
    ambient_dba=30.1,
):
    """Estimate bystander level using free-field inverse-square attenuation."""
    for name, value in (
        ("mic_distance_mm", mic_distance_mm),
        ("bystander_distance_mm", bystander_distance_mm),
    ):
        _validate_distance(name, value)
    if bystander_distance_mm < mic_distance_mm:
        raise ValueError("bystander_distance_mm must be >= mic_distance_mm")
    for name, value in (("spl_dba", spl_dba), ("ambient_dba", ambient_dba)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("{} must be numeric".format(name))
        if not math.isfinite(float(value)):
            raise ValueError("{} must be finite".format(name))

    attenuation_db = 20.0 * math.log10(
        float(bystander_distance_mm) / float(mic_distance_mm)
    )
    bystander_spl = float(spl_dba) - attenuation_db
    zone = _loudness_zone(float(spl_dba))
    noisy = float(ambient_dba) >= 75.0
    return {
        "zone": zone,
        "mic_spl_dba": round(float(spl_dba), 3),
        "bystander_distance_mm": float(bystander_distance_mm),
        "mic_distance_mm": float(mic_distance_mm),
        "attenuation_db": round(attenuation_db, 3),
        "estimated_bystander_spl_dba": round(bystander_spl, 3),
        "ambient_dba": round(float(ambient_dba), 3),
        "ambient_condition": "noisy" if noisy else "quiet_or_moderate",
        "recommended_mic_mode": (
            "whispermask_or_contact_mic" if noisy else "standard_headset_mic"
        ),
        "ambient_noise_threshold_dba": 75.0,
    }


def compile_haptic_privacy_guard(privacy_result):
    """Compile a deterministic actuator packet from a privacy evaluation."""
    if not isinstance(privacy_result, dict):
        raise TypeError("privacy_result must be a dictionary")
    zone = privacy_result.get("zone")
    ambient = privacy_result.get("ambient_dba", 0.0)
    if zone not in (
        "too_faint",
        "silent_whisper_optimal",
        "natural_whisper_leak",
        "normal_speech_exposed",
    ):
        raise ValueError("privacy_result has an unknown zone")
    if isinstance(ambient, bool) or not isinstance(ambient, (int, float)):
        raise ValueError("ambient_dba must be numeric")

    if float(ambient) >= 75.0:
        cue = {
            "frequency_hz": 250,
            "duration_ms": 90,
            "duty_cycle": 0.35,
            "pulse_count": 3,
            "cue_name": "switch_to_whispermask_triple_pulse",
        }
    elif zone == "too_faint":
        cue = {
            "frequency_hz": 170,
            "duration_ms": 80,
            "duty_cycle": 0.30,
            "pulse_count": 1,
            "cue_name": "boost_whisper_single_pulse",
        }
    elif zone == "silent_whisper_optimal":
        cue = {
            "frequency_hz": 0,
            "duration_ms": 0,
            "duty_cycle": 0.0,
            "pulse_count": 0,
            "cue_name": "stealth_locked_silent",
        }
    else:
        cue = {
            "frequency_hz": 220,
            "duration_ms": 70,
            "duty_cycle": 0.40,
            "pulse_count": 2,
            "cue_name": "privacy_leak_double_tap",
        }
    return dict(cue)


def encode_braille(text):
    """Encode text as Unicode six-dot Braille using standard English Grade 1.

    Unsupported characters are passed through unchanged.  This deliberately
    small mapping covers letters, digits, space, and common punctuation.
    """
    letters = {
        "a": "⠁", "b": "⠃", "c": "⠉", "d": "⠙", "e": "⠑",
        "f": "⠋", "g": "⠛", "h": "⠓", "i": "⠊", "j": "⠚",
        "k": "⠅", "l": "⠇", "m": "⠍", "n": "⠝", "o": "⠕",
        "p": "⠏", "q": "⠟", "r": "⠗", "s": "⠎", "t": "⠞",
        "u": "⠥", "v": "⠧", "w": "⠺", "x": "⠭", "y": "⠽",
        "z": "⠵",
    }
    punctuation = {
        " ": " ", ",": "⠂", ";": "⠆", ":": "⠒", ".": "⠲",
        "!": "⠖", "?": "⠦", "'": "⠄", "-": "⠤",
    }
    output = []
    for char in str(text):
        lower = char.lower()
        if lower in letters:
            output.append(letters[lower])
        elif char.isdigit():
            # Grade-1 numeric indicator plus a-j cell mapping.
            output.append("⠼" + letters["abcdefghij"[int(char) - 1]] if char != "0" else "⠚")
        else:
            output.append(punctuation.get(char, char))
    return "".join(output)


def _write_wav(path, samples, sample_rate=DEFAULT_SAMPLE_RATE):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack("<{}h".format(len(samples)), *samples))


def _demo_signal(target_dbfs, duration_seconds=0.5, sample_rate=DEFAULT_SAMPLE_RATE):
    """Create a repeatable 1 kHz sine signal at an approximate RMS dBFS."""
    sample_count = int(duration_seconds * sample_rate)
    rms = 10.0 ** (float(target_dbfs) / 20.0)
    peak = min(0.98, rms * math.sqrt(2.0))
    return [
        int(max(-32767, min(32767, round(32767.0 * peak * math.sin(
            2.0 * math.pi * 1000.0 * index / sample_rate
        )))))
        for index in range(sample_count)
    ]


def run_demo(output_dir="demo_outputs", calibration_offset_db=DEFAULT_CALIBRATION_OFFSET_DB):
    """Generate four sample WAVs and return/print complete analysis reports."""
    os.makedirs(output_dir, exist_ok=True)
    cases = (
        ("optimal_48dba.wav", -46.0, 40.0),
        ("too_faint_34dba.wav", -60.0, 40.0),
        ("privacy_leak_66dba.wav", -28.0, 40.0),
        ("noisy_train_80dba.wav", -28.0, 80.0),
    )
    reports = []
    for filename, nominal_dbfs, ambient in cases:
        path = os.path.join(output_dir, filename)
        _write_wav(path, _demo_signal(nominal_dbfs))
        analysis = analyze_whisper_wav(path, calibration_offset_db)
        privacy = evaluate_privacy_bubble(
            analysis["spl_dba"], ambient_dba=ambient
        )
        start = time.perf_counter()
        haptic = compile_haptic_privacy_guard(privacy)
        compiler_ms = (time.perf_counter() - start) * 1000.0
        reports.append({
            "file": path,
            "nominal_target_spl_dba": round(nominal_dbfs + calibration_offset_db, 1),
            "analysis": analysis,
            "privacy": privacy,
            "haptic_packet": haptic,
            "compiler_ms": round(compiler_ms, 4),
        })
    return reports


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _stream_raw_pcm(args):
    _validate_sample_rate(args.sample_rate)
    if args.frame_ms <= 0:
        raise ValueError("--frame-ms must be positive")
    frame_samples = max(1, int(round(args.sample_rate * args.frame_ms / 1000.0)))
    frame_bytes = frame_samples * 2
    stream = sys.stdin.buffer
    frame_index = 0
    while True:
        chunk = stream.read(frame_bytes)
        if not chunk:
            break
        if len(chunk) % 2:
            # A trailing partial byte is malformed; never silently reinterpret it.
            raise ValueError("stdin ended with an incomplete 16-bit PCM sample")
        analysis = analyze_pcm_frame(
            chunk, args.sample_rate, args.calibration_offset_db
        )
        privacy = evaluate_privacy_bubble(
            analysis["spl_dba"],
            mic_distance_mm=args.mic_mm,
            ambient_dba=args.ambient_dba,
        )
        start = time.perf_counter()
        packet = compile_haptic_privacy_guard(privacy)
        compiler_ms = (time.perf_counter() - start) * 1000.0
        _print_json({
            "frame_index": frame_index,
            "analysis": analysis,
            "privacy": privacy,
            "haptic_packet": packet,
            "compiler_ms": round(compiler_ms, 4),
        })
        frame_index += 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="SilentWhisper acoustic privacy and haptic companion engine"
    )
    parser.add_argument("--demo", action="store_true", help="generate and analyze demo WAV clips")
    parser.add_argument("--analyze", metavar="WAV_PATH", help="analyze a mono 16-bit PCM WAV")
    parser.add_argument("--stream-raw-pcm", action="store_true", help="read raw PCM frames from stdin")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--frame-ms", type=float, default=50.0)
    parser.add_argument("--ambient-dba", type=float, default=30.1)
    parser.add_argument("--mic-mm", type=float, default=DEFAULT_MIC_DISTANCE_MM)
    parser.add_argument("--bystander-mm", type=float, default=DEFAULT_BYSTANDER_DISTANCE_MM)
    parser.add_argument("--calibration-offset-db", type=float, default=DEFAULT_CALIBRATION_OFFSET_DB)
    args = parser.parse_args(argv)

    if sum(bool(x) for x in (args.demo, args.analyze, args.stream_raw_pcm)) != 1:
        parser.error("choose exactly one of --demo, --analyze, or --stream-raw-pcm")
    if args.demo:
        _print_json({"reports": run_demo(calibration_offset_db=args.calibration_offset_db)})
    elif args.analyze:
        analysis = analyze_whisper_wav(args.analyze, args.calibration_offset_db)
        privacy = evaluate_privacy_bubble(
            analysis["spl_dba"], args.mic_mm, args.bystander_mm, args.ambient_dba
        )
        _print_json({
            "file": args.analyze,
            "analysis": analysis,
            "privacy": privacy,
            "haptic_packet": compile_haptic_privacy_guard(privacy),
        })
    else:
        _stream_raw_pcm(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, wave.Error) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        sys.exit(2)
