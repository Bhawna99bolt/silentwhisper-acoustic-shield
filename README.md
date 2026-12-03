# SilentWhisper Acoustic Shield

A zero-third-party-dependency Python 3.8+ companion engine for acoustic-level
monitoring, a distance-based privacy estimate, and deterministic wearable
haptic actuator packets. It is designed to support experiments related to
*SilentWhisper: inaudible faint whisper speech input for silent speech
interaction* (Hirotaka Hiraki and Jun Rekimoto, ACM CHI EA '25).

> **Research prototype, not a certified sound-level meter or a guarantee of
> speech privacy.** The acoustic front-end applies the IEC 61672 nominal
> A-weighting response to Goertzel spectral probes in the 100–6000 Hz band.
> It is not a full IEC conformance implementation, and the default 94 dB
> calibration offset is only a starting reference. Calibrate the complete
> microphone, preamp, ADC, enclosure, and processing chain against a traceable
> SPL meter before interpreting results as dB(A).

## Files

- `silentwhisper_acoustic_shield.py` — analyzer, privacy estimator, haptic
  packet compiler, Braille encoder, demo generator, and stdin PCM stream.
- `test_silentwhisper_acoustic_shield.py` — standard-library `unittest` suite.
- `README.md` — this guide.

## Requirements and audio contract

- Python 3.8 or newer.
- No pip installation and no third-party Python modules.
- Mono, signed 16-bit little-endian PCM (`sampwidth=2`).
- Supported sample rates: 8,000, 16,000, 44,100, and 48,000 Hz.
- Native/default rate: 16,000 Hz.

The analyzer rejects stereo, non-16-bit, compressed, empty, malformed, and
unsupported-rate audio rather than silently reinterpreting it.

## Quick start

```bash
python silentwhisper_acoustic_shield.py --demo
python -m unittest discover -s . -p "test_*.py" -v
```

The demo creates `demo_outputs/` using `os.makedirs(..., exist_ok=True)` and
writes four 0.5-second, 16 kHz, mono, 16-bit PCM clips:

- `optimal_48dba.wav`
- `too_faint_34dba.wav`
- `privacy_leak_66dba.wav`
- `noisy_train_80dba.wav`

Each report includes the measured analysis, privacy estimate, haptic packet,
and `compiler_ms`. Synthetic clip names describe nominal target levels; actual
results depend on the finite-frame spectral estimator and calibration offset.

## Analyze a recorded WAV

```bash
python silentwhisper_acoustic_shield.py \
  --analyze recording.wav \
  --ambient-dba 45 \
  --mic-mm 40 \
  --calibration-offset-db 94.0
```

Optional `--bystander-mm` defaults to 300 mm. Calibration follows:

```text
estimated_dB_SPL = measured_dBFS + calibration_offset_db
```

Determine the offset empirically with a known acoustic reference and SPL
meter. A fixed offset cannot compensate for nonlinear gain control, clipping,
frequency response, microphone placement, or changing hardware.

## Raw hardware streaming

The stream mode reads raw PCM bytes from standard input in fixed-size frames
and emits one newline-delimited JSON object per frame:

```bash
arecord -q -f S16_LE -c 1 -r 16000 -t raw |
  python silentwhisper_acoustic_shield.py \
    --stream-raw-pcm --sample-rate 16000 --frame-ms 50 --ambient-dba 40
```

Other producers can be used if they output exactly the same raw format. For
example, configure SoX or FFmpeg for mono `s16le` at the selected rate before
piping. Do not pipe a WAV container into this mode; it expects headerless PCM.
A final incomplete 16-bit sample is treated as an error. The loop is blocking
and emits results as frames arrive; OS scheduling and upstream buffering
determine end-to-end latency.

## Python API

```python
from silentwhisper_acoustic_shield import (
    analyze_pcm_frame,
    analyze_whisper_wav,
    evaluate_privacy_bubble,
    compile_haptic_privacy_guard,
    encode_braille,
)

metrics = analyze_pcm_frame(pcm_bytes, sample_rate=16000,
                            calibration_offset_db=94.0)
privacy = evaluate_privacy_bubble(
    metrics["spl_dba"], mic_distance_mm=40,
    bystander_distance_mm=300, ambient_dba=40,
)
actuator_packet = compile_haptic_privacy_guard(privacy)
braille_response = encode_braille("private response")
```

### Analysis outputs

`analyze_pcm_frame()` returns `spl_dba`, `unweighted_dbfs`,
`speech_band_energy_ratio`, `weighted_dbfs`, sample format metadata, and
frame duration. `analyze_whisper_wav()` returns time-aggregated levels and
file metadata.

The Goertzel probes cover 100–6000 Hz (bounded by Nyquist). A-weighting is
computed from the nominal IEC response curve. The speech-band ratio is the
measured probe energy in the configured speech band divided by the analyzed
probe energy; because the current probe set is itself band-limited, it is a
band-coverage diagnostic rather than a classifier or a speech detector.

### Privacy model

The free-field estimate is:

```text
attenuation_dB = 20 * log10(bystander_distance_mm / mic_distance_mm)
bystander_dBA = mic_dBA - attenuation_dB
```

This ideal inverse-distance model excludes room reflections, directivity,
occlusion, clothing, head/body scattering, reverberation, and source geometry.
The engine labels the mic-level input as:

| Mic level | Zone |
|---|---|
| below 40.0 dB(A) | `too_faint` |
| 40.0–60.0 dB(A), inclusive | `silent_whisper_optimal` |
| above 60.0–70.0 dB(A), inclusive | `natural_whisper_leak` |
| above 70.0 dB(A) | `normal_speech_exposed` |

Ambient level at or above 75 dB(A) recommends
`whispermask_or_contact_mic`; otherwise it recommends
`standard_headset_mic`. This is a heuristic selection prompt, not an automatic
hardware switch.

### Haptic packet mapping

Packets are deterministic and contain `frequency_hz`, `duration_ms`,
`duty_cycle`, `pulse_count`, and `cue_name`.

| Condition | Cue | Frequency | Pulses |
|---|---|---:|---:|
| `too_faint` | `boost_whisper_single_pulse` | 170 Hz | 1 |
| optimal zone | `stealth_locked_silent` | 0 Hz | 0 |
| leak/exposed zone | `privacy_leak_double_tap` | 220 Hz | 2 |
| ambient >= 75 dB(A) | `switch_to_whispermask_triple_pulse` | 250 Hz | 3 |

The noisy-environment cue takes precedence over the loudness-zone cue. Duty
cycle and pulse timing are example driver parameters; validate actuator
voltage/current limits, resonance, thermal constraints, and manufacturer
waveform requirements before connecting a motor driver.

### Braille

`encode_braille()` maps English letters, digits, spaces, and common punctuation
to Unicode six-dot Braille cells. It is a compact Grade-1-style encoding, not
a complete literary Braille translator: capitalization, contractions,
language-specific rules, and many symbols are intentionally not represented.
Unsupported characters pass through unchanged.

## Hardware integration and safety checklist

1. Verify microphone bias, analog gain, ADC range, clipping, and grounding.
2. Disable or characterize AGC/noise suppression if repeatable SPL estimates
   are required.
3. Calibrate each assembled headset against an SPL reference at the intended
   microphone position and frequency weighting.
4. Confirm raw stream format (`S16_LE`, mono, selected sample rate).
5. Validate actuator driver electrical limits and add a hardware watchdog.
6. Test privacy estimates in the actual room with representative bystander
   positions; do not rely on inverse-square predictions alone.
7. Keep sensitive audio local, avoid recording by default, and obtain consent
   for any human-subject study.

## License

MIT. Add the project's `LICENSE` file at the repository root.
