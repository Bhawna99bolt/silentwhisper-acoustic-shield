# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.
"""Unit tests for SilentWhisper Acoustic Shield."""

import os
import struct
import math
import unittest
import wave

import silentwhisper_acoustic_shield as shield


class AudioAnalysisTests(unittest.TestCase):
    def sine_pcm(self, frequency=1000.0, amplitude=0.1, rate=16000, count=800):
        samples = [
            int(32767 * amplitude * math.sin(
                2.0 * math.pi * frequency * i / rate
            ))
            for i in range(count)
        ]
        return struct.pack("<{}h".format(len(samples)), *samples)

    def test_supported_rates(self):
        for rate in shield.SUPPORTED_SAMPLE_RATES:
            result = shield.analyze_pcm_frame(self.sine_pcm(rate=rate), rate)
            self.assertEqual(result["sample_rate"], rate)

    def test_rejects_unsupported_rate(self):
        with self.assertRaises(ValueError):
            shield.analyze_pcm_frame(self.sine_pcm(), 22050)

    def test_rejects_empty_and_odd_pcm(self):
        with self.assertRaises(ValueError):
            shield.analyze_pcm_frame(b"")
        with self.assertRaises(ValueError):
            shield.analyze_pcm_frame(b"\x00")

    def test_rejects_non_bytes_pcm(self):
        with self.assertRaises(TypeError):
            shield.analyze_pcm_frame("not bytes")

    def test_frame_metadata_and_calibration(self):
        pcm = self.sine_pcm()
        first = shield.analyze_pcm_frame(pcm, 16000, 90.0)
        second = shield.analyze_pcm_frame(pcm, 16000, 94.0)
        self.assertEqual(first["channels"], 1)
        self.assertEqual(first["sample_width_bytes"], 2)
        self.assertAlmostEqual(second["spl_dba"] - first["spl_dba"], 4.0, places=2)
        self.assertGreaterEqual(first["speech_band_energy_ratio"], 0.0)
        self.assertLessEqual(first["speech_band_energy_ratio"], 1.0)

    def test_silence_is_finite(self):
        result = shield.analyze_pcm_frame(b"\x00\x00" * 800)
        self.assertTrue(math.isfinite(result["spl_dba"]))
        self.assertTrue(math.isfinite(result["unweighted_dbfs"]))

    def test_wav_round_trip_and_format_validation(self):
        directory = os.path.join(os.getcwd(), ".silentwhisper_test_audio")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "valid.wav")
        stereo = os.path.join(directory, "stereo.wav")
        try:
            shield._write_wav(path, [0, 100, -100, 200] * 500)
            result = shield.analyze_whisper_wav(path)
            self.assertEqual(result["sample_rate"], 16000)
            self.assertGreater(result["frames_analyzed"], 0)
            with wave.open(stereo, "wb") as wav_file:
                wav_file.setnchannels(2)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b"\x00\x00" * 20)
            with self.assertRaises(ValueError):
                shield.analyze_whisper_wav(stereo)
        finally:
            for candidate in (path, stereo):
                if os.path.exists(candidate):
                    os.remove(candidate)
            os.rmdir(directory)

    def test_missing_wav(self):
        with self.assertRaises(FileNotFoundError):
            shield.analyze_whisper_wav("definitely_missing_silentwhisper.wav")


class PrivacyTests(unittest.TestCase):
    def test_inverse_square_attenuation(self):
        result = shield.evaluate_privacy_bubble(60.0, 40.0, 400.0, 30.1)
        self.assertAlmostEqual(result["attenuation_db"], 20.0, places=6)
        self.assertAlmostEqual(result["estimated_bystander_spl_dba"], 40.0, places=6)

    def test_loudness_zone_boundaries(self):
        expected = [
            (39.999, "too_faint"),
            (40.0, "silent_whisper_optimal"),
            (60.0, "silent_whisper_optimal"),
            (60.001, "natural_whisper_leak"),
            (70.0, "natural_whisper_leak"),
            (70.001, "normal_speech_exposed"),
        ]
        for level, zone in expected:
            self.assertEqual(shield.evaluate_privacy_bubble(level)["zone"], zone)

    def test_noisy_ambient_recommends_contact_mic(self):
        result = shield.evaluate_privacy_bubble(48.0, ambient_dba=75.0)
        self.assertEqual(result["recommended_mic_mode"], "whispermask_or_contact_mic")
        self.assertEqual(result["ambient_condition"], "noisy")

    def test_quiet_ambient_recommends_headset(self):
        result = shield.evaluate_privacy_bubble(48.0, ambient_dba=30.1)
        self.assertEqual(result["recommended_mic_mode"], "standard_headset_mic")

    def test_invalid_distances(self):
        for distance in (0, -1, float("inf")):
            with self.assertRaises((ValueError, TypeError)):
                shield.evaluate_privacy_bubble(48.0, mic_distance_mm=distance)
        with self.assertRaises(ValueError):
            shield.evaluate_privacy_bubble(48.0, 50.0, 40.0)


class HapticAndBrailleTests(unittest.TestCase):
    def packet(self, level, ambient=40.0):
        privacy = shield.evaluate_privacy_bubble(level, ambient_dba=ambient)
        return shield.compile_haptic_privacy_guard(privacy)

    def test_too_faint_single_pulse(self):
        packet = self.packet(34.0)
        self.assertEqual(packet["cue_name"], "boost_whisper_single_pulse")
        self.assertEqual(packet["frequency_hz"], 170)
        self.assertEqual(packet["pulse_count"], 1)

    def test_optimal_is_silent(self):
        packet = self.packet(48.0)
        self.assertEqual(packet["cue_name"], "stealth_locked_silent")
        self.assertEqual(packet["duty_cycle"], 0.0)
        self.assertEqual(packet["pulse_count"], 0)

    def test_leak_double_tap(self):
        packet = self.packet(66.0)
        self.assertEqual(packet["cue_name"], "privacy_leak_double_tap")
        self.assertEqual(packet["frequency_hz"], 220)
        self.assertEqual(packet["pulse_count"], 2)

    def test_noisy_environment_overrides_zone(self):
        packet = self.packet(48.0, 75.0)
        self.assertEqual(packet["cue_name"], "switch_to_whispermask_triple_pulse")
        self.assertEqual(packet["pulse_count"], 3)

    def test_invalid_privacy_result(self):
        with self.assertRaises(ValueError):
            shield.compile_haptic_privacy_guard({"zone": "unknown"})
        with self.assertRaises(TypeError):
            shield.compile_haptic_privacy_guard(None)

    def test_braille_encoding(self):
        self.assertEqual(shield.encode_braille("abc"), "⠁⠃⠉")
        self.assertEqual(shield.encode_braille("a 1"), "⠁ ⠼⠁")


class DemoTests(unittest.TestCase):
    def test_demo_creates_four_valid_wavs(self):
        directory = os.path.join(os.getcwd(), ".silentwhisper_test_demo")
        os.makedirs(directory, exist_ok=True)
        try:
            reports = shield.run_demo(directory)
            self.assertEqual(len(reports), 4)
            self.assertEqual(
                sorted(os.listdir(directory)),
                sorted([
                    "optimal_48dba.wav", "too_faint_34dba.wav",
                    "privacy_leak_66dba.wav", "noisy_train_80dba.wav",
                ]),
            )
            for report in reports:
                self.assertTrue(os.path.isfile(report["file"]))
                self.assertIn("compiler_ms", report)
        finally:
            for filename in os.listdir(directory):
                os.remove(os.path.join(directory, filename))
            os.rmdir(directory)


if __name__ == "__main__":
    unittest.main()
