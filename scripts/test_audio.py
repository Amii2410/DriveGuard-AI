"""Standalone Audio Alert Verification Script for DriveGuard AI.

Provides isolated test playback of laptop alert sounds without requiring a webcam,
video dataset, or risk event simulation. Diagnoses Windows audio capabilities,
synthesizes 16-bit PCM WAV tone bursts, and triggers warning and high-risk beeps.

Usage:
    python scripts/test_audio.py
    python scripts/test_audio.py --tone warning
    python scripts/test_audio.py --tone high-risk
    python scripts/test_audio.py --volume 0.85
"""

import argparse
from pathlib import Path
import sys
import time

# Ensure Windows cp1252 / cmd console safety
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classification.temporal_engine import RiskLevel
from src.pipeline.alerts import (
    DEFAULT_HIGH_RISK_WAV,
    DEFAULT_WARNING_WAV,
    generate_beep_waveform,
    play_audio_tone,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DriveGuard AI -- Standalone Laptop Audio Alert Verification Utility",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tone",
        choices=["warning", "high-risk", "all"],
        default="all",
        help="Alert tone pattern to test: 'warning' (850Hz double-beep), 'high-risk' (1750Hz repeated triple-beep ~2s), or 'all'.",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=0.70,
        help="Normalized audio amplitude between 0.05 and 1.0.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Number of times to repeat the selected tone pattern.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.60,
        help="Pause interval in seconds between repeated tones.",
    )
    return parser.parse_args()


def diagnose_platform_capabilities() -> dict:
    """Diagnoses platform capabilities and audio subsystems."""
    capabilities = {
        "platform": sys.platform,
        "is_windows": sys.platform.startswith("win"),
        "winsound_available": False,
        "wave_synthesis_ok": False,
        "tier1_wav_support": False,
        "tier2_messagebeep_support": False,
        "tier3_beep_support": False,
    }

    try:
        import winsound
        capabilities["winsound_available"] = True
        capabilities["tier1_wav_support"] = hasattr(winsound, "PlaySound") and hasattr(winsound, "SND_MEMORY")
        capabilities["tier2_messagebeep_support"] = hasattr(winsound, "MessageBeep")
        capabilities["tier3_beep_support"] = hasattr(winsound, "Beep")
    except ImportError:
        pass

    try:
        wav = generate_beep_waveform(freq_hz=440, pulses=1, pulse_ms=50, volume=0.1)
        capabilities["wave_synthesis_ok"] = bool(wav and len(wav) > 44)
    except Exception:
        capabilities["wave_synthesis_ok"] = False

    return capabilities


def play_tone_pattern(
    pattern_name: str,
    risk_level: RiskLevel,
    freq_hz: int,
    pulses: int,
    pulse_ms: int,
    pause_ms: int,
    volume: float,
    burst_repeats: int = 1,
    burst_gap_ms: int = 200,
) -> bool:
    """Synthesizes and plays a specific alert pattern, reporting errors clearly."""
    pattern_label = f"[{pattern_name.upper()} ALERT]"
    rep_info = f" x {burst_repeats} bursts ({burst_gap_ms}ms gap) ~2.0s" if burst_repeats > 1 else ""
    print(f"\n{pattern_label} Frequency: {freq_hz} Hz | Pulses: {pulses} ({pulse_ms}ms on / {pause_ms}ms off){rep_info}")
    print(f"               Synthesizing 16-bit PCM RIFF WAV buffer at volume {int(volume * 100)}%...")

    try:
        custom_wav = generate_beep_waveform(
            freq_hz=freq_hz,
            pulses=pulses,
            pulse_ms=pulse_ms,
            pause_ms=pause_ms,
            volume=volume,
            burst_repeats=burst_repeats,
            burst_gap_ms=burst_gap_ms,
        )
    except Exception as exc:
        print(f"  [FAIL] Failed to synthesize waveform: {exc}", file=sys.stderr)
        return False

    print("  [AUDIO] Initiating playback through Windows active audio endpoint (speakers/headphones)...")
    success = play_audio_tone(
        risk_level=risk_level,
        warning_wav=custom_wav if risk_level == RiskLevel.WARNING else None,
        high_risk_wav=custom_wav if risk_level == RiskLevel.HIGH_RISK else None,
        warning_freq_hz=freq_hz,
        high_risk_freq_hz=freq_hz,
        blocking=True,
    )

    if success:
        print("  [OK] Playback successfully completed.")
        return True
    else:
        print("  [FAIL] Playback could not be initiated. Audio hardware may be disconnected or disabled.", file=sys.stderr)
        return False


def main() -> None:
    args = parse_args()
    vol = max(0.05, min(1.0, args.volume))

    print("=" * 74)
    print("  DriveGuard AI -- Standalone Laptop Audio Alert Verification")
    print("=" * 74)

    caps = diagnose_platform_capabilities()
    print(f"  Operating System:      {sys.platform} ({'Windows' if caps['is_windows'] else 'Non-Windows'})")
    print(f"  Winsound Available:    {'YES' if caps['winsound_available'] else 'NO'}")
    print(f"  WAV Synthesis:         {'YES (16-bit PCM RIFF)' if caps['wave_synthesis_ok'] else 'NO'}")
    print(f"  Tier 1 Endpoint Audio: {'SUPPORTED (winsound.PlaySound SND_MEMORY)' if caps['tier1_wav_support'] else 'UNSUPPORTED'}")
    print(f"  Tier 2 System Chime:   {'SUPPORTED (winsound.MessageBeep)' if caps['tier2_messagebeep_support'] else 'UNSUPPORTED'}")
    print(f"  Tier 3 Legacy Beep:    {'SUPPORTED (winsound.Beep)' if caps['tier3_beep_support'] else 'UNSUPPORTED'}")
    print("-" * 74)

    if not caps["winsound_available"]:
        print("  [WARN] Standard Windows sound interface (winsound) is unavailable.", file=sys.stderr)
        print("         This script is designed for Windows environments.", file=sys.stderr)
        if not caps["is_windows"]:
            sys.exit(1)

    tones_to_test = []
    if args.tone in ("warning", "all"):
        tones_to_test.append((
            "warning",
            RiskLevel.WARNING,
            850,    # freq_hz
            2,      # pulses (double beep)
            120,    # pulse_ms
            60,     # pause_ms
            1,      # burst_repeats
            60,     # burst_gap_ms
        ))
    if args.tone in ("high-risk", "all"):
        tones_to_test.append((
            "high-risk",
            RiskLevel.HIGH_RISK,
            1750,   # freq_hz
            3,      # pulses (triple beep)
            90,     # pulse_ms
            40,     # pause_ms
            4,      # burst_repeats (~2.0s)
            200,    # burst_gap_ms
        ))

    overall_success = True

    for rep in range(args.repeat):
        if args.repeat > 1:
            print(f"\n--- Repetition {rep + 1} of {args.repeat} ---")

        for name, r_level, freq, pulses, p_ms, pause_ms, b_reps, b_gap in tones_to_test:
            ok = play_tone_pattern(
                pattern_name=name,
                risk_level=r_level,
                freq_hz=freq,
                pulses=pulses,
                pulse_ms=p_ms,
                pause_ms=pause_ms,
                volume=vol,
                burst_repeats=b_reps,
                burst_gap_ms=b_gap,
            )
            if not ok:
                overall_success = False

            # Brief pause between consecutive tones
            time.sleep(args.delay)

    print("\n" + "=" * 74)
    if overall_success:
        print("  AUDIO PLAYBACK ROUTINE COMPLETED")
        print("  Verification checklist:")
        print("  1. WARNING Tone: Distinct two-beep burst (850 Hz, ~300ms).")
        print("  2. HIGH RISK Tone: Urgent repeated three-beep bursts (1750 Hz, 4 bursts, ~2.0 seconds).")
        print("  If you heard silence, check:")
        print("    - Laptop master volume is unmuted and set above 25%.")
        print("    - Windows Volume Mixer allows audio output for Python / Command Prompt.")
        print("    - Default playback audio device is your laptop speakers or connected headphones.")
    else:
        print("  [WARN] AUDIO PLAYBACK FAILED OR ENCOUNTERED HARDWARE ERRORS")
        print("  Please inspect system event logs and audio drivers.")
    print("=" * 74)

    if not overall_success:
        sys.exit(1)


if __name__ == "__main__":
    main()
