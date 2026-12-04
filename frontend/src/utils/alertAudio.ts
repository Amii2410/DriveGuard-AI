class AlertAudioPlayer {
  private ctx: AudioContext | null = null;

  // Call synchronously from the monitoring button so browsers can unlock audio.
  unlock(): void {
    try {
      if (!this.ctx && typeof window !== 'undefined') {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (AudioCtx) this.ctx = new AudioCtx();
      }
      if (this.ctx?.state === 'suspended') void this.ctx.resume().catch(() => {});
    } catch {
      // Audio unavailable on this device.
    }
  }

  private playPattern(freq: number, pulse: number, gap: number, count: number, repeats: number, burstGap: number, volume: number): void {
    try {
      this.unlock();
      const ctx = this.ctx;
      if (!ctx) return;
      const start = ctx.currentTime;
      const burstDuration = count * pulse + (count - 1) * gap;
      for (let burst = 0; burst < repeats; burst++) {
        for (let i = 0; i < count; i++) {
          const on = start + burst * (burstDuration + burstGap) + i * (pulse + gap);
          const off = on + pulse;
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = 'sine';
          osc.frequency.setValueAtTime(freq, on);
          gain.gain.setValueAtTime(0, on);
          gain.gain.linearRampToValueAtTime(volume, on + 0.005);
          gain.gain.setValueAtTime(volume, off - 0.005);
          gain.gain.linearRampToValueAtTime(0, off);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.onended = () => { osc.disconnect(); gain.disconnect(); };
          osc.start(on);
          osc.stop(off);
        }
      }
    } catch {
      // Autoplay blocked or AudioContext unavailable.
    }
  }

  playWarningChime(): void {
    this.playPattern(850, 0.12, 0.06, 2, 1, 0, 0.18);
  }

  playHighRiskAlarm(): void {
    // Four triple-beep bursts: 4 × 350 ms + 3 × 200 ms = 2 seconds.
    this.playPattern(1750, 0.09, 0.04, 3, 4, 0.2, 0.27);
  }
}

export const alertAudio = new AlertAudioPlayer();
