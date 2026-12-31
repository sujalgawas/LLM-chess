// Zero-asset synthesized chess sound effects using the Web Audio API

let audioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  if (!audioCtx) {
    const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (Ctx) {
      audioCtx = new Ctx();
    }
  }
  if (audioCtx && audioCtx.state === "suspended") {
    void audioCtx.resume();
  }
  return audioCtx;
}

function playTone(
  freq: number,
  duration: number,
  type: OscillatorType = "triangle",
  gainPeak = 0.16,
  delay = 0
) {
  const ctx = getAudioContext();
  if (!ctx) return;

  const now = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();

  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  osc.frequency.exponentialRampToValueAtTime(Math.max(40, freq * 0.65), now + duration);

  gain.gain.setValueAtTime(0.001, now);
  gain.gain.linearRampToValueAtTime(gainPeak, now + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

  osc.connect(gain);
  gain.connect(ctx.destination);

  osc.start(now);
  osc.stop(now + duration + 0.01);
}

export function playMoveSound() {
  playTone(210, 0.075, "triangle", 0.18);
}

export function playCaptureSound() {
  playTone(320, 0.09, "sawtooth", 0.15);
  playTone(150, 0.08, "triangle", 0.14, 0.02);
}

export function playCastleSound() {
  playTone(200, 0.07, "triangle", 0.15, 0);
  playTone(260, 0.08, "triangle", 0.15, 0.07);
}

export function playCheckSound() {
  playTone(520, 0.12, "sine", 0.18, 0);
  playTone(390, 0.14, "triangle", 0.14, 0.06);
}

export function playGameOverSound() {
  playTone(440, 0.14, "triangle", 0.16, 0);
  playTone(349, 0.14, "triangle", 0.16, 0.12);
  playTone(293, 0.24, "triangle", 0.18, 0.24);
}
