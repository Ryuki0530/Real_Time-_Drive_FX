import argparse
import math
import sys
from dataclasses import dataclass

import numpy as np
import pygame
from scipy.io import wavfile


# ----------------------------
# DSP: waveshaping (drive) + simple tone (one-pole lowpass)
# ----------------------------

@dataclass
class Params:
    mode: str = "clean"      # clean / overdrive / distortion / fuzz
    drive: float = 6.0       # 歪み量（入力ゲイン）
    level: float = 0.9       # 出力レベル
    tone_hz: float = 6500.0  # ローパスのカットオフ（Hz）
    mix: float = 1.0         # 0=原音, 1=完全に歪み


class OnePoleLowpass:
    """
    y[n] = (1-a)*x[n] + a*y[n-1]
    a = exp(-2*pi*fc/fs)
    """
    def __init__(self, fs: int, channels: int, fc_hz: float):
        self.fs = fs
        self.channels = channels
        self.z = np.zeros((channels,), dtype=np.float32)
        self.set_fc(fc_hz)

    def set_fc(self, fc_hz: float):
        fc_hz = float(np.clip(fc_hz, 50.0, self.fs / 2 - 100.0))
        self.fc_hz = fc_hz
        self.a = float(math.exp(-2.0 * math.pi * fc_hz / self.fs))

    def process(self, x: np.ndarray) -> np.ndarray:
        """
        x: (N, C) float32
        """
        a = self.a
        z = self.z
        y = np.empty_like(x, dtype=np.float32)

        for c in range(self.channels):
            yc = z[c]
            xc = x[:, c]
            out = np.empty_like(xc, dtype=np.float32)
            for i in range(xc.shape[0]):
                yc = (1.0 - a) * xc[i] + a * yc
                out[i] = yc
            y[:, c] = out
            z[c] = yc

        self.z = z
        return y


def _soft_clip_tanh(x: np.ndarray, k: float) -> np.ndarray:
    y = np.tanh(k * x)
    norm = np.tanh(k) if k > 1e-6 else 1.0
    return y / norm


def _hard_clip(x: np.ndarray, thr: float) -> np.ndarray:
    thr = float(max(thr, 1e-6))
    return np.clip(x, -thr, thr) / thr


def _fuzz_squareish(x: np.ndarray) -> np.ndarray:
    eps = 1e-4
    return np.where(np.abs(x) < eps, x / eps, np.sign(x)).astype(np.float32)


def apply_drive(x: np.ndarray, p: Params) -> np.ndarray:
    """
    x: (N, C) float32 in [-1, 1]
    """
    dry = x
    pre = x * p.drive

    if p.mode == "clean":
        wet = pre
    elif p.mode == "overdrive":
        wet = _soft_clip_tanh(pre, k=1.0)
    elif p.mode == "distortion":
        wet = _hard_clip(pre, thr=0.35)
    elif p.mode == "fuzz":
        wet = _fuzz_squareish(pre)
    else:
        wet = pre

    y = (1.0 - p.mix) * dry + p.mix * wet
    y = y * p.level
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ----------------------------
# Audio helpers
# ----------------------------

def to_float32(audio: np.ndarray) -> np.ndarray:
    if audio.dtype == np.int16:
        return (audio.astype(np.float32) / 32768.0)
    if audio.dtype == np.int32:
        return (audio.astype(np.float32) / 2147483648.0)
    if audio.dtype == np.float32 or audio.dtype == np.float64:
        a = audio.astype(np.float32)
        m = float(np.max(np.abs(a)) + 1e-12)
        if m > 1.2:
            a = a / m
        return a
    raise ValueError(f"Unsupported wav dtype: {audio.dtype}")


def float32_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def ensure_stereo(x: np.ndarray) -> np.ndarray:
    """
    内部処理は B案として常にステレオ (N,2) に揃える
    """
    if x.ndim == 1:
        x = x[:, None]
    c = x.shape[1]
    if c == 1:
        return np.repeat(x, 2, axis=1)
    if c == 2:
        return x
    return x[:, :2]


def format_for_mixer(i16_stereo: np.ndarray, mixer_channels: int) -> np.ndarray:
    """
    ここが本丸：
    pygame.sndarray.make_sound に渡す配列形状を、mixer_channels に絶対一致させる。

    - mixer_channels == 1 -> (N,)  必ず1次元
    - mixer_channels == 2 -> (N,2) 必ず2次元
    """
    if mixer_channels == 1:
        # (N,2) -> (N,)
        s = i16_stereo.astype(np.int32)
        mono = ((s[:, 0] + s[:, 1]) // 2).astype(np.int16)
        return mono  # 1次元 (N,)
    elif mixer_channels == 2:
        # 念のため shape を保証
        if i16_stereo.ndim != 2 or i16_stereo.shape[1] != 2:
            if i16_stereo.ndim == 1:
                return np.stack([i16_stereo, i16_stereo], axis=1).astype(np.int16)
            return i16_stereo[:, :2].astype(np.int16)
        return i16_stereo
    else:
        # 3ch以上は基本レア。とりあえず複製して対応（雑だけど落ちない）
        if i16_stereo.ndim == 1:
            base = np.stack([i16_stereo, i16_stereo], axis=1)
        else:
            base = i16_stereo
        reps = [base[:, 0]] * mixer_channels
        return np.stack(reps, axis=1).astype(np.int16)


def chunk_to_sound(i16_stereo: np.ndarray, mixer_channels: int) -> pygame.mixer.Sound:
    arr = format_for_mixer(i16_stereo, mixer_channels)
    arr = np.ascontiguousarray(arr)
    # デバッグ表示（最初の数回だけ）
    return pygame.sndarray.make_sound(arr)


# ----------------------------
# Main
# ----------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Realtime Drive FX WAV Player (clean/overdrive/distortion/fuzz)")
    ap.add_argument("wav_path", help="Input WAV path")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--drive", type=float, default=6.0)
    ap.add_argument("--tone", type=float, default=6500.0)
    ap.add_argument("--mix", type=float, default=1.0)
    ap.add_argument("--level", type=float, default=0.9)
    return ap.parse_args()


def main():
    args = parse_args()

    fs, audio = wavfile.read(args.wav_path)
    a = to_float32(audio)
    a = ensure_stereo(a)  # (N,2) に統一（B案）
    internal_channels = 2

    chunk = int(max(256, args.chunk))

    pygame.init()

    # すでにmixerが別設定で初期化されてると変更が効かないので強制再初期化
    try:
        if pygame.mixer.get_init() is not None:
            pygame.mixer.quit()
    except Exception:
        pass

    # 「2chで欲しい」という希望は出すが、実際に何chになったかはget_init()を信じる
    pygame.mixer.init(frequency=fs, size=-16, channels=2, buffer=chunk)
    init_info = pygame.mixer.get_init()
    if init_info is None:
        raise RuntimeError("pygame mixer init failed (get_init() returned None)")

    mixer_freq, mixer_format, mixer_channels = init_info
    print(f"[mixer] freq={mixer_freq}, format={mixer_format}, channels={mixer_channels}")

    pygame.display.set_caption("Drive FX Player")
    screen = pygame.display.set_mode((740, 130))
    font = pygame.font.Font(None, 24)

    p = Params(
        mode="clean",
        drive=float(args.drive),
        tone_hz=float(args.tone),
        mix=float(np.clip(args.mix, 0.0, 1.0)),
        level=float(np.clip(args.level, 0.0, 1.0)),
    )
    tone = OnePoleLowpass(fs=fs, channels=internal_channels, fc_hz=p.tone_hz)

    idx = 0
    N = a.shape[0]
    ch = pygame.mixer.Channel(0)

    def render_status():
        screen.fill((15, 15, 18))
        lines = [
            f"mixer_ch: {mixer_channels}   mode: {p.mode}   drive: {p.drive:.2f}   tone: {p.tone_hz:.0f} Hz   mix: {p.mix:.2f}   level: {p.level:.2f}",
            "keys: 0 clean | 1 overdrive | 2 distortion | 3 fuzz | -= drive down/up | [ ] tone down/up | ESC quit",
        ]
        y = 20
        for s in lines:
            surf = font.render(s, True, (230, 230, 235))
            screen.blit(surf, (15, y))
            y += 28
        pygame.display.flip()

    def make_next_sound() -> pygame.mixer.Sound | None:
        nonlocal idx
        if idx >= N:
            return None
        end = min(N, idx + chunk)

        x = a[idx:end, :].astype(np.float32)  # (N,2)
        y = apply_drive(x, p)                 # (N,2)
        y = tone.process(y)                   # (N,2)
        out_i16 = float32_to_int16(y)         # (N,2) int16

        # ここで「必ず」mixerに合わせる
        snd = chunk_to_sound(out_i16, mixer_channels=mixer_channels)
        idx = end
        return snd

    first = make_next_sound()
    if first is None:
        print("Empty audio?")
        return
    ch.play(first)

    clock = pygame.time.Clock()
    render_status()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_0:
                    p.mode = "clean"
                elif ev.key == pygame.K_1:
                    p.mode = "overdrive"
                elif ev.key == pygame.K_2:
                    p.mode = "distortion"
                elif ev.key == pygame.K_3:
                    p.mode = "fuzz"
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    p.drive = max(0.1, p.drive - 0.5)
                elif ev.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    p.drive = min(50.0, p.drive + 0.5)
                elif ev.key == pygame.K_LEFTBRACKET:
                    p.tone_hz = max(200.0, p.tone_hz * 0.85)
                    tone.set_fc(p.tone_hz)
                elif ev.key == pygame.K_RIGHTBRACKET:
                    p.tone_hz = min(fs / 2 - 200.0, p.tone_hz * 1.15)
                    tone.set_fc(p.tone_hz)

                render_status()

        if ch.get_queue() is None:
            nxt = make_next_sound()
            if nxt is not None:
                ch.queue(nxt)

        if not ch.get_busy() and idx >= N:
            running = False

        clock.tick(200)

    pygame.quit()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Error:", e, file=sys.stderr)
        sys.exit(1)
