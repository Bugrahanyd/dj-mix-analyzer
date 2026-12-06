"""Test icin telifsiz sentetik sarkilar uretir (davul + bas + akor).

python test/sentetik_uret.py [cikti_klasoru]
Bilinen BPM ve tonlarla dosya yazar; mix.py'nin bulduklariyla karsilastirmak icin.
"""
import os
import subprocess
import sys

import numpy as np

SR = 44100
NOTALAR = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# (dosya, bpm, kok nota, tur, kazanc_db, bicim)
PARCALAR = [
    ("sentetik_120_Am", 120, "A", "minor", 0, "wav"),
    ("sentetik_124_C", 124, "C", "major", -4, "mp3"),
    ("sentetik_126_Em", 126, "E", "minor", 0, "wav"),
    ("sentetik_100_Fsharp", 100, "F#", "major", -8, "wav"),
    ("sentetik_172_Dm", 172, "D", "minor", 0, "mp3"),
]


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def nota_sesi(f, sure, harmonik=6, zarf_dusus=3.0):
    t = np.arange(int(sure * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, harmonik + 1))
    zarf = np.minimum(1, t / 0.01) * np.exp(-zarf_dusus * t)
    return x * zarf


def davul(bpm, uzunluk, rng):
    out = np.zeros(uzunluk)
    vurus = 60 / bpm
    n = int(uzunluk / SR / vurus)
    t = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * t + 70 / 25 * (1 - np.exp(-25 * t)))) * np.exp(-12 * t)
    snare_t = np.arange(int(0.18 * SR)) / SR
    snare = rng.standard_normal(len(snare_t)) * np.exp(-25 * snare_t) * 0.5 \
        + np.sin(2 * np.pi * 190 * snare_t) * np.exp(-30 * snare_t) * 0.4
    hat_t = np.arange(int(0.05 * SR)) / SR
    hat = np.diff(rng.standard_normal(len(hat_t) + 1)) * np.exp(-80 * hat_t) * 0.15

    def ekle(ornek, bas):
        son = min(uzunluk, bas + len(ornek))
        out[bas:son] += ornek[:son - bas]

    for i in range(n):
        bas = int(i * vurus * SR)
        ekle(kick, bas)
        if i % 4 in (1, 3):
            ekle(snare, bas)
        ekle(hat, int((i + 0.5) * vurus * SR))
    return out


def uret(bpm, kok, tur, olcu=48, seed=0):
    rng = np.random.default_rng(seed)
    vurus = 60 / bpm
    uzunluk = int(olcu * 4 * vurus * SR)
    k = NOTALAR.index(kok)
    if tur == "major":  # I - IV - V - I
        akorlar = [(0, "maj"), (5, "maj"), (7, "maj"), (0, "maj")]
    else:               # i - iv - V - i (armonik minor)
        akorlar = [(0, "min"), (5, "min"), (7, "maj"), (0, "min")]
    akor = np.zeros(uzunluk)
    bas = np.zeros(uzunluk)
    for o in range(olcu):
        derece, nitelik = akorlar[o % 4]
        kok_midi = 48 + (k + derece) % 12  # C3-B3 arasi
        araliklar = [0, 4, 7] if nitelik == "maj" else [0, 3, 7]
        b0 = int(o * 4 * vurus * SR)
        olcu_sure = 4 * vurus
        for a in araliklar:
            s = nota_sesi(hz(kok_midi + a), olcu_sure, zarf_dusus=0.6) * 0.18
            akor[b0:b0 + len(s)] += s[:uzunluk - b0]
        for v in range(8):  # sekizlik bas
            s = nota_sesi(hz(kok_midi - 24), vurus / 2, harmonik=3, zarf_dusus=6) * 0.35
            bb = b0 + int(v * vurus / 2 * SR)
            if bb < uzunluk:
                bas[bb:bb + len(s)] += s[:uzunluk - bb]
    mono = davul(bpm, uzunluk, rng) * 0.8 + akor + bas
    stereo = np.stack([mono, mono], axis=1)
    return stereo / np.max(np.abs(stereo)) * 0.9


def main():
    hedef = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "sarkilar")
    os.makedirs(hedef, exist_ok=True)
    for i, (ad, bpm, kok, tur, kazanc, bicim) in enumerate(PARCALAR):
        ses = uret(bpm, kok, tur, seed=i) * 10 ** (kazanc / 20)
        kodek = ["-b:a", "192k"] if bicim == "mp3" else ["-c:a", "pcm_s16le"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                        *kodek, os.path.join(hedef, f"{ad}.{bicim}")],
                       input=ses.astype(np.float32).tobytes(), check=True)
        print(f"{ad}.{bicim}: {bpm} BPM, {kok} {tur}")


if __name__ == "__main__":
    main()
