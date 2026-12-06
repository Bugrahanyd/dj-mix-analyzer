# DJ Mix Analyzer

A command-line tool that measures songs (tempo, musical key, loudness), scores which songs go well together, and joins two songs with a beat-matched DJ transition.
Pure Python + NumPy signal processing, no audio ML libraries; ffmpeg is used only for decoding, time-stretching and encoding.

> Built with Claude Code assistance. / Claude Code yardımıyla geliştirildi.

## English

### Commands
```bash
python mix.py analiz   songs/                      # BPM, key (Camelot), length, LUFS for every song
python mix.py eslestir songs/                      # 0-100 compatibility score for every pair + best play order
python mix.py mixle    songs/a.mp3 songs/b.mp3 --cikti out/a_b.mp3   # beat-matched transition
```

### How it works
- **Tempo**: spectral-flux onset envelope + autocorrelation, folded into a 78-160 BPM range.
- **Beat tracking**: dynamic programming (Ellis 2007). The downbeat is found by combining three cues: kick/bass hits (<150 Hz), harmonic change and snare energy (2-5 kHz) on beats 2 and 4.
- **Key**: chromagram matched against Krumhansl-Kessler major/minor profiles, mapped to the Camelot wheel (8A, 11B, ...).
- **Loudness**: EBU R128 / LUFS measurement; output is normalised to -14 LUFS with a -1 dBTP ceiling.
- **Score** = 0.4 × tempo match + 0.4 × key match + 0.2 × energy match. Every score line shows how it was computed. The best play order for the whole set is found by exhaustive search for up to 8 songs (greedy search from every start above that).
- **Transition**: song B is time-stretched to A's tempo with pitch preserved (ffmpeg rubberband, atempo fallback), beats are aligned, and over A's last 16-beat phrase the bass is handed over from A to B using a zero-phase low-pass split (FFT). The beat alignment error is printed; under 20 ms is inaudible.
- **Tests**: `test/sentetik_uret.py` generates copyright-free synthetic songs with known BPM and key, so the analysis can be checked against ground truth.

### Requirements
Python 3, NumPy, ffmpeg on PATH. Detailed Turkish guide: [docs/KULLANIM.md](docs/KULLANIM.md).

### My role
I wanted a tool to plan song sequences and quick DJ transitions for my own music projects. I set the requirements, listened to the results and decided the scoring weights and transition rules. The code was written together with Claude Code (AI coding assistant) under my direction.

## Türkçe

Şarkıların temposunu (BPM), tonunu (Camelot kodu) ve ses gücünü (LUFS) ölçer, hangi şarkının hangisiyle iyi gideceğini 0-100 arası puanlar ve iki şarkıyı vuruşları hizalı bir DJ geçişiyle tek dosyada birleştirir.

- Saf Python + NumPy sinyal işleme: spektral akı ve otokorelasyonla tempo, dinamik programlamayla vuruş takibi, Krumhansl-Kessler profilleriyle ton bulma.
- Puan = 0,4 × tempo + 0,4 × ton + 0,2 × enerji; her puanın hesabı yazılır.
- Geçişte B'nin temposu A'ya uydurulur (perde değişmez), son 16 vuruşta baslar el değiştirir, çıktı -14 LUFS'a normalize edilir.
- Test için BPM'i ve tonu bilinen telifsiz sentetik şarkılar üretilir.

### Benim rolüm
Kendi müzik işlerimde şarkı sırası ve hızlı geçiş planlamak için istedim. Gereksinimleri koydum, sonuçları dinleyip puan ağırlıklarına ve geçiş kurallarına karar verdim. Kod, benim yönlendirmemle Claude Code (YZ kod asistanı) ile birlikte yazıldı.
