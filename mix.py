"""mix.py - sarkilarin uyumunu olcer, puanlar ve DJ gecisiyle birlestirir.

Komutlar:
  python mix.py analiz   <klasor>
  python mix.py eslestir <klasor>
  python mix.py mixle    <a> <b> --cikti x.mp3

Sadece numpy + ffmpeg kullanir (ikisi de ucretsiz).
Tempo/vurus/ton olcumu kardes arac mixle.py'deki yontemlerin ayni:
spektral aki + otokorelasyon (tempo), Ellis 2007 dinamik programlama (vurus),
Krumhansl-Kessler profilleri (ton). Buraya kopyalandi ki iki arac birbirine bagli olmasin.
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RATE = 44100
HOP = 512
NFFT = 2048
FRAME_RATE = RATE / HOP
HEDEF_LUFS = -14.0  # Spotify/YouTube normalizasyon seviyesi
TEPE_DB = -1.0      # true peak tavani
SES_UZANTILARI = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".wma"}

NOTALAR = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CAMELOT_MAJOR = {"B": "1B", "F#": "2B", "C#": "3B", "G#": "4B", "D#": "5B", "A#": "6B",
                 "F": "7B", "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B"}
CAMELOT_MINOR = {"G#": "1A", "D#": "2A", "A#": "3A", "F": "4A", "C": "5A", "G": "6A",
                 "D": "7A", "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A"}
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


# ------------------------------------------------------------------ ses giris/cikis
def ffmpeg():
    yol = os.environ.get("FFMPEG_PATH") or shutil.which("ffmpeg")
    if not yol:
        sys.exit("HATA: ffmpeg bulunamadi. 'winget install Gyan.FFmpeg' ile kurun (ucretsiz).")
    return yol


def ham_giris():
    return [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-i", "-"]


def oku(yol):
    """Her formati ffmpeg ile (ornek, 2) float32 diziye cevirir."""
    ham = subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(yol), "-vn",
                          "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"], check=True, capture_output=True).stdout
    return np.frombuffer(ham, dtype=np.float32).reshape(-1, 2).copy()


def loudnorm_olc(ses):
    """ffmpeg loudnorm olcumu: input_i (LUFS), input_tp, ... sozlugu."""
    giris = [x if x != "error" else "info" for x in ham_giris()]  # json "info" seviyesinde yazilir
    r = subprocess.run(giris + ["-af", f"loudnorm=I={HEDEF_LUFS}:TP={TEPE_DB}:LRA=11:print_format=json",
                                      "-f", "null", "-"],
                       input=ses.astype(np.float32).tobytes(), capture_output=True)
    metin = r.stderr.decode("utf-8", "replace")
    return json.loads(metin[metin.rindex("{"):metin.rindex("}") + 1])


def lufs(ses):
    deger = float(loudnorm_olc(ses)["input_i"])
    return deger if np.isfinite(deger) else -70.0


def gerdir(ses, oran):
    """Tempoyu 'oran' kadar degistirir, perde korunur (ffmpeg rubberband; yoksa atempo)."""
    if abs(oran - 1) < 1e-4:
        return ses.copy()
    for filtre in (f"rubberband=tempo={oran:.6f}:transients=crisp:pitchq=quality", f"atempo={oran:.6f}"):
        r = subprocess.run(ham_giris() + ["-af", filtre, "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"],
                           input=ses.astype(np.float32).tobytes(), capture_output=True)
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2).copy()
    sys.exit("HATA: ffmpeg tempo degistiremedi.")


def normalize_ve_kaydet(ses, cikti):
    """Iki gecisli loudnorm: -14 LUFS, -1 dBTP. Uzantiya gore mp3/wav/flac."""
    o = loudnorm_olc(ses)
    filtre = (f"loudnorm=I={HEDEF_LUFS}:TP={TEPE_DB}:LRA=11:measured_I={o['input_i']}:measured_TP={o['input_tp']}"
              f":measured_LRA={o['input_lra']}:measured_thresh={o['input_thresh']}:offset={o['target_offset']}"
              f":linear=true")
    kodek = {".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"], ".flac": ["-c:a", "flac"],
             ".wav": ["-c:a", "pcm_s16le"]}.get(os.path.splitext(cikti)[1].lower(), [])
    klasor = os.path.dirname(os.path.abspath(cikti))
    os.makedirs(klasor, exist_ok=True)
    filtre += ",alimiter=limit=0.75:level=false"  # -2.5 dBFS ornek tavani: mp3 kodlamasi -1 dBTP ustune tasirmasin
    subprocess.run(ham_giris() + ["-af", filtre, "-ar", str(RATE), *kodek, cikti],
                   input=np.clip(ses, -4, 4).astype(np.float32).tobytes(), check=True, capture_output=True)


# ------------------------------------------------------------------ olcum (mixle.py ile ayni yontem)
def spektrogram(ses):
    """5 kHz'e kadar genlikler, kare x kutu."""
    mono = ses.mean(1) if ses.ndim == 2 else ses
    if len(mono) < NFFT:
        mono = np.pad(mono, (0, NFFT - len(mono)))
    kareler = np.lib.stride_tricks.sliding_window_view(mono, NFFT)[::HOP]
    pencere = np.hanning(NFFT).astype(np.float32)
    ust = int(5000 * NFFT / RATE)
    parcalar = [np.abs(np.fft.rfft(kareler[i:i + 2048] * pencere, axis=1))[:, :ust].astype(np.float32)
                for i in range(0, len(kareler), 2048)]
    return np.concatenate(parcalar)


def onset_zarfi(genlik):
    log_g = np.log1p(genlik * 10)
    aki = np.maximum(np.diff(log_g, axis=0, prepend=log_g[:1]), 0).sum(1)
    return aki / (aki.std() + 1e-8)


def tempo_tahmin(zarf):
    """Otokorelasyon + tarak: periyot L icin ac(L)+ac(2L)+ac(3L)+ac(4L) toplanir.
    Gercek vurus periyodu katlarinda da tepe verir; 3:2 gibi yanlis tempolar elenir."""
    merkez = zarf - zarf.mean()
    boy = 2 ** int(np.ceil(np.log2(len(merkez) * 2)))
    spektrum = np.fft.rfft(merkez, boy)
    kor = np.fft.irfft(spektrum * np.conj(spektrum))[:len(merkez)]
    kor = np.maximum(kor / (kor[0] + 1e-9), 0)
    alt = max(2, int(FRAME_RATE * 60 / 200))
    ust = int(FRAME_RATE * 60 / 60)
    gecikme = np.arange(alt, ust)
    tepe = np.maximum.reduce([np.roll(kor, -1), kor, np.roll(kor, 1)])  # +-1 kare tolerans
    tarak = np.zeros(len(gecikme))
    for k in (1, 2, 3, 4):
        idx = gecikme * k
        tarak += np.where(idx < len(tepe) - 1, tepe[np.minimum(idx, len(tepe) - 1)], 0)
    bpm = 60 * FRAME_RATE / gecikme
    on_bilgi = np.exp(-0.5 * (np.log2(bpm / 115) / 0.8) ** 2)
    en = gecikme[np.argmax(tarak * on_bilgi)]
    sol, orta, sag = kor[en - 1:en + 2]
    egri = sol - 2 * orta + sag
    ince = en + (0.5 * (sol - sag) / egri if egri < 0 else 0)
    return 60 * FRAME_RATE / ince


def vurus_takip(zarf, tempo):
    """Ellis 2007 dinamik programlama: vurus yerleri (kare)."""
    periyot = FRAME_RATE * 60 / tempo
    gecikme = np.arange(max(1, round(periyot / 2)), round(periyot * 2) + 1)
    ceza = -100 * np.log(gecikme / periyot) ** 2
    n = len(zarf)
    skor = zarf.astype(np.float64).copy()
    onceki = np.full(n, -1)
    for k in range(gecikme[-1], n):
        secenek = skor[k - gecikme] + ceza
        s = int(np.argmax(secenek))
        if secenek[s] > 0:
            skor[k] += secenek[s]
            onceki[k] = k - gecikme[s]
    kuyruk = max(0, n - int(periyot * 2))
    yer = kuyruk + int(np.argmax(skor[kuyruk:]))
    vur = []
    while yer >= 0:
        vur.append(yer)
        yer = onceki[yer]
    return np.array(vur[::-1])


def olcu_fazi(vur, genlik):
    """Olcunun ilk vurusu, dort vurustan hangisi? Uc ipucu toplanir (her biri 4 faz arasinda z-puani):
    - kick/bas darbesi (150 Hz alti) olcu basinda guclu olur,
    - akor degisimi (armonik yenilik) cogunlukla olcu basinda olur,
    - trampet (2-5 kHz) 2. ve 4. vurusta olur; 1. ve 3.'te zayiftir."""
    if len(vur) < 8:
        return 0
    frek = np.arange(genlik.shape[1]) * RATE / NFFT
    bas = onset_zarfi(genlik[:, frek < 150])
    tiz = onset_zarfi(genlik[:, (frek > 2000) & (frek < 5000)])

    def tepe(z, v):
        return z[max(0, v - 2):v + 3].max() if v < len(z) else 0.0

    bas_v = np.array([tepe(bas, v) for v in vur])
    tiz_v = np.array([tepe(tiz, v) for v in vur])
    orta = genlik[:, (frek > 65) & (frek < 2000)]
    kesitler = [np.log1p(orta[vur[i]:vur[i + 1]].mean(0) * 10) for i in range(len(vur) - 1)]
    yenilik = [0.0] + [1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
                       for a, b in zip(kesitler[:-1], kesitler[1:])]
    yenilik = np.array(yenilik + [0.0])

    def faz_ort(x):
        return np.array([x[f::4].mean() for f in range(4)])

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)

    bas_f, yen_f, tiz_f = faz_ort(bas_v), faz_ort(yenilik), faz_ort(tiz_v)
    arka = np.array([tiz_f[(f + 1) % 4] + tiz_f[(f + 3) % 4] - tiz_f[f] - tiz_f[(f + 2) % 4] for f in range(4)])
    return int(np.argmax(z(bas_f) + z(yen_f) + 0.5 * z(arka)))


def vurus_basa_uzat(vur, periyot):
    """Takipci ilk vuruslari kacirdiysa, ayni aralikla geriye dogru tamamlar."""
    ekle = []
    v = vur[0] - periyot
    while v >= 0:
        ekle.append(int(round(v)))
        v -= periyot
    return np.concatenate([np.array(ekle[::-1], dtype=int), vur]) if ekle else vur


def medyan_suz(x, boy, eksen):
    """x'in 'eksen' boyunca kayan medyani (boy tek sayi)."""
    yari = boy // 2
    pad = [(0, 0), (0, 0)]
    pad[eksen] = (yari, yari)
    xp = np.pad(x, pad, mode="edge")
    sonuc = np.empty_like(x)
    for bas in range(0, x.shape[0], 1024):  # bellek icin parca parca
        son = min(x.shape[0], bas + 1024)
        if eksen == 0:
            pencere = np.lib.stride_tricks.sliding_window_view(xp[bas:son + 2 * yari], boy, axis=0)
        else:
            pencere = np.lib.stride_tricks.sliding_window_view(xp[bas:son], boy, axis=1)
        sonuc[bas:son] = np.median(pencere, axis=-1)
    return sonuc


def kroma(ses):
    """Ton icin 12 notalik profil.
    - Ayri, ince cozunurluklu spektrum (16384 nokta, 2.7 Hz): bas notalari da ayrilsin.
    - HPSS (zamanda duz = armonik, frekansta duz = vurmali): kick/snare tonu bozmasin.
    - Harmonik telafisi: her notanin 3. (oktav+besli) ve 5. (iki oktav+ucluden) harmonigi
      kendinden 19 ve 28 yarim ton asagidaki notadan gelir; o kadari dusulur.
      Yoksa tonun besli derecesi (C yerine G) one cikar."""
    n_fft, hop = 16384, 4096
    mono = ses.mean(1) if ses.ndim == 2 else ses
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    frek = np.fft.rfftfreq(n_fft, 1 / RATE)
    ust_kutu = int(2200 * n_fft / RATE)
    pencere = np.hanning(n_fft).astype(np.float32)
    kareler = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    genlik = np.concatenate([np.abs(np.fft.rfft(kareler[i:i + 256] * pencere, axis=1))[:, :ust_kutu]
                             for i in range(0, len(kareler), 256)]).astype(np.float32)
    armonik = medyan_suz(genlik, 9, 0)
    vurmali = medyan_suz(genlik, 31, 1)
    genlik = genlik * (armonik >= vurmali)
    # yarim ton kutulari: MIDI 36 (C2, 65 Hz) .. 96 (C7, 2093 Hz)
    midi = np.full(ust_kutu, -1)
    gecerli = frek[:ust_kutu] > 0
    midi[gecerli] = np.round(69 + 12 * np.log2(frek[:ust_kutu][gecerli] / 440)).astype(int)
    notalar = np.arange(36, 97)
    X = np.stack([genlik[:, midi == m].max(1) if np.any(midi == m) else np.zeros(len(genlik))
                  for m in notalar], axis=1)
    S = X.copy()
    S[:, 19:] -= 0.5 * X[:, :-19]
    S[:, 28:] -= 0.3 * X[:, :-28]
    S = np.log1p(np.maximum(S, 0) * 10)
    profil = np.zeros(12)
    for i, m in enumerate(notalar):
        profil[m % 12] += S[:, i].sum()
    return profil


def ton_bul(ses):
    profil = kroma(ses)
    sonuc = []
    for tur, sablon in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        for kok in range(12):
            sonuc.append((float(np.corrcoef(profil, np.roll(sablon, kok))[0, 1]), kok, tur))
    r, kok, tur = max(sonuc)
    nota = NOTALAR[kok]
    return nota + ("" if tur == "major" else "m"), (CAMELOT_MAJOR if tur == "major" else CAMELOT_MINOR)[nota], r


def vurus_bpm(vur):
    """Vurus sirasina dogru egim: kare cozunurlugunden (11.6 ms) daha hassas BPM."""
    if len(vur) < 3:
        return 0.0
    d = np.diff(vur).astype(float)
    egim = float(d[np.abs(d / np.median(d) - 1) < 0.15].mean())
    for _ in range(3):  # atlanan vurus olsa da sira numarasi dogru kalsin
        sira = np.round((vur - vur[0]) / egim)
        egim = float(np.polyfit(sira, vur, 1)[0])
    return 60 * FRAME_RATE / egim


def vuruslar(ses, genlik=None):
    """(bpm, vurus_ornekleri, olcu_fazi, tempo_oynakligi)"""
    genlik = spektrogram(ses) if genlik is None else genlik
    zarf = onset_zarfi(genlik)
    vur = vurus_takip(zarf, tempo_tahmin(zarf))
    bpm = vurus_bpm(vur)
    vur = vurus_basa_uzat(vur, 60 * FRAME_RATE / bpm)
    faz = olcu_fazi(vur, genlik)
    araliklar = np.diff(vur)
    oynak = float(araliklar.std() / araliklar.mean()) if len(araliklar) > 1 else 1.0
    return bpm, vur * HOP + NFFT // 2, faz, oynak  # kare zamani = pencere ortasi


def tempo_katla(bpm, alt=78.0, ust=160.0):
    """Yarim/cift tempo belirsizligini 78-160 araligina katlar."""
    while 0 < bpm < alt:
        bpm *= 2
    while bpm >= ust:
        bpm /= 2
    return bpm


def analiz_et(yol):
    ses = oku(yol)
    genlik = spektrogram(ses)
    bpm, _, _, oynak = vuruslar(ses, genlik)
    ton, camelot, guven = ton_bul(ses)
    return {
        "dosya": os.path.basename(yol),
        "bpm": round(tempo_katla(bpm), 1),
        "ton": ton,
        "camelot": camelot,
        "ton_guven": round(guven, 2),
        "tempo_oynak": round(oynak, 3),
        "sure": round(len(ses) / RATE, 1),
        "lufs": round(lufs(ses), 1),
    }


def ses_dosyalari(klasor):
    if not os.path.isdir(klasor):
        sys.exit(f"HATA: klasor yok: {klasor}")
    dosyalar = sorted(os.path.join(klasor, f) for f in os.listdir(klasor)
                      if os.path.splitext(f)[1].lower() in SES_UZANTILARI)
    if not dosyalar:
        sys.exit(f"HATA: {klasor} icinde ses dosyasi yok.")
    return dosyalar


def analiz_onbellekli(klasor):
    """Sonuclar klasordeki .mix-analiz.json'da saklanir; dosya degismedikce tekrar olculmez."""
    onbellek_yolu = os.path.join(klasor, ".mix-analiz.json")
    try:
        with open(onbellek_yolu, encoding="utf-8") as f:
            onbellek = json.load(f)
    except (OSError, ValueError):
        onbellek = {}
    sonuc = []
    for yol in ses_dosyalari(klasor):
        anahtar = f"{os.path.basename(yol)}|{os.path.getsize(yol)}|{int(os.path.getmtime(yol))}"
        if anahtar not in onbellek:
            print(f"  olculuyor: {os.path.basename(yol)}", file=sys.stderr, flush=True)
            onbellek[anahtar] = analiz_et(yol)
        sonuc.append(dict(onbellek[anahtar], yol=yol))
    try:
        with open(onbellek_yolu, "w", encoding="utf-8") as f:
            json.dump(onbellek, f, ensure_ascii=False, indent=1)
    except OSError:
        pass
    return sonuc


def sure_yaz(sn):
    return f"{int(sn // 60)}:{int(sn % 60):02d}"


# ------------------------------------------------------------------ puanlama
def ton_puani(c1, c2):
    n1, h1, n2, h2 = int(c1[:-1]), c1[-1], int(c2[:-1]), c2[-1]
    d = min((n1 - n2) % 12, (n2 - n1) % 12)
    ayni = h1 == h2
    if d == 0:
        return (100, "ayni ton") if ayni else (90, "major/minor esi")
    if d == 1:
        return (90, "komsu") if ayni else (60, "capraz komsu")
    if d == 2 and ayni:
        return 60, "enerji sicramasi +2"
    return max(0, 40 - 10 * (d - 2) - (0 if ayni else 10)), f"uzak, {d} adim"


def bpm_puani(b1, b2):
    """B'nin A'ya esnetilecegi yuzde; yarim/cift tempo da denenir (10 puan ceza)."""
    en = None
    for k, ceza in ((1.0, 0), (2.0, 10), (0.5, 10)):
        yuzde = abs(b2 * k / b1 - 1) * 100
        p = 100 - 3 * yuzde if yuzde <= 6 else max(0.0, 82 - 8.2 * (yuzde - 6))
        aday = (max(0.0, p - ceza), yuzde, k)
        if en is None or aday[0] > en[0]:
            en = aday
    p, yuzde, k = en
    return p, f"%{yuzde:.1f}" + {1.0: "", 2.0: " cift tempo", 0.5: " yarim tempo"}[k]


def enerji_puani(l1, l2):
    fark = abs(l1 - l2)
    return max(0.0, 100 - 10 * fark), f"{fark:.1f} LU"


def cift_puani(a, b):
    pb, eb = bpm_puani(a["bpm"], b["bpm"])
    pt, et = ton_puani(a["camelot"], b["camelot"])
    pe, ee = enerji_puani(a["lufs"], b["lufs"])
    toplam = 0.4 * pb + 0.4 * pt + 0.2 * pe
    satir = (f"0.4 x BPM {pb:.0f} ({eb}) + 0.4 x Ton {pt:.0f} ({a['camelot']}->{b['camelot']} {et})"
             f" + 0.2 x Enerji {pe:.0f} ({ee}) = {toplam:.0f}")
    return toplam, satir


def en_iyi_sira(n, puan):
    toplam = lambda s: sum(puan[s[i]][s[i + 1]] for i in range(len(s) - 1))  # noqa: E731
    if n <= 8:
        en = max(itertools.permutations(range(n)), key=toplam)
        return list(en), toplam(en)
    en_sira = None
    for bas in range(n):  # cok parca: her baslangictan acgozlu
        sira, kalan = [bas], set(range(n)) - {bas}
        while kalan:
            j = max(kalan, key=lambda x: puan[sira[-1]][x])
            sira.append(j)
            kalan.remove(j)
        if en_sira is None or toplam(sira) > toplam(en_sira):
            en_sira = sira
    return en_sira, toplam(en_sira)


# ------------------------------------------------------------------ komutlar
def komut_analiz(args):
    parcalar = analiz_onbellekli(args.klasor)
    gen = max(5, max(len(p["dosya"]) for p in parcalar))
    print(f"{'Dosya':<{gen}}  {'BPM':>6}  {'Ton':<4} {'Camelot':<7} {'Sure':>6}  {'LUFS':>6}")
    print("-" * (gen + 40))
    for p in parcalar:
        uyari = "  (tempo oynak)" if p["tempo_oynak"] > 0.03 else ""
        uyari += "  (ton belirsiz)" if p["ton_guven"] < 0.6 else ""
        print(f"{p['dosya']:<{gen}}  {p['bpm']:>6.1f}  {p['ton']:<4} {p['camelot']:<7} "
              f"{sure_yaz(p['sure']):>6}  {p['lufs']:>6.1f}{uyari}")
    print("\nBPM 78-160 arasina katlanir (85 cikan sarki 170 da sayilabilir). LUFS: ortalama ses gucu, -14 = Spotify.")


def komut_eslestir(args):
    parcalar = analiz_onbellekli(args.klasor)
    n = len(parcalar)
    if n < 2:
        sys.exit("Eslestirmek icin en az 2 sarki gerekli.")
    puan = [[0.0] * n for _ in range(n)]
    satir = [[""] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                puan[i][j], satir[i][j] = cift_puani(parcalar[i], parcalar[j])
    print("Cift uyum puanlari (0-100):")
    for p, i, j in sorted(((puan[i][j], i, j) for i in range(n) for j in range(i + 1, n)), reverse=True):
        print(f"  {p:5.0f}  {parcalar[i]['dosya']}  <->  {parcalar[j]['dosya']}")
        print(f"         {satir[i][j]}")
    sira, toplam = en_iyi_sira(n, puan)
    print("\nOnerilen sira (DJ seti):")
    for k, idx in enumerate(sira):
        p = parcalar[idx]
        ek = "" if k == 0 else f"   <- gecis {puan[sira[k - 1]][idx]:.0f}"
        print(f"  {k + 1}. {p['dosya']}  ({p['bpm']:.0f} BPM, {p['camelot']}){ek}")
    print(f"Ortalama gecis puani: {toplam / (n - 1):.0f}")
    print("\nPuan = 0.4 x BPM + 0.4 x Ton + 0.2 x Enerji.  BPM: %0-6 fark 100->82, sonra hizla 0'a;"
          " Ton: ayni 100, komsu ya da A<->B 90, +-2 60, uzak <=40;  Enerji: her 1 LU fark -10.")


def bas_ayir(ses, kesim=180.0):
    """(bas, ust): sifir fazli Butterworth (8. derece genlik egrisi), FFT ile."""
    n = len(ses)
    boy = 1 << int(np.ceil(np.log2(n + 1)))
    spektrum = np.fft.rfft(ses, boy, axis=0)
    frek = np.fft.rfftfreq(boy, 1 / RATE)
    kazanc = 1 / np.sqrt(1 + (frek / kesim) ** 8)
    bas = np.fft.irfft(spektrum * kazanc[:, None], boy, axis=0)[:n].astype(np.float32)
    return bas, (ses - bas).astype(np.float32)


def dilim(x, bas, n):
    p = x[max(0, bas):bas + n]
    if bas < 0:
        p = np.vstack([np.zeros((-bas, 2), np.float32), p])
    if len(p) < n:
        p = np.vstack([p, np.zeros((n - len(p), 2), np.float32)])
    return p


def komut_mixle(args):
    gv = args.gecis_vurus
    print("A ve B okunuyor...", flush=True)
    a, b = oku(args.a), oku(args.b)

    # 1) ses gucunu esitle (ikisi -14 LUFS)
    la, lb = lufs(a), lufs(b)
    a *= 10 ** ((HEDEF_LUFS - la) / 20)
    b *= 10 ** ((HEDEF_LUFS - lb) / 20)

    # 2) tempolar; yarim/cift tempo icin B'yi en az esneten carpan
    bpm_a, vur_a, faz_a, _ = vuruslar(a)
    bpm_b, _, _, _ = vuruslar(b)
    k = min((1.0, 2.0, 0.5), key=lambda c: abs(np.log(bpm_b * c / bpm_a)))
    oran = bpm_a / (bpm_b * k)
    print(f"A: {bpm_a:.2f} BPM, {la:.1f} LUFS   B: {bpm_b:.2f} BPM, {lb:.1f} LUFS"
          + ("" if k == 1 else f" (x{k:g} sayildi)"))
    print(f"B'nin temposu x{oran:.4f} (%{(oran - 1) * 100:+.1f}) degisecek, perde ayni kalacak.")
    if abs(oran - 1) > 0.08:
        print("  UYARI: %8'den fazla esnetme; ses yapay duyulabilir.")

    # 3) B'yi A temposuna esnet, vuruslarini yeniden bul
    b = gerdir(b, oran)
    bpm_b2, vur_b, faz_b, _ = vuruslar(b)
    print(f"Esnetilmis B: {bpm_b2:.2f} BPM (A ile fark %{abs(bpm_b2 * k / bpm_a - 1) * 100:.2f})")
    if len(vur_a) < gv + 8 or len(vur_b) < gv + 8:
        sys.exit("HATA: yeterli vurus bulunamadi / parca cok kisa.")

    # 4) gecis yeri: A'da olcu basindan sayilan 16'lik cumlelere hizali son tam cumle
    if args.a_cikis is not None:
        i_a = int(np.argmin(np.abs(vur_a / RATE - args.a_cikis)))
    else:
        i_a = len(vur_a) - 1 - gv
    i_a = max(faz_a, i_a - ((i_a - faz_a) % gv))
    i_b = faz_b  # B'nin ilk olcu basi
    if args.b_giris is not None:
        j = int(np.argmin(np.abs(vur_b / RATE - args.b_giris)))
        i_b = max(faz_b, j - ((j - faz_b) % 4))
    bas_a, bas_b = int(vur_a[i_a]), int(vur_b[i_b])
    uzun = int(vur_a[min(i_a + gv, len(vur_a) - 1)]) - bas_a
    print(f"Gecis: A {bas_a / RATE:.2f} sn (vurus {i_a}) -> B {bas_b / RATE:.2f} sn (vurus {i_b}), "
          f"{gv} vurus = {uzun / RATE:.1f} sn")
    # hizalama kontrolu: gecis boyunca her B vurusunun en yakin A vurusuna uzakligi
    b_kayik = vur_b[(vur_b >= bas_b) & (vur_b <= bas_b + uzun)] - bas_b + bas_a
    a_pen = vur_a[(vur_a >= bas_a - RATE) & (vur_a <= bas_a + uzun + RATE)]
    if len(b_kayik) and len(a_pen):
        sapma = np.array([np.min(np.abs(a_pen - x)) for x in b_kayik]) / RATE * 1000
        print(f"Vurus hizalama: ortalama {sapma.mean():.1f} ms, en kotu {sapma.max():.1f} ms "
              f"({'iyi' if sapma.max() < 20 else 'kulakla kontrol et'}; 20 ms alti duyulmaz)")

    # 5) bas degisimli gecis
    #    ilk yari: B'nin ustleri (tiz+orta) sessizce girer, bas A'da
    #    tam ortada (8. vurus, olcu basi): baslar el degistirir
    #    ikinci yari: A'nin ustleri cikar
    baglam = RATE  # filtre kenar etkisine karsi 1 sn pay
    a_bas, a_ust = bas_ayir(dilim(a, bas_a - baglam, uzun + 2 * baglam))
    b_bas, b_ust = bas_ayir(dilim(b, bas_b - baglam, uzun + 2 * baglam))
    kes = slice(baglam, baglam + uzun)
    a_bas, a_ust, b_bas, b_ust = a_bas[kes], a_ust[kes], b_bas[kes], b_ust[kes]
    t = np.arange(uzun) / uzun
    b_ust_g = np.sin(0.5 * np.pi * np.clip(t / 0.5, 0, 1))
    a_ust_g = np.cos(0.5 * np.pi * np.clip((t - 0.5) / 0.5, 0, 1))
    takas = int(vur_a[i_a + gv // 2]) - bas_a
    rampa = int(0.03 * RATE)  # 30 ms, tikirti olmasin
    a_bas_g = np.clip(1 - (np.arange(uzun) - takas) / rampa, 0, 1)
    b_bas_g = 1 - a_bas_g
    gecis = (a_ust * a_ust_g[:, None] + a_bas * a_bas_g[:, None]
             + b_ust * b_ust_g[:, None] + b_bas * b_bas_g[:, None])
    mix = np.vstack([a[:bas_a], gecis.astype(np.float32), b[bas_b + uzun:]])

    if args.kisa:
        mix = mix[max(0, bas_a - 30 * RATE):bas_a + uzun + 30 * RATE]
    print("Normalize ediliyor (-14 LUFS, -1 dBTP) ve kaydediliyor...", flush=True)
    normalize_ve_kaydet(mix, args.cikti)
    print(f"Tamam: {args.cikti}  ({sure_yaz(len(mix) / RATE)})")


def main():
    ap = argparse.ArgumentParser(prog="mix", description="Sarki analizi, uyum puani ve DJ gecisi.")
    alt = ap.add_subparsers(dest="komut", required=True)
    p = alt.add_parser("analiz", help="BPM / ton (Camelot) / sure / LUFS tablosu")
    p.add_argument("klasor")
    p.set_defaults(f=komut_analiz)
    p = alt.add_parser("eslestir", help="cift uyum puanlari ve en iyi sira")
    p.add_argument("klasor")
    p.set_defaults(f=komut_eslestir)
    p = alt.add_parser("mixle", help="A'dan B'ye 16 vuruslu bas degisimli gecis")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--cikti", required=True, help=".mp3 / .wav / .flac")
    p.add_argument("--gecis-vurus", type=int, default=16, help="gecis uzunlugu (vurus), varsayilan 16")
    p.add_argument("--a-cikis", type=float, help="gecisin A'da baslayacagi saniye (yoksa son tam cumle)")
    p.add_argument("--b-giris", type=float, help="B'nin girecegi saniye (yoksa ilk olcu basi)")
    p.add_argument("--kisa", action="store_true", help="sadece gecisin onu/arkasi 30 sn")
    p.set_defaults(f=komut_mixle)
    args = ap.parse_args()
    if getattr(args, "gecis_vurus", 16) < 4 or getattr(args, "gecis_vurus", 16) % 2:
        sys.exit("--gecis-vurus 4 veya daha buyuk cift sayi olmali.")
    args.f(args)


if __name__ == "__main__":
    main()
