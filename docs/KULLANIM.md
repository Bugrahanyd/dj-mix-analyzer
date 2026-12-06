# mix: şarkı uyumu ve DJ geçişi

Şarkıların temposunu (BPM), tonunu (Camelot kodu), süresini ve ses gücünü (LUFS) ölçer.
Hangi şarkının hangisiyle iyi gideceğini puanlar, iki şarkıyı DJ geçişiyle tek dosyada birleştirir.

Gerekenler: Python, numpy ve ffmpeg (hepsi ücretsiz).

## 3 komut

Şarkılarını `sarkilar` klasörüne koy. Sonra proje klasöründe şunları çalıştır:

```
python mix.py analiz sarkilar
python mix.py eslestir sarkilar
python mix.py mixle sarkilar\a.mp3 sarkilar\b.mp3 --cikti cikti\a_b.mp3
```

1. **analiz**: her şarkının BPM, ton (ör. `Am` = 8A), süre ve LUFS değerini tablo olarak verir.
2. **eslestir**: her şarkı çifti için 0-100 arası bir uyum puanı ve en iyi çalma sırasını verir.
   Puan = 0,4 × BPM + 0,4 × Ton + 0,2 × Enerji. Her satırda puanın hesabı da yazılır.
3. **mixle**: B'nin temposunu A'ya uydurur (perdesi değişmez) ve vuruşları hizalar.
   A'nın son 16 vuruşluk cümlesinde baslar el değiştirir, ardından dosya -14 LUFS'a normalize edilir.
   Ekrana vuruş hizalama hatası da yazılır; 20 ms'nin altı kulağa duyulmaz.

`mixle` ek seçenekleri:
- `--kisa`: sadece geçişin 30 sn öncesini ve sonrasını kaydeder (hızlı dinlemek için)
- `--a-cikis 150`: geçiş A'nın 150. saniyesi civarında başlar (en yakın cümle başı)
- `--b-giris 30`: B, 30. saniyesinden girer (en yakın ölçü başı)
- `--gecis-vurus 32`: daha uzun geçiş yapar

## Kısaltmalar

- **BPM**: dakikadaki vuruş sayısı. Aradaki fark %6'ya kadarsa iki şarkı rahat eşlenir. Ölçümde 85 çıkan bir şarkı aslında 170 da olabilir; araç değeri 78-160 aralığına çevirir.
- **Camelot**: tonların saat kadranı gibi dizilişi. Aynı sayı, ±1 sayı ya da aynı sayıda A↔B uyumludur.
  A = minör (hüzünlü), B = majör (neşeli).
- **LUFS**: ortalama ses gücü. -14, Spotify ve YouTube'un seviyesidir.

## Test

`python test\sentetik_uret.py` komutu, BPM'i ve tonu bilinen telifsiz deneme şarkıları üretir (`test\sarkilar` klasörüne).
