---
title: "Aynı Model, İki Harness: SWE-bench'te Fark Nereden Geliyor?"
date: "2026-12-23"
excerpt: "Aynı lokal Qwen3.8-27B'yi kendi harness'imle ve Claude Code ile SWE-bench Lite'ta koşturdum. Farkın bir kısmı sıkıcı hatalardan, bir kısmı da karşılaştırmanın kendisinden çıktı."
tags: ["Agent", "Harness", "SWE-bench", "Qwen", "LLM"]
published: true
---

# Aynı Model, İki Harness

Philipp Schmid, [The importance of Agent Harness in 2026](https://www.philschmid.de/agent-harness-2026) yazısında modeller arasındaki farkın statik skor tablolarında değil, yüzlerce araç çağrısı süren uzun görevlerde ortaya çıktığını ve bu işi **harness**'in belirlediğini savunuyor. Harness, modelin etrafındaki her şey: araçlar, sistem prompt'u, context yönetimi, yeniden deneme, zaman bütçesi.

Ben bunu küçük bir ölçekte sınadım. Model sabit, harness değişken.

## Kurulum

- **Model:** Qwen3.8-27B, lokal vLLM üzerinde, 65k context penceresi
- **Görev seti:** SWE-bench Lite, 300 görev
- **Harness A:** Kendi yazdığım harness
- **Harness B:** Claude Code, `--bare` modunda (tek satırlık sistem prompt'u; Bash, Edit, Read), görev başına 600 saniye

## İlk sonuç: 65'e karşı 144

İlk koşuda benim harness'im 300 görevin **65**'ini çözdü, Claude Code **144**'ünü. Aynı ağırlıklar, iki katından fazla fark. Modeli suçlayamazdım.

## Otopsi

Logları okuyunca karşıma “ajan yeterince akıllı değil” diye bir sorun çıkmadı. Çıkanlar çok daha sıradandı.

**1. Takılan akış görevi öldürüyordu.** Model cevabı 120 saniye boyunca akmazsa istek düşüyordu ve ajan döngüsü yeniden denemiyordu. Teşhis sırasında incelediğim son 101 görevin 83'ü böyle bitmişti. Claude Code da bağlantı hataları almıştı (300 oturumun 103'ünde), ama tekrar deneyip devam etmişti.

**2. “Yardımcı” bir koruma modeli acele ettiriyordu.** Bütçe koruması 10. turdan sonra her turda modele “toparla” diyordu. Oysa Claude Code'da ilk dosya düzenlemelerinin yarısı 10. turdan sonra geliyordu. Üstelik aynı komutun üçüncü kez çalıştırılmasını engelliyordu; bu da bir hatayı yeniden üretip düzeltmeyi kontrol eden modelin elini bağlıyordu.

**3. Boş cevaba Türkçe açıklama isteniyordu.** Sohbet için yazılmış bir middleware, boş dönen cevap için modelden kullanıcıya Türkçe açıklama yazmasını istiyordu. Başsız bir SWE-bench koşusunda bunun yeri yok.

**4. Düşünme seviyesi kendiliğinden en yüksekteydi.** Qwen3.8'in chat template'i, `reasoning_effort` gönderilmezse `xhigh` varsayıyor. Claude Code `medium` gönderiyordu.

**5. Süreler eşit değildi.** Bunu en başta görmem gerekirdi: ilk koşuda benim harness'ime görev başına 300 saniye, Claude Code'a 600 saniye verilmişti.

## Düzeltme

Yaptığım değişikliklerin çoğu bir şey eklemek değil, çıkarmak oldu:

- Bütçe koruması, hedef hatırlatıcı ve otomatik özet middleware'leri kapatıldı
- Alt ajanlar ve döngü koruması kapatıldı
- Sohbete yönelik araç yönergeleri sistem prompt'undan çıkarıldı, araç sayısı dörde indi
- Akış koptuğunda yeniden deneme
- `reasoning_effort: medium` ve düşünme metninin turlar arasında korunması
- Araç çıktıları 30k karaktere kadar context içinde
- Görev başına 600 saniye

İkinci koşuda skor **65'ten 117'ye** çıktı.

Burada dürüst olmak gerekiyor: bunları **tek seferde** değiştirdim. Hangisinin kaç görev kazandırdığını bilmiyorum. Süreyi ikiye katlamak tek başına bile büyük bir etki yapmış olabilir.

## Sonra karşılaştırmanın da bozuk olduğunu gördüm

117'ye karşı 144, “aradaki fark neredeyse kapandı” gibi görünüyor. Kapanmadı.

Değerlendirme raporlarını açınca Claude Code koşusundaki **57 görevin hiç değerlendirilmediğini** gördüm: Docker Hub istek limitine (`toomanyrequests`) takılmışlardı ve çözülmemiş sayılıyorlardı. Benim koşumda ise bu görevler değerlendirilmişti ve 27'si çözülmüştü.

Üç koşuyu da yalnızca ortak değerlendirilebilen **243 görev** üzerinde karşılaştırınca tablo şu:

| Koşu | Çözülen (243 görevde) | Oran | Boş patch |
|---|---|---|---|
| Benim harness, ilk hali | 52 | %21 | 148 |
| Benim harness, düzeltilmiş | 90 | %37 | 104 |
| Claude Code `--bare` | 144 | %59 | 39 |

Yani düzeltmeler gerçekten işe yaradı, ama arada hâlâ 22 puan var. Görev bazında bakınca: 76 görevi ikisi de çözüyor, 68'ini yalnızca Claude Code, 14'ünü yalnızca benim harness'im.

En çok söyleyen sütun sonuncusu. Benim harness'im görevlerin %43'ünde hâlâ **hiçbir değişiklik üretmeden** bitiyor; Claude Code'da bu oran %16. Sıradaki soru “model neden yanlış düzeltiyor” değil, “neden hiç düzeltmiyor”.

## Bu sonuçların sınırları

- Her yapılandırma bir kez koşuldu; koşular arası değişkenliği ölçmedim.
- 243 görevlik alt küme rastgele seçilmedi, rate limit neyi dışarıda bıraktıysa o.
- Akış takılması ve bağlantı hatası sayıları teşhis sırasında aldığım notlardan.
- Tek model, tek görev seti. Genelleme iddiam yok.

## Çıkardığım dersler

1. **Akıllı middleware eklemeden önce sıkıcı şeyleri doğrula:** yeniden deneme, süre, template varsayılanları.
2. **Her “koruma” bir davranış müdahalesidir.** İyi niyetle eklenen bir uyarı, modelin kendi planını bozabilir.
3. **Skoru değil raporu oku.** “144/300” ile “144/243” aynı cümle değil.
4. **Değişiklikleri tek tek yap.** Ben yapmadım; sıradaki işim her birini ayrı ayrı açıp kapatmak.

Schmid’in “silmek üzere inşa et” öğüdü bende somut bir karşılık buldu: düzeltme listemin yarısından fazlası bir şeyleri kapatmaktı. Kazancın ne kadarını bunların getirdiğini ise henüz bilmiyorum.
