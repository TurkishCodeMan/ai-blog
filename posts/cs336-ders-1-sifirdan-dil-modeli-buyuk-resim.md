---
title: "CS336 Ders 1: API Varken Dil Modelini Neden Sıfırdan Kurarız? Büyük Resim, 6ND ve BPE"
date: "2026-12-07"
excerpt: "Stanford CS336 (Spring 2026) ilk dersinin notları: 'understanding via building' fikri, verimlilik odaklı bakış, 6ND ile ilk bütçe hesabı ve elle çalıştırdığım küçük bir BPE örneği."
tags: ["CS336", "LLM", "Tokenization", "BPE", "Dil Modelleri"]
published: true
---

# API Varken Dil Modelini Neden Sıfırdan Kurarız?

Stanford CS336 "Language Modeling from Scratch" dersinin ilk dersini izlerken aklıma çok basit bir soru takıldı: Bir API çağrısıyla hemen hemen her şeyi yapabiliyorsam, bir dil modelini sıfırdan yazıp eğitmeye neden zaman harcayayım?

Bu yazı, dersin ilk bölümünü (kursun gerekçesi, genel harita ve tokenization) kendi notlarımdan derleyerek yazdığım hali. Ders, çalıştırılabilir bir Python betiği olarak yayınlanıyor; ben de oradaki örnekleri yeniden çalıştırıp sayıları kendim doğruladım. Yazıda "derste vurgulanan" ile "benim eklediğim hesap" ayrımını açık tutmaya çalıştım. Formülleri kod bloğu içinde, düz metinle yazıyorum.

## Karar anı: Hangi katmanda çalışıyorum?

Dersin açılışındaki argüman şu: Araştırmacılar teknolojinin altından giderek kopuyor.

| Yıl | Araştırmacı ne yapıyordu? |
|---|---|
| 2016 | Kendi modelini yazıp eğitiyordu |
| 2018 | Hazır modeli (örneğin BERT) indirip fine-tune ediyordu |
| Bugün | API modellerine prompt yazıyor |

Soyutlama katmanı yükseldikçe verimlilik artıyor, bunu inkar etmiyorlar. Ama iki itiraz var:

- Bu soyutlamalar "sızıntılı" (leaky). Programlama dili ya da işletim sistemi gibi altını bilmeden rahat kullanabileceğin bir katman değil.
- Temel araştırma hâlâ "yığını sökmeyi" gerektiriyor.

Dersin felsefesi tek cümlede şöyle verilmiş:

> Understanding via building: anlamak için inşa et.

Bir modelin neden yavaş olduğunu, neden bellek yetmediğini ya da kaybın neden patladığını API üzerinden görmek mümkün değil. Altını gördükçe sorular da değişiyor.

## "Küçük" modelle büyüğü öğrenebilir miyiz?

Burada ders dürüst bir çelişkiyi baştan söylüyor: Sınır modeller (frontier) çok pahalı, ayrıntıları da yayınlanmıyor. Derste GPT-4'ün eğitiminin yaklaşık 100 milyon dolara mal olduğu söylentisi ve GPT-4 teknik raporundaki "ayrıntı yok" notu anılıyor. Bizim eğitebileceğimiz modeller ise 1 milyar parametrenin altında kalıyor. Peki bunlardan öğrendiklerimiz büyük modellere taşınır mı?

Derste verilen iki karşı örnek:

1. Attention ile MLP'ye harcanan FLOP oranı ölçekle değişiyor.
2. Bazı davranışlar ölçekle birlikte aniden ortaya çıkıyor (emergence).

Dersin çözümü, öğrenilecek şeyleri üçe ayırmak:

| Tür | Anlamı | Aktarılır mı? |
|---|---|---|
| Mechanics | Şeyler nasıl çalışır (Transformer nedir, model paralelliği nasıl işler) | Evet |
| Mindset | Donanımdan en fazlasını sıkmak, ölçeği ciddiye almak | Evet |
| Intuitions | Hangi veri ve model kararı iyi sonuç verir | Kısmen |

Bu ayrım bana çok dürüst geldi. "Sezgi" kısmı için ders bir örnek veriyor: SwiGLU'yu öneren Shazeer makalesinin sonuç bölümünde yazarın, bu mimarilerin neden işe yaradığına dair bir açıklama sunmadığını, başarıyı "ilahi lütfa" bağladığını belirten bir cümle var. Yani bazı tasarım kararları henüz gerekçelendirilemiyor, deneyden geliyor. Bu cümleyi dersteki slayttan aktarıyorum, makaleyi ayrıca okumadım.

## Acı ders (bitter lesson) doğru nasıl okunur?

Bu kısmı sevdim. Dersin yorumu şu:

- Yanlış okuma: "Ölçek her şeydir, algoritmanın önemi yok."
- Doğru okuma: "Önemli olan, ölçeklenen algoritmalardır."

Bunu bir eşitlikle özetliyorlar:

```
accuracy = efficiency x resources
```

Yani doğruluk, verimlilik çarpı kaynak. Derse göre kaynaklar büyüdükçe verimlilik daha da önemli hale geliyor, çünkü israf etmeyi göze alamıyorsun. Kanıt olarak ImageNet üzerinde 2012 ile 2019 arasında algoritmik verimlilikte 44 kat iyileşme gösteren bir çalışma anılıyor.

Buradan dersin çerçeveleme sorusu çıkıyor:

> Belirli bir hesaplama ve veri bütçesi verilince kurabileceğimiz en iyi model hangisi?

Bütün kurs bu sorunun etrafında dönüyor: **verimliliği maksimize et.**

## İlk bütçe hesabı: 6ND

Derste daha ilk bölümde verilen örnek şu: 70 milyar parametreli bir modeli 1 trilyon token üzerinde eğitmek.

```
FLOP = 6 * N * D
     = 6 * 70e9 * 1e12
     = 4,2e23
```

Buradaki 6 katsayısının nereden geldiğini ikinci derste ayrıntılı işliyorlar (ileri geçiş 2ND, geri geçiş 4ND). Ben bu yazıda sadece formülü araç olarak kullanıyorum.

Bu sayının büyüklüğüne bir ölçüt bulmak için GPT-3'ü deneyelim. Derste GPT-3 eğitiminin 3,14e23 FLOP aldığı söyleniyor. 175 milyar parametre ve yaklaşık 300 milyar token ile (bu token sayısı derste yok, benim bildiğim bir bilgi) hesap:

```
6 * 175e9 * 300e9 = 3,15e23
```

Rakamlar yaklaşık olarak tutuyor. Yani 6ND, "pahalı bir eğitim ne kadar büyüktür?" sorusuna birkaç saniyede mertebe veren bir araç. Ama bunun bir yaklaşıklık olduğunu unutmamak lazım. Ders de bunu "MLP'ler için doğru, kısa bağlamda Transformer için iyi bir yaklaşım" diye sınırlıyor.

## Kursun haritası: her ödev bir verimlilik sorusu

Dersin ana kısmı, beş ödevin üzerinden gidilen bir yol haritası. Hepsinin ortak teması verimlilik:

| Ödev | Konu | Verimlilik sorusu |
|---|---|---|
| 1 Basics | Tokenizer, Transformer, eğitim döngüsü | Aynı hesapla daha iyi model nasıl kurulur? |
| 2 Systems | Kernel, paralellik, çıkarım | Donanımdan nasıl en fazla iş çıkarılır? |
| 3 Scaling laws | Küçük deneylerle büyük tahmin | Pahalı deneyi yapmadan doğru ayar nasıl bulunur? |
| 4 Data | Değerlendirme, filtreleme, tekrar temizleme | Kötü veriye hesaplama harcamayı nasıl önlerim? |
| 5 Alignment | RLHF, DPO, GRPO | Zayıf denetimle model nasıl iyileştirilir? |

Dersteki bir cümle bu tabloyu özetliyor: "Bugün hesaplama kısıtlıyız, o yüzden tasarım kararları verilen donanımdan en fazlasını sıkmayı yansıtıyor; yarın veri kısıtlı hale geleceğiz." Bu son kısmı not ettim, çünkü kursun bugünkü varsayımının kalıcı olmadığını açıkça söylüyor.

Birinci ödev için dersin söylediği somut hedefler: BPE tokenizer, Transformer, cross-entropy kaybı, AdamW ve eğitim döngüsünü kendin yazmak, TinyStories ve OpenWebText üzerinde eğitmek. Liderlik tablosu da B200 üzerinde 45 dakika içinde OpenWebText perplexity'sini en aza indirmek. Ödevlerde iskelet kod yok, ama birim testleri ve adaptör arayüzleri veriliyor.

Bir de ders, yapay zeka kodlama ajanlarının tüm ödevleri çözebileceğini ama bunun öğrenme açısından anlamsız olduğunu açıkça söylüyor. Öğretim amaçlı bir `AGENTS.md` dosyasının kullanılması zorunlu tutuluyor. Bunu ilginç buldum: Soru artık "ajan yapabilir mi?" değil, "ben öğrenmiş olacak mıyım?"

## Tek bir ödevi anlamak: Scaling recipe ve D = 20N

Ders 1'in üçüncü ödev için verdiği soru şu: 1e25 FLOP'luk bir bütçen olsa hangi hiperparametrelerle eğitirdin? Tam ölçekte hiperparametre aramak çok pahalı. Bu yüzden "tek bir ölçek" yerine bir **scaling recipe** düşünmeyi öneriyorlar: FLOP'tan hiperparametreye giden bir tarif. Küçük ölçeklerde (örneğin 1e24'e kadar) deney yapıp kaybı ölçüyor, bir ölçekleme yasası uyduruyor ve hedef ölçekte kaybı tahmin ediyorsun.

Derste vurgulanan bir cümle: "Öngörülebilirlik, en az optimallik kadar önemli."

Aynı bölümde verilen pratik kural: `D = 20 N` yaklaşık olarak optimum (örneğin 70 milyar parametrelik bir model için yaklaşık 1,4 trilyon token). Derste ayrıca bu kuralın çıkarım maliyetini hesaba katmadığı, yani küçük model istendiğinde değişebileceği not ediliyor.

Burada küçük bir türetme yapalım (bu kısım benim eklemem). `C = 6ND` ile `D = 20N` birleşince:

```
C = 6 * N * 20N = 120 * N^2
N = sqrt(C / 120)
D = 20 * N
```

| Bütçe C | N (parametre) | D (token) |
|---:|---:|---:|
| 1e23 | 28,9 milyar | 577 milyar |
| 1e24 | 91,3 milyar | 1,83 trilyon |
| 1e25 | 288,7 milyar | 5,77 trilyon |

Kontrol olarak ders örneğine bakalım: 70e9 parametre için `120 * (70e9)^2 = 5,88e23`. Yani Chinchilla ölçeği yaklaşık 6e23 FLOP civarında. Tablodan çıkan bir sezgi de şu: bütçeyi 10 kat artırınca model yaklaşık `sqrt(10) = 3,16` kat büyüyor, veri de aynı oranda. Bu dengenin altında yatan mantığı daha ayrıntılı olarak scaling laws yazımda anlattım. Burada tek amacım, "D = 20N" kuralının bütçeyle nasıl ölçeklendiğini görmek.

Bir uyarı: `20` bir başlangıç sezgisi, eşik değil. Ders de bunu "yaklaşık optimum" diye veriyor ve çıkarım maliyeti uyarısını ekliyor.

Dersin ilginç bir yan notu daha var: Marin projesinin 1e23 FLOP'luk bir eğitimi için önceden kaydedilmiş bir kayıp tahmini yapılmış. Birinci derste "bu hafta bitmeli, önceden kaydettiğimiz kayba ne kadar yaklaştığımıza bakacağız" deniyor. İkinci derste ise bu eğitimin bittiği ve tahminlerle uyuştuğu duyuruluyor. Ben bunu sonuç olarak sadece duyuru düzeyinde aktarıyorum, ayrıntılarına bakmadım. Ama fikir güzel: Tahmini önceden yazıp sonra sınamak.

## Tokenization: Modelin atomları ne olmalı?

Ders 1'in teknik kısmı tokenization. Soru: Modelin üzerinde çalıştığı atom ne olmalı? Biçimsel olarak tokenizer, ham girdi (bayt) ile tamsayı dizisi (token) arasında çeviri yapıyor.

Derste dört yaklaşım karşılaştırılıyor:

| Yaklaşım | Sözlük boyutu | Dizi uzunluğu | Sorun |
|---|---|---|---|
| Karakter (Unicode code point) | ~150 bin | Orta | Büyük sözlük, nadir karakterler boşa yer kaplar |
| Bayt (UTF-8) | 256 | Çok uzun | Sıkıştırma oranı 1, dizi çok uzun |
| Kelime | Çok büyük | Kısa | Nadir kelimeler, sabit olmayan sözlük, UNK |
| BPE | Seçilebilir | Kısa | Veriden öğrenilen sezgisel yöntem |

Sıkıştırma oranı (compression ratio) bayt/token olarak tanımlanıyor. Bunu dersin örnek dizgisi olan "Hello, 🌍! 你好!" üzerinde kendim hesapladım:

```
karakter sayısı: 13
UTF-8 bayt sayısı: 20

karakter tokenizer: 20 / 13 = 1,54 bayt/token
bayt tokenizer:     20 / 20 = 1,00 bayt/token
```

Karakter tokenizer'ında dersin ifadesiyle "iki dünyanın en kötüsü" var: hem büyük sözlük hem düşük sıkıştırma. Bayt tokenizer'ın sözlüğü şahane küçük ama diziler çok uzun.

### Dizi uzunluğu neden bu kadar önemli?

Derste verilen sebep: Attention dizi uzunluğuna göre karesel. Bunun sayısal sonucunu görelim. Derste "1000 bayt kabaca 250 token" deniyor. Bu oran varsayılırsa attention skor matrisinin boyutu:

```
bayt düzeyinde:  1000^2 = 1.000.000 çift
token düzeyinde:  250^2 =    62.500 çift
oran: 16 kat
```

Dört kat sıkıştırma, attention çiftlerinde 16 kat azalma demek. Bu yüzden "bayt seviyesinde çalışmak zarif ama bugünkü mimarilerle hesaplama açısından verimsiz" cümlesi ders için kritik. Derste bayt düzeyinde çalışan mimarilerin (ByT5, MegaByte, BLT, H-Net gibi) umut verici ama henüz sınır ölçeğe çıkarılmadığı belirtiliyor.

Yine de ders sıkıştırmayı sonsuza kadar büyütmeyi savunmuyor. Sözlüğü büyütmek sıkıştırmayı artırıyor ama seyreklik doğuruyor: Bazı token'lar çok nadir görülüyor. Her şey bir denge.

### BPE'yi elle çalıştırmak

Derste BPE'nin özeti şöyle: Her bayt bir token olarak başla, en sık görülen komşu çifti sürekli birleştir. Dersin örneğini ("the cat in the hat", 3 birleştirme) kendi makinemde çalıştırdım.

Başlangıçta 18 bayt var:

```
t h e _ c a t _ i n _ t h e _ h a t   -> 18 token
```

**1. adım.** En sık çiftlerin hepsi 2 kez geçiyor: `th`, `he`, `e_`, `at`. Eşitlikte `max` ilk bulduğunu seçtiği için `th` kazanıyor (yeni token 256). Birleştirme sonrası 16 token kalıyor:

```
[th] e _ c a t _ i n _ [th] e _ h a t   -> 16 token
```

**2. adım.** Şimdi `[th] e` çifti 2 kez geçiyor ve kazanıyor (yeni token 257, yani "the"). 14 token:

```
[the] _ c a t _ i n _ [the] _ h a t   -> 14 token
```

**3. adım.** `[the] _` çifti 2 kez geçiyor (yeni token 258, yani "the "). 12 token:

```
[the_] c a t _ i n _ [the_] h a t   -> 12 token
```

Sonuçta sıkıştırma oranı 18 / 12 = 1,5 bayt/token. Üç birleştirmeyle 18 token'ı 12'ye indirdik.

Burada dikkat çekmek istediğim iki nokta var:

1. Birleştirme sırası önemli. Aynı sayıda geçen çiftler arasındaki eşitlik bozma kuralı, sonucu değiştirir. Gerçek uygulamalarda bunun için deterministik bir kural gerekiyor.
2. Ders bu uygulamanın yavaş olduğunu açıkça söylüyor: `encode()` tüm birleştirmeleri döngüyle geziyor. Ödev 1'de yalnızca ilgili birleştirmeleri gezmen, özel token'ları (`<|endoftext|>` gibi) korumanı, GPT-2 tarzı bir ön-tokenization regex'i kullanmanı ve mümkün olduğunca hızlı yazmanı istiyorlar.

Bir de ders tokenizer gözlemlerini sıralıyor: Bir kelime ile önündeki boşluk aynı token'ın parçası olabiliyor, kelimenin başta ya da ortada olması farklı token veriyor, sayılar birkaç haneli parçalara bölünüyor. Ben bunları dersten aktarıyorum; tiktoken ile ayrıca denemedim.

## Dersin sonunda bırakılan çerçeve

Birinci dersin en değerli yanı bence içindeki küçük prensip: Her şey üç şeyin dengesi.

- **Expressivity:** Veri içindeki karmaşık bağımlılıkları temsil edebilmek.
- **Stability:** Parametre ve gradyan normlarını "goldilocks" bölgesinde tutmak.
- **Efficiency:** Donanımda hızlı çalışmak (hem eğitim hem çıkarım).

Sonraki dersler bu üçlünün farklı köşelerine bakıyor. İkinci ders verimlilik köşesini ölçülebilir hale getiriyor (kaynak hesabı), üçüncü ders ise kararlılık ve ifade gücü ile mimari seçimlerini birleştiriyor.

## Özet

- Ders, "understanding via building" felsefesiyle, soyutlama katmanları sızıntılı olduğu için altını bilmeyi savunuyor.
- Öğrenilen şeyler üçe ayrılıyor: mechanics ve mindset aktarılıyor, intuition kısmen.
- Bitter lesson'ın doğru okuması "ölçeklenen algoritmalar önemli" ve `accuracy = efficiency x resources`.
- `6 * N * D` ile bütçe mertebesi birkaç satırda hesaplanabiliyor (70B parametre, 1T token için 4,2e23 FLOP).
- `D = 20N` yaklaşık optimum için bir başlangıç sezgisi; çıkarım maliyeti bunu değiştirebilir.
- Tokenization, dizi uzunluğu ve attention maliyeti üzerinden doğrudan verimlilik meselesi. BPE, veriye uyarlanan sezgisel bir çözüm.
- Kendime kural: Eğitimden önce bütçeyi yaz (`6ND`), tahmini önceden kaydet, tokenizer'ın sıkıştırma oranını ölç.

Bir sonraki yazıda ikinci derse, yani PyTorch ile kaynak hesabına (bellek, FLOP, bant genişliği) geçiyorum. Orada bu yazıdaki `6ND`'nin nereden geldiğini ve gerçek bir GPU'da neden hiçbir zaman tam hızda çalışamadığını göreceğiz.
