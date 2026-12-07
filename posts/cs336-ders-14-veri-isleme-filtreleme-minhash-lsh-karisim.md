---
title: "CS336 Ders 14: Ham Veriden Eğitim Verisine: Filtreleme, MinHash ve LSH ile Deduplication, Veri Karışımı"
date: "2026-12-07"
excerpt: "Milyarlarca doküman arasında yakın kopyaları doğrusal zamanda nasıl buluruz? Stanford CS336 Ders 14 notlarım: kalite sınıflandırıcıları, MinHash'in neden Jaccard'a eşit olduğu, LSH S-eğrisi, band ve satır seçimi, veri karışımında epoch tuzağı."
tags: ["LLM", "Data", "Deduplication", "MinHash", "CS336"]
published: true
---

# Ham Veriden Eğitim Verisine: CS336 Ders 14 Notlarım

Elimde milyarlarca sayfa olsa ve her sayfayı diğeriyle karşılaştırmak istesem ne olur? Milyar tane doküman için çift sayısı kabaca `10^18 / 2`. Hiçbir makine bunu bitiremez. Yine de aynı sözleşme metni, aynı ürün açıklaması ya da aynı lisans dosyası eğitim kümesine yüzlerce, binlerce kez girmiş olabilir. Peki bunları nasıl ayıklarız?

Bu yazı, Stanford CS336 (Spring 2026) Ders 14'ün, yani veri işleme dersinin notlarım. Notebook'umda bu ders için de pek bir şey yoktu, o yüzden içeriği ders betiğinden kurdum. Yazıda **derste vurgulanan** şeyleri ve **kendi hesapladıklarım ya da yorumladıklarımı** ayrı tutuyorum. Olasılık hesaplarının hepsini Python'da çalıştırarak doğruladım. Formülleri kod bloğunda düz metinle yazıyorum.

## Dönüşüm: Ham veri metin değildir

Derste ilk nokta basit ama önemli: Ham veri HTML, PDF (arXiv) ya da dizinler (kod depoları) olarak geliyor. HTML'den metne çevirmede navigasyon ve reklam gibi şablon kısımları atıp içeriği çıkarmak gerekiyor. Tablolar ve görseller ne olacak? Dönüşüm doğası gereği kayıplı, çünkü içeriği doğrusal bir diziye çevirmek zorundasın. Kural tabanlı araçlar: trafilatura, resiliparse, jusText, lynx. Doğruluk önemli: DCLM çalışması, dönüşüm aracının aşağı akış doğruluğunu değiştirdiğini gösteriyor.

PDF'ler için derste FinePDFs anılıyor: Common Crawl'dan kesilmiş PDF'leri yeniden tarama, OCR (VLM tabanlı RolmOCR ya da Docling), bol temizlik. Ve düzen bilgisinin çoğu kayboluyor.

## Filtreleme: Hedef veriye benzeyen alt kümeyi bul

Dersin en temiz soyutlaması bu:

> Hedef veri T ve çok miktarda ham veri R verilmiş. R içinde T'ye benzeyen T' alt kümesini bul.

Aynı çerçeve üç uygulamaya uyuyor: dil tespiti (İngilizce ve diğerleri), kalite filtreleme (yüksek ve düşük kalite), toksisite filtreleme (zararsız ve toksik). Algoritmadan beklentiler: T'den genelleme yapması (T' ile T'nin aynı olmasını istemiyoruz) ve **çok hızlı olması**, çünkü devasa R üzerinde koşacak.

Genel çerçeve iki adım: R ve T'den bir model tahmin et ve skor fonksiyonu türet, sonra skora göre R'den örnekleri tut. İki tür model derste ayrılıyor:

```
Üretici model (KenLM):      skor(x) = p_T(x)
Basit sınıflandırıcı (fastText): skor(x) = p(T | x)
Kullanım: skor(x) >= eşik olan örnekleri tut (stokastik olarak)
```

Felsefe farkı: C4, Gopher, RefinedWeb, FineWeb ve Dolma bilerek model tabanlı filtre kullanmıyor. GPT-3, LLaMA ve DCLM kullanıyor ve derste bunun norm olduğu söyleniyor.

### Dil tespiti

fastText'in hazır dil tanıma modeli 176 dili destekliyor ve Wikipedia, Tatoeba ve SETimes gibi çok dilli sitelerde eğitilmiş. Dolma, p(İngilizce) en az 0,5 olan sayfaları tutuyor. (Önceki derste FineWeb için bu eşik 0,65 olarak geçmişti: Aynı basit sınıflandırıcıda eşik seçimi bile veri kümelerine göre değişiyor.)

### GPT-3'ün kalite filtresi ve stokastik tutma

GPT-3'te pozitifler Wikipedia, WebText2, Books1 ve Books2 örnekleri, negatifler Common Crawl. Kelime özelliklerine dayalı doğrusal bir sınıflandırıcı eğitilmiş, ve dokümanlar skora göre **stokastik** tutuluyor. Derste kodu şöyle:

```
keep_document(score) = np.random.pareto(9) > 1 - score
```

Bunun ne yaptığını hesapladım (derste verilmiş bir tablo yok). NumPy'daki `pareto(a)` aslında Lomax dağılımı: `P(X > x) = (1 + x)^(-a)`. Dolayısıyla tutma olasılığı:

```
P(tut | skor = s) = (1 + (1 - s))^(-9) = (2 - s)^(-9)
```

| Skor s | Tutma olasılığı |
|---:|---:|
| 0,1 | %0,31 |
| 0,5 | %2,6 |
| 0,9 | %42,5 |
| 1,0 | %100 |

(Rastgele örnekleme ile de doğruladım: 200 bin örnekte 0,0031, 0,0258 ve 0,4245 çıktı.) Yani eşik keskin bir "geçti/kaldı" değil: Skor ne kadar yüksekse o kadar şanslısın, ama skoru 0,5 olan bir doküman bile (az da olsa) kalabiliyor. Bunun faydası, düşük skorlu ama çeşitlilik taşıyan dokümanları tamamen silmemek. Bu yorum benim, derste "neden stokastik" açıkça açıklanmıyor.

### LLaMA, OpenMathText ve phi-1: Hedef nasıl tanımlanır?

Üç örnek de aynı şeyi gösteriyor: Kalite, hedef veriyi (T) seçmeye indirgeniyor.

- **LLaMA/RedPajama:** Pozitifler Wikipedia'nın **atıf verdiği** sayfalar, negatifler Common Crawl. Pozitif sınıflananlar tutuluyor.
- **OpenMathText:** Matematik metni için önce kurallar (örn. LaTeX komutu içerme), sonra ProofPile'da eğitilmiş KenLM (perplexity 15000'in altı tutuluyor), sonra matematik yazısı tahmin eden fastText (matematik için eşik 0,17, matematik değil için 0,8). Sonuç derste: 14,7B token, bununla eğitilen 1,4B modeller 20 kat veriyle eğitilenlerden daha iyi çıkmış.
- **phi-1:** Felsefe: Çok yüksek kaliteli veri (ders kitabı tarzı) ile küçük model (1,5B). GPT-4'e "bir öğrencinin temel kodlama kavramlarını öğrenmesi için eğitsel değeri" soruluyor, The Stack'in Python alt kümesinden 100K örnek pozitif olarak işaretleniyor, önceden eğitilmiş codegen modelinin gömmeleri üzerinde random forest eğitiliyor ve R'den pozitif sınıflananlar seçiliyor. HumanEval sonucu derste: Ham Python alt kümesinde eğitilen 1,3B model 96K adımda %12,19, filtrelenmiş alt kümede 36K adımda %17,68.

Son sayıyı yorumlarken (kendi hesabım): %17,68 - %12,19 = 5,49 puan fark ve adım sayısı `36 / 96 = %37,5`. Yani filtrelenmiş küme yaklaşık 2,7 kat daha az adımla daha iyi sonuç vermiş. Ama bu tek bir benchmark ve tek bir kurulum. Ders 12'deki güven aralığı tartışmasına bakınca HumanEval'in 164 problemlik küçük bir küme olduğunu da akılda tutmak lazım (bu bilgi benim, derste geçmiyor).

### Toksisite

Dolma'da toksisite filtresi Jigsaw Toxic Comments veri kümesi ile eğitilmiş: Wikipedia tartışma sayfası yorumları, toxic, severe_toxic, obscene, threat, insult ve identity_hate etiketleriyle. (Önceki derste Dolma'nın hem kurallar hem Jigsaw sınıflandırıcısı kullandığı geçmişti. C4'ün kötü kelime listesi ve Gopher'ın SafeSearch yaklaşımı da toksisite için ayrı yaklaşımlar.)

### Filtre eşiği ölçeğe bağlı

Derste en çok işime yarayan nokta bu: **Tek bir optimal eşik yok.**

- Daha uzun eğitiyorsan daha fazla (daha düşük kaliteli) veri istersin.
- Daha kısa eğitiyorsan daha az (daha yüksek kaliteli) veri istersin.

Bu, scaling law yazısındaki "filtreleme şiddeti eğitim ölçeğine bağlı olabilir" notuyla birebir örtüşüyor. Mantığı kendi cümlelerimle: Az bütçede en iyi dokümanlar yeter. Çok bütçede küçük bir seçkin havuzu defalarca dolaşmak zorunda kalırsın, ve tekrar ettikçe değeri düşer. O zaman daha geniş, biraz daha kalitesiz havuz kazanır.

## Deduplication: İki tür kopya

Derste iki tür kopya var: **Birebir kopyalar** (ayna siteler, GitHub fork'ları, Gutenberg aynaları) ve **yakın kopyalar** (birkaç token farkıyla aynı metin: kullanım şartları, MIT lisansı, şablonla üretilmiş yazılar, kopyala-yapıştırdaki biçim farkları). Çarpıcı örnek: Bir ürün açıklaması C4'te **61.036 kez** tekrar ediyor.

Neden önemli? Derste iki gerekçe: Daha az token olduğu için daha verimli eğitim ve ezberlemenin azalması (telif ve gizlilik kaygılarını hafifletebilir). Referans çalışma: "Deduplicating Training Data Makes Language Models Better".

Tasarım alanı üç soru:

1. Bir "öğe" nedir (cümle, paragraf, doküman)?
2. Eşleşme nasıl tanımlanır (tam eşleşme, ortak alt öğe var mı, ortak alt öğe oranı)?
3. Ne yapılır (hepsini sil, biri hariç sil)?

Asıl zorluk: Dedup, öğeleri başka öğelerle karşılaştırmak demek, ve ölçek için **doğrusal zamanlı** algoritmalar gerekiyor.

### Birebir dedup: Hash ile

Hash fonksiyonu öğeyi çok daha küçük bir tam sayıya ya da dizgeye eşliyor. Çakışma, `x ≠ y` iken `h(x) = h(y)`. Derste ödünleşim: Kriptografik hash'ler (SHA-256) çakışmaya dirençli ama yavaş, MurmurHash gibi hash tablosu hash'leri hızlı ama çakışmaya dirençli değil. Derste MurmurHash kullanılıyor.

Basit örnek: öğe bir dizge, eşleşme tam, eylem "biri hariç hepsini sil".

```
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]
```

Hash'e göre grupla, her gruptan birini tut. Burada 5 benzersiz dizge kalır (`"hello"` iki kez geçiyor). Artı: basit, anlamı net, yüksek kesinlik, MapReduce biçiminde paralelleştirilebilir. Eksi: yakın kopyaları yakalamaz.

Küçük bir ekleme (derste yok): Betikteki `mmh3.hash` 32 bitlik bir değer döndürüyor. n öğe ve 32 bitlik hash ile beklenen çakışan çift sayısı kabaca `n^2 / (2 * 2^32)`: n = 1 milyonda yaklaşık 116 çift, n = 1 milyarda yaklaşık 116 milyon çift. Hash'e göre tek temsilci tutarsan, farklı iki dokümanı yanlışlıkla aynı sanabilirsin. Gerçek boru hatlarında bu yüzden geniş hash (64 ya da 128 bit) kullanılır ya da hash eşleşmesi sonrası içerik doğrulanır. Bu, ders için bir oyuncak örnek ve bu uyarı ölçekte geçerli.

C4'te ise öğe 3 cümlelik aralık, eşleşme tam, eylem biri hariç sil. Derste uyarı: Bir doküman ortasından üç cümle silinirse kalan doküman tutarsız olabilir.

### Jaccard benzerliği

Yakın kopya için bir benzerlik ölçüsü lazım. Derste:

```
Jaccard(A, B) = |A ∩ B| / |A ∪ B|
```

Örnek: A = {1,2,3,4}, B = {1,2,3,5}. Kesişim 3, birleşim 5, Jaccard = 0,6. Yakın kopya tanımı: Jaccard en az bir eşik. Algoritmik zorluk: Bunu **doğrusal zamanda** bulmak.

Bir doküman, kelime kümeleri ya da k-kelimelik "shingle" kümeleri olarak temsil edilebilir. (Derste öğe kümesi soyut tutuluyor, shingle'ı ben ekliyorum.)

### MinHash: Çakışma olasılığı benzerliğe eşit

Normalde farklı öğelerin farklı hash'lere gitmesini istersin. Burada tam tersi: **Çakışma olasılığının benzerliğe bağlı olmasını** istiyoruz. Derste tanım:

```
MinHash: öyle rastgele h ki  Pr[ h(A) = h(B) ] = Jaccard(A, B)
```

Gerçekleştirme tek satır: `minhash(S, seed) = min over x in S of hash(x, seed)`.

Neden doğru? Derste sezgi şöyle: Rastgele hash fonksiyonu öğeler üzerinde rastgele bir sıralama (permütasyon) doğuruyor. A'da ilk gelen öğe ile B'de ilk gelen öğeye bakıyoruz. A ∪ B içindeki her öğenin **ilk** olma olasılığı eşit. Eğer birleşimin ilk öğesi kesişimdeyse (1, 2 ya da 3), A'daki min ile B'deki min aynı öğe olur ve hash'ler çakışır. Eğer 4 ya da 5 ilk gelirse çakışmaz. Yani:

```
Pr[çakışma] = |A ∩ B| / |A ∪ B| = 3/5 = 0,6
```

Derste 100 farklı seed ile çalıştırılıp tahminin 0,01 içinde çıktığı doğrulanmış.

### Kendi mini örneğim: Bir kelime değişince Jaccard ne olur?

Aşağıdaki iki cümle bir kelimeyle ayrılıyor (13 kelime):

```
d1: the quick brown fox jumps over the lazy dog near the river bank today
d2: the quick brown fox jumps over the lazy cat near the river bank today
```

3 kelimelik shingle'lar çıkarırsam her doküman için 12 shingle olur. Ortak 9, birleşim 15:

```
Jaccard = 9 / 15 = 0,6
```

Tek kelime farkı, kısa bir dokümanda Jaccard'ı 0,6'ya düşürüyor, çünkü "dog" ile "cat" tam 3 shingle'ı bozuyor. Bunun sezgisel dersi: **Kısa dokümanlarda küçük farklar benzerliği çok düşürür**, uzun dokümanlarda ise etki seyreltilir. 1000 rastgele hash fonksiyonu ile MinHash tahmini 0,588 çıktı (hedef 0,6). n fonksiyonla tahminin standart hatası yaklaşık `sqrt(J (1 - J) / n)`:

| Hash sayısı n | J = 0,6 için SE |
|---:|---:|
| 100 | 0,049 |
| 128 | 0,043 |
| 1000 | 0,016 |

Yani bir çift için tek MinHash çakışması yalnızca 0/1 bilgi veriyor (çok gürültülü), çok sayıda hash gerekiyor. Ama tüm çiftleri tek tek karşılaştırmak yine ölçeklenmez. İşte LSH burada devreye giriyor.

## LSH: Çakışmayı keskinleştirmek

Tek bir MinHash'le A ile B, olasılık Jaccard(A, B) ile çakışır. Ortalamada benzer olanlar çakışır ama çok stokastik. İstediğimiz: Jaccard eşiğin üstündeyse **kesin çakışsınlar**, altındaysa çakışmasınlar. Olasılığı "keskinleştirmeliyiz".

Çözüm: n hash fonksiyonu kullan, bunları her biri r fonksiyonluk **b bant**a böl (`n = b * r`). Örnek: n = 12, b = 3, r = 4:

```
h1 h2 h3 h4  |  h5 h6 h7 h8  |  h9 h10 h11 h12
```

Kural: **Bir bantta tüm r hash'in aynı değeri vermesi** ve bunun **en az bir bantta** olması durumunda A ve B çakışır ("AND-OR yapısı"). Olasılık:

```
P(sabit bir bant eşleşir) = s^r
P(çakışma) = 1 - (1 - s^r)^b      (s = Jaccard)
```

Derste örnek: s = 0,8, b = 5, r = 10. Sabit bir bantın eşleşmesi `0,8^10 = 0,107`, çakışma olasılığı `1 - (1 - 0,107)^5 = 0,433`. Yani iki doküman %80 benzer olsa da bu yapılandırmada çakışma olasılığı yalnızca %43.3.

Derste verilen üç yapılandırmanın tablosunu çalıştırdım:

| Jaccard s | b=10, r=10 | b=10, r=20 | b=20, r=20 |
|---:|---:|---:|---:|
| 0,70 | 0,249 | 0,008 | 0,016 |
| 0,75 | 0,440 | 0,031 | 0,062 |
| 0,80 | 0,679 | 0,110 | 0,207 |
| 0,85 | 0,888 | 0,327 | 0,546 |
| 0,90 | 0,986 | 0,726 | 0,925 |
| 0,95 | 1,000 | 0,988 | 1,000 |
| 0,98 | 1,000 | 1,000 | 1,000 |

Derste vurgulanan iki kural bu tablodan okunuyor:

- **r artınca eğri keskinleşir ve sağa kayar** (eşleşmek zorlaşır): b=10'da r=10'dan r=20'ye geçince s=0,8 için 0,679'dan 0,110'a düşüyor.
- **b artınca eğri sola kayar** (eşleşmek kolaylaşır): r=20'de b=10'dan b=20'ye geçince s=0,8 için 0,110'dan 0,207'ye çıkıyor.

Geçiş yaklaşık şu noktada:

```
eşik ≈ (1 / b)^(1 / r)
```

| b | r | Yaklaşık eşik |
|---:|---:|---:|
| 5 | 10 | 0,851 |
| 10 | 10 | 0,794 |
| 10 | 20 | 0,891 |
| 20 | 20 | 0,861 |
| 20 | 450 | 0,993 |

### Gerçek ölçekte: n = 9000, b = 20, r = 450

Derste "Deduplicating Training Data Makes Language Models Better" çalışmasından bir yapılandırma anılıyor: n = 9000, b = 20, r = 450. Eşik `(1/20)^(1/450) = 0,9934`. Yani yaklaşık %99,3 benzerlikte faz geçişi. Eşikte sabit bir bantın eşleşme olasılığı `1/b = 0,05`, ve çakışma olasılığı:

```
1 - (1 - 1/20)^20 = 0,6415   (≈ 1 - 1/e, ~0,632'ye yakın bir sabit)
```

Dersin cümlesi "yaklaşık 1 - 1/e sabit". 1 - 1/e = 0,632, doğrudan hesap 0,6415. Fark `(1 - 1/b)^b` ifadesinin b = 20 için `1/e`'ye yaklaşık olması, tam eşit olmaması.

### Mini örneğime dönersem: Ne yakalanır?

Kendi 13 kelimelik örneğim için Jaccard 0,6 idi. Diyelim ki n = 128 hash'i b = 16 bant ve r = 8 ile kullandım (eşik `(1/16)^(1/8) = 0,707`). Çakışma olasılıkları:

| Jaccard s | P(çakışma) |
|---:|---:|
| 0,5 | 0,061 |
| 0,6 | 0,237 |
| 0,7 | 0,613 |
| 0,8 | 0,947 |
| 0,9 | 1,000 |

Benim örnekteki tek kelime farklı çift (s = 0,6) bu yapılandırmada yalnızca %23,7 olasılıkla yakalanır. Bu bir hata değil, yapılandırmanın bilinçli bir tercihi: Eşiği 0,7 civarına koyduğunda 0,6 benzerlikteki çiftler "yeterince benzer sayılmıyor". Ne kadar benzerlik "kopya" sayılır sorusunun cevabı hash yapılandırmasına gömülü. Bu yüzden `(b, r)` seçimi keyfi bir mühendislik ayarı değil, **kopya tanımının kendisi**. Kısa doküman, uzun doküman, şablon metin, kod için aynı ayar uygun olmayabilir (bu yorum benim).

Çakışan adaylar LSH'tan sonra, istersen gerçek Jaccard ile doğrulanır. LSH yalnızca aday üretiyor, doğrusal zamanda çalışıyor çünkü her doküman bant başına bir kova anahtarı üretip kovalara dağılıyor, tüm çiftleri taramıyoruz.

## Veri karışımı (mixing)

Modeller birçok kaynakta eğitiliyor (Wikipedia, genel web, kod, ...). Soru: Hangi dağılımla örnekleyeceğiz?

```
p = {"Wikipedia": 0,3, "CC": 0,5, "GitHub": 0,2}
```

Derste baseline'lar: sezgi (elle `p(s)` belirle, çok yaygın), uniform (`p(s) ∝ 1`), orantılı (`p(s) ∝ token_sayısı(s)`). Sezgi: Yüksek kaliteli kaynakları ağırlıklandır. Ama iki sorun: Çeşitlilik (edebiyat, kod, makale karşılaştırılamaz), ve her kaynak **sonlu**, küçük kaynağa fazla ağırlık verirsen onun üzerinde epoch atmak zorunda kalırsın.

### Epoch tuzağı: Sayıyla

Derste örnek: İki kaynak, 10T token'lık bol düşük kaliteli ve 10B token'lık kıt yüksek kaliteli. Eğitim bütçesi 1T token, naif karışım 0,5 / 0,5:

```
düşük: 0,5 * 1T / 10T  = 0,05 epoch
yüksek: 0,5 * 1T / 10B = 50 epoch
```

Yüksek kaliteli veride 50 epoch, aşırı öğrenmeye (overfitting) yol açabilir. Başka karışımlar için kendi hesabım:

| Karışım (düşük / yüksek) | Düşük epoch | Yüksek epoch |
|---|---:|---:|
| 0,5 / 0,5 | 0,05 | 50 |
| 0,7 / 0,3 | 0,07 | 30 |
| 0,1 / 0,9 | 0,01 | 90 |

**UniMax** (çok dilli modellerde dil dengeleme): Önceki çalışmalar uniform ile orantılı arasında `p(s) ∝ token_sayısı(s)^α` (α ∈ [0, 1]) kullanıyordu. UniMax'in fikri: Kaynakları uniform örnekle ama her kaynak için epoch sayısına **sert bir üst sınır C** koy, yani `p(s) * eğitim_token_sayısı <= C`. Örneğin C = 4 ve 1T bütçe için yüksek kaliteli kaynak en fazla `4 * 10B = 40B` token, yani toplam bütçenin %4'ü olabilir (kendi aritmetiğim).

**Regresyon tabanlı karıştırma:** Karışımlar üzerinde bir dağılım (örn. Dirichlet) tanımla, küçük ölçekte birçok karışımla model eğit, karışımdan kayba bir regresyon (doğrusal ya da gradient boosted trees) uydur, hedefi aşağı akış değerlendirmelerinden al (dikkat: aşırı uydurma), ve optimizasyonla en iyi karışımı bul. Bu, scaling law'lara benzer bir mantık. Derste iki "umut" olarak anılıyor: Regresyon modeli minimizer'da doğru olsun ve en iyi karışım küçük ölçekten büyük ölçeğe taşınsın.

### Ölçek bağımlı etki: Simulated epoching

Burada tuzak şu: Küçük modeli düşük token sayısında eğitirken yüksek kaliteye 0,9 ağırlık versen iyi görünür. Ama aynı karışımla büyük bir model eğitirsen, o kaynak üzerinde çok epoch atar ve aşırı öğrenirsin. Derste çözüm **simulated epoching**: Küçük ölçeği büyük ölçeğe benzetmek (kursun genel teması). Tüm kaynakları oransal olarak küçült:

```
oran = 10B / 1T = 0,01
düşük: 10T * 0,01 = 100B token
yüksek: 10B * 0,01 = 100M token
```

Küçük koşu 10B token olsun. Küçültülmüş kaynaklarla 0,9 ağırlık yüksek kaliteye verilirse `0,9 * 10B / 100M = 90` epoch (büyük ölçekte 90 epoch'a eşdeğer), 0,3 ağırlıkta 30 epoch. Böylece küçük ölçekte de fazla epoch yapan karışımlar kötü görünüyor ve optimum daha dengeli çıkıyor. Derste buna uygun bir karışım olarak 0,7 / 0,3 gösteriliyor.

## Post-training verisi (kısaca)

Ders son bölümde post-training verisine geçiyor. Tarif: ortamları tanımla, görev/prompt'ları tanımla, güçlü bir modelden (öğretmen) yanıt topla.

- **OpenThoughts:** QwQ-32B öğretmeniyle 1,2M örnek, 27 insan ve sentetik kaynaktan sorular. Derste vurgulanan bulgular: Prompt başına 16 yanıt örneklemek yardımcı, daha iyi model her zaman daha iyi öğretmen değil (QwQ-32B, DeepSeek-R1'den daha iyi öğretmen), yanıt filtreleme yardımcı olmadı, küçük ama yüksek kaliteli kaynaklar büyük çeşitli kaynaklardan iyi.
- **SWE-smith, SWE-Zero, SWE-rebench:** Depolardan LM ile görev üretme (örn. LM ile hata ekleme: 128 depodan 50K görev), çalıştırma gerektirmeyen agent yörüngeleri (SWE-Zero, 300K) ve etkileşimli gerçek görevler (SWE-rebench, 3,4K depodan 21K görev). Gerekçe derste: Yazılım görevlerinin ağır bağımlılıkları yüzünden binlerce Docker imajı kurmak altyapı açısından zor.

Derste özet: Prompt üretimi tam sentetik, yarı sentetik (gerçek ortam ve sentetik görev) ya da gerçek (GitHub PR'ları) olabilir. Yanıtlar iyi öğretmen olan yetenekli modellerden gelmeli. Kod ortamları can sıkıcı. Bu bölümde sayıları ben doğrulayamadım, derste anlatıldığı gibi aktardım.

## Takeaway

Ders 14'ün kendi özeti: Filtrelemede "iyi veri neye benzer" sorusu için bir sınıflandırıcı eğitiyoruz (dil, kalite, toksisite). Dedup'ta hash'leme, bulanık eşleşmeyi büyük veri kümelerine ölçekliyor. Karışımda küçük ölçekte denenen karışımlar büyük ölçeğe ekstrapole ediliyor. Post-training verisi değerlendirmelere benziyor ve sentetik veri yoğun kullanılıyor. Ve çok iş, alana özgü ve **örneklere bakmak** demek.

Benim aklımda kalan şey, MinHash ile LSH'ın sihirli bir kutu olmadığı: Olasılıkları adım adım hesaplayabiliyorsun. `s^r` bir bantın tutma olasılığı, `1 - (1 - s^r)^b` en az bir bantın tutma olasılığı, ve bu iki parametre "hangi iki doküman aynı sayılır?" sorusuna cevabın kendisi. Bunu bilmeden bir dedup boru hattına güvenmek, neyi sildiğini bilmemek demek.
