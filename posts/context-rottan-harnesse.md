---
title: "Context Rot'tan Harness'e: Sorunu Bilmek Yetmiyor"
date: "2026-12-23"
excerpt: "Context büyüdükçe model neden dağılıyor, harness bununla nasıl başa çıkıyor? Kendi lokal kurulumumdaki küçük ölçümlerle birlikte."
tags: ["Agent", "Harness", "Context Rot", "Context Engineering", "LLM"]
published: true
---

# Context Rot'tan Harness'e

Daha önce [context rot üzerine bir yazı](https://turkishcodeman.github.io/ai-blog/blog/llm-context-rot-and-effective-solutions) yazmıştım: context penceresine sığan her şey modelin eşit derecede kullanabildiği bir şey değil; girdi uzadıkça performans düşebiliyor.

Ajanlarda bu sorun kendiliğinden büyüyor. Sohbette context'i kullanıcı doldurur; ajan döngüsünde ise her dosya okuması, her `grep`, her test çıktısı üst üste birikir. Kimse bir şey yapıştırmadan pencere dolar.

Bu yüzden context rot artık yalnızca bir model özelliği değil, bir **harness sorumluluğu**. Philipp Schmid de [harness yazısında](https://www.philschmid.de/agent-harness-2026) uzun görevlerde dayanıklılığı asıl darboğaz olarak gösteriyor ve sıkıştırma, durumu dışarı alma, alt ajanlara bölme gibi teknikleri sayıyor.

Peki pratikte bu kararlar nasıl veriliyor? Lokal Qwen3.8-27B (65k pencere) ile çalışan kendi harness'imden üç örnek.

## 1. Sıkıştırma: özeti kim yazıyor?

Context dolunca eski mesajların yerine bir özet koyarsınız. Özeti harness kurallarla da üretebilir, modele de yazdırabilirsiniz. İkincisi her sıkıştırmada fazladan bir model çağrısı demek.

Bunu ölçtüm: sıkıştırmadan sonra modele önceki işler hakkında 12 soru sordum.

| Context'te ne var? | Doğru cevap |
|---|---|
| Modelin yazdığı özet | 12/12 |
| Ham geçmişin tamamı | 8/12 |
| Harness'in kurallarla yazdığı özet | 4/12 |

İlginç olan ilk iki satır: iyi bir özet, **ham geçmişin kendisinden** daha iyi sonuç verdi. Daha fazla bilgi daha iyi cevap demek olmadı; context rot'un küçük bir gösterimi.

Uyarı: 12 soru çok küçük bir örneklem. Bunu kanıt değil, işaret olarak okuyun.

## 2. Eşik: ne zaman sıkıştırmalı?

Sıkıştırmayı geciktirmek cazip görünüyor, çünkü lokal sunucu değişmeyen ön eki cache'ler ve her sıkıştırma o ön eki bozar. Görev başına ortalama 14 araç çağrısı olan yükümde mesaj eşiğini 36'dan 80'e çıkarmayı denedim:

- Sunucunun yeniden okuduğu kısım %20 azaldı
- İstekler %60 büyüdü

Takas buna değmedi, düşük eşikte kaldım. Buradaki ders sayının kendisi değil: cache kazancı ile context büyüklüğü birbirine karşı çalışıyor ve hangisinin ağır bastığını kendi yükünüzde ölçmeniz gerekiyor.

## 3. Araç çıktıları: kırpmak her zaman iyi değil

İlk yaklaşımım büyük çıktıları 10.8k karakterden sonra dosyaya taşımaktı. Kulağa doğru geliyor: context'i küçük tut. Sonra bu sınırı 30k karaktere çıkardım, Claude Code'un komut çıktısı sınırına benzer bir seviyeye.

Bu değişikliğin etkisini tek başına ölçmedim, o yüzden “daha iyi” diyemiyorum. Ama gerilim açık: çok kırparsanız model aynı şeyi tekrar tekrar okur, az kırparsanız pencere gürültüyle dolar. Sistem prompt'uma eklediğim kurallardan biri de bu yüzden şu: *aynı dosya aralığını iki kez okuma, okuduğun şey konuşmada duruyor.*

## Harness context'i nasıl yönetmeli?

Şu ana kadar vardığım yer:

1. **Özeti modele yazdırmayı dene**, ve başarısız olursa devreye girecek bir yedek tut.
2. **Eşikleri başkasından kopyalama.** Pencere boyutu, görev uzunluğu ve cache davranışı sizde farklı.
3. **“İstek çok uzun” hatasını öngör:** daha sert sıkıştırıp bir kez daha denemek, görevi kaybetmekten iyidir.
4. **Her ayarı kapatılabilir yap.** Bir sonraki modelde bu kararların bir kısmı gereksiz kalacak; silebilmek için önce ayırabilmek gerekiyor.

Context rot'u anlatmak kolay. Zor olan, hangi bilginin context'te kalacağına her turda karar veren kodu yazmak ve o kararın işe yarayıp yaramadığını ölçmek.

Harness'in SWE-bench'teki etkisini ölçtüğüm yazı: [Aynı Model, İki Harness](https://turkishcodeman.github.io/ai-blog/blog/ayni-model-iki-harness-swe-bench).
