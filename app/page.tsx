"use client";
import Link from "next/link";
import { useMemo, useState } from "react";
import { getOthers, getSeries, getPostsSync, lectureNumber, readingMinutes } from "@/lib/posts";
import { useLocale } from "@/lib/locale-context";

export default function HomePage() {
  const { t, locale } = useLocale();
  const series = useMemo(() => getSeries(), []);
  const others = useMemo(() => getOthers(), []);
  const total = getPostsSync().length;
  const tags = useMemo(() => {
    const s = new Set<string>();
    others.forEach((p) => p.tags.forEach((x) => s.add(x)));
    return Array.from(s).sort();
  }, [others]);
  const [tag, setTag] = useState<string | null>(null);
  const shown = tag ? others.filter((p) => p.tags.includes(tag)) : others;
  const fmt = (d: string) =>
    new Date(d).toLocaleDateString(locale === "tr" ? "tr-TR" : "en-US", { year: "numeric", month: "short", day: "numeric" });

  return (
    <div className="shell">
      <section className="hero">
        <p className="eyebrow">{t("series_kicker")} · LLM · Agents</p>
        <h1>AI<br /><span>Blog</span></h1>
        <p className="lead">{t("hero_subtitle")}</p>
        <div className="hero-stats">
          <div><b>{total}</b><span>{t("posts_count")}</span></div>
          <div><b>{series.length}</b><span>CS336</span></div>
        </div>
      </section>

      <section className="section" id="cs336">
        <div className="sh">
          <span className="kicker">01 / {t("series_kicker")}</span>
          <h2>{t("series_title")}</h2>
        </div>
        <p className="lede">{t("series_desc")}</p>
        <div className="series">
          {series.map((p) => (
            <Link key={p.slug} href={`/blog/${p.slug}/`} className="srow">
              <span className="n">{String(lectureNumber(p)).padStart(2, "0")}</span>
              <div>
                <h3>{p.title.replace(/^CS336 Ders \d+:\s*/, "")}</h3>
                <p>{p.excerpt}</p>
              </div>
              <span className="t">{readingMinutes(p)} {t("min_read")}</span>
            </Link>
          ))}
        </div>
      </section>

      <section className="section" id="posts">
        <div className="sh">
          <span className="kicker">02 / {t("nav_blog")}</span>
          <h2>{t("other_title")}</h2>
        </div>
        {tags.length > 1 && (
          <div className="chips" role="group" aria-label="Tags">
            <button type="button" className="chip" aria-pressed={tag === null} onClick={() => setTag(null)}>{t("all_tags")}</button>
            {tags.map((x) => (
              <button type="button" key={x} className="chip" aria-pressed={tag === x} onClick={() => setTag(tag === x ? null : x)}>{x}</button>
            ))}
          </div>
        )}
        {shown.length === 0 ? (
          <p className="empty">{t("no_posts")}</p>
        ) : (
          <div className="grid">
            {shown.map((p) => (
              <Link key={p.slug} href={`/blog/${p.slug}/`} className="card">
                <div className="meta"><span>{fmt(p.date)}</span><span>{readingMinutes(p)} {t("min_read")}</span></div>
                <h3>{p.title}</h3>
                <p>{p.excerpt}</p>
                <span className="go">{t("read_more")}</span>
              </Link>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
