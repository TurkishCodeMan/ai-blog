"use client";
import { useLocale } from "@/lib/locale-context";

export default function AboutPage() {
  const { t } = useLocale();
  const interests = [t("about_interest_1"), t("about_interest_2"), t("about_interest_3"), t("about_interest_4")];
  return (
    <div className="shell">
      <div className="about">
        <div className="portrait">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/ai-blog/profile.jpg" alt={t("about_title")} />
          <div>
            <p className="eyebrow" style={{ color: "var(--accent)", margin: 0 }}>
              {t("about_role_1")} · {t("about_role_3")}
            </p>
          </div>
        </div>
        <h1>{t("about_title")}</h1>
        <p>{t("about_body")}</p>
        <h2>{t("about_interests_title")}</h2>
        <ul>{interests.map((x) => (<li key={x}>{x}</li>))}</ul>
        <h2>{t("elsewhere")}</h2>
        <div className="links">
          <a href="https://turkishcodeman.github.io/">{t("nav_site")} ↗</a>
          <a href="https://www.linkedin.com/in/huseyin-altikulac/" target="_blank" rel="noopener noreferrer">LinkedIn ↗</a>
          <a href="https://github.com/TurkishCodeMan" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
          <a href="https://huggingface.co/TurkishCodeMan" target="_blank" rel="noopener noreferrer">Hugging Face ↗</a>
        </div>
      </div>
    </div>
  );
}
