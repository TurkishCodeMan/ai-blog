"use client";
import { useLocale } from "@/lib/locale-context";

export default function Footer() {
  const { t } = useLocale();
  return (
    <footer className="foot">
      <div className="shell">
        <span>© {new Date().getFullYear()} Hüseyin Altıkulaç, MSc. · {t("lang_note")}</span>
        <span>
          <a href="https://turkishcodeman.github.io/">{t("nav_site")}</a>
          {" · "}
          <a href="https://www.linkedin.com/in/huseyin-altikulac/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
          {" · "}
          <a href="https://github.com/TurkishCodeMan" target="_blank" rel="noopener noreferrer">GitHub</a>
          {" · "}
          <a href="https://huggingface.co/TurkishCodeMan" target="_blank" rel="noopener noreferrer">Hugging Face</a>
        </span>
      </div>
    </footer>
  );
}
