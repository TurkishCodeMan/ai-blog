"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useLocale } from "@/lib/locale-context";

export default function Header() {
  const { t, locale, setLocale } = useLocale();
  const path = usePathname() || "/";
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    const cur = document.documentElement.getAttribute("data-theme");
    setTheme(cur === "dark" ? "dark" : "light");
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("theme", next);
    } catch {}
  };

  const isAbout = path.startsWith("/about");
  return (
    <div className="bar">
      <header className="shell topbar">
        <Link className="brand" href="/">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/ai-blog/profile.jpg" alt="" />
          <span>Hüseyin Altıkulaç</span>
        </Link>
        <div className="tools">
          <nav className="nav">
            <Link href="/" className={!isAbout ? "on" : ""}>{t("nav_blog")}</Link>
            <Link href="/#cs336">{t("nav_series")}</Link>
            <Link href="/about/" className={isAbout ? "on" : ""}>{t("nav_about")}</Link>
            <a href="https://turkishcodeman.github.io/">{t("site_link")}</a>
          </nav>
          <div className="seg" role="group" aria-label="Language">
            <button type="button" aria-pressed={locale === "tr"} onClick={() => setLocale("tr")}>TR</button>
            <button type="button" aria-pressed={locale === "en"} onClick={() => setLocale("en")}>EN</button>
          </div>
          <button type="button" className="iconbtn" onClick={toggleTheme} aria-label="Toggle theme">
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>
    </div>
  );
}
