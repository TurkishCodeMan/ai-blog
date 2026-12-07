import type { Metadata } from "next";
import "./globals.css";
import Header from "../components/Header";
import Footer from "../components/Footer";
import { LocaleProvider } from "../lib/locale-context";

export const metadata: Metadata = {
  title: {
    default: "AI Blog — Hüseyin Altıkulaç",
    template: "%s | Hüseyin Altıkulaç",
  },
  description:
    "Yapay zekâ mühendisliği, LLM eğitimi ve Stanford CS336 ders notları. Hüseyin Altıkulaç'ın blog'u.",
  icons: { icon: "/ai-blog/profile.jpg" },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr" suppressHydrationWarning>
      <head>
        <script
          dangerouslySetInnerHTML={{
            __html: `try{var t=localStorage.getItem("theme");if(!t){t=window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}document.documentElement.setAttribute("data-theme",t)}catch(e){document.documentElement.setAttribute("data-theme","light")}`,
          }}
        />
      </head>
      <body>
        <LocaleProvider>
          <div className="page">
            <Header />
            <main>{children}</main>
            <Footer />
          </div>
        </LocaleProvider>
      </body>
    </html>
  );
}
