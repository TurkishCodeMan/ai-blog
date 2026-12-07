"use client";
import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useLocale } from "@/lib/locale-context";
import type { Post } from "@/lib/posts";

interface Nav { slug: string; title: string }

export default function PostView({
  post, minutes, lecture, prev, next,
}: { post: Post; minutes: number; lecture: number | null; prev: Nav | null; next: Nav | null }) {
  const { t, locale } = useLocale();
  const date = new Date(post.date).toLocaleDateString(locale === "tr" ? "tr-TR" : "en-US", {
    year: "numeric", month: "long", day: "numeric",
  });
  return (
    <div className="shell">
      <article className="post">
        <Link href="/" className="back">{t("back")}</Link>
        <p className="eyebrow" style={{ color: "var(--accent)" }}>
          {lecture !== null ? `${t("series_label")} ${lecture}` : t("nav_blog")}
        </p>
        <h1>{post.title}</h1>
        <p className="sub">{post.excerpt}</p>
        <div className="pmeta">
          <span>{date}</span>
          <span>· {minutes} {t("min_read")}</span>
          {post.tags.map((tag) => (<span className="tag" key={tag}>{tag}</span>))}
        </div>
        <div className="prose">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              table: ({ children }) => (<div className="tablewrap"><table>{children}</table></div>),
            }}
          >
            {post.content}
          </ReactMarkdown>
        </div>
        {(prev || next) && (
          <nav className="pnav" aria-label="Series navigation">
            {prev ? (<Link href={`/blog/${prev.slug}/`}><small>{t("prev_post")}</small><span>{prev.title}</span></Link>) : <span />}
            {next ? (<Link className="r" href={`/blog/${next.slug}/`}><small>{t("next_post")}</small><span>{next.title}</span></Link>) : <span />}
          </nav>
        )}
      </article>
    </div>
  );
}
