"use client";
import { Suspense, useEffect } from "react";
import { useSearchParams } from "next/navigation";

// Eski bağlantılar (/blog?slug=...) yeni yazı adreslerine yönlenir.
function Redirect() {
  const slug = useSearchParams().get("slug");
  const target = slug ? `/ai-blog/blog/${encodeURIComponent(slug)}/` : "/ai-blog/";
  useEffect(() => {
    window.location.replace(target);
  }, [target]);
  return (
    <div className="shell" style={{ padding: "64px 0", color: "var(--muted)" }}>
      <a href={target}>{target}</a>
    </div>
  );
}

export default function LegacyBlogRedirect() {
  return (
    <Suspense fallback={null}>
      <Redirect />
    </Suspense>
  );
}
