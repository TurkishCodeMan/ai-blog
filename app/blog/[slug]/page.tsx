import { notFound } from "next/navigation";
import type { Metadata } from "next";
import { getPostsSync, getPostSync, getSeries, lectureNumber, readingMinutes } from "@/lib/posts";
import PostView from "@/components/PostView";

export function generateStaticParams() {
  return getPostsSync().map((p) => ({ slug: p.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }): Promise<Metadata> {
  const { slug } = await params;
  const p = getPostSync(slug);
  return p ? { title: p.title, description: p.excerpt } : {};
}

export default async function PostPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const post = getPostSync(slug);
  if (!post) notFound();
  const lecture = lectureNumber(post);
  let prev = null, next = null;
  if (lecture !== null) {
    const series = getSeries();
    const i = series.findIndex((p) => p.slug === post.slug);
    if (i > 0) prev = { slug: series[i - 1].slug, title: series[i - 1].title };
    if (i >= 0 && i < series.length - 1) next = { slug: series[i + 1].slug, title: series[i + 1].title };
  }
  return <PostView post={post} minutes={readingMinutes(post)} lecture={lecture} prev={prev} next={next} />;
}
