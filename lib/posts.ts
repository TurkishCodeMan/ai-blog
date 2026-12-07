import data from "./posts-data.json";

export interface Post {
  slug: string;
  title: string;
  date: string;
  excerpt: string;
  content: string;
  tags: string[];
  published: boolean;
}

const posts = data as Post[];

export async function getAllPosts(): Promise<Post[]> {
  return posts.filter((p) => p.published);
}

export async function getPostBySlug(slug: string): Promise<Post | null> {
  return posts.find((p) => p.slug === slug) ?? null;
}

export function getPostsSync(): Post[] {
  return posts.filter((p) => p.published);
}

export function getPostSync(slug: string): Post | null {
  const p = posts.find((x) => x.slug === slug);
  return p && p.published ? p : null;
}

/** CS336 ders yazıları: slug "cs336-ders-N-..." */
export function lectureNumber(p: Post): number | null {
  const m = p.slug.match(/^cs336-ders-(\d+)-/);
  return m ? parseInt(m[1], 10) : null;
}

export function getSeries(): Post[] {
  return getPostsSync()
    .filter((p) => lectureNumber(p) !== null)
    .sort((a, b) => (lectureNumber(a) as number) - (lectureNumber(b) as number));
}

export function getOthers(): Post[] {
  return getPostsSync().filter((p) => lectureNumber(p) === null);
}

export function readingMinutes(p: Post): number {
  const words = p.content.split(/\s+/).length;
  return Math.max(1, Math.round(words / 200));
}
