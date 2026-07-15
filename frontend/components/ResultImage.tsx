import { resultImageUrl } from "@/lib/api";

export function ResultImage({ filename, alt }: { filename: string; alt: string }) {
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={resultImageUrl(filename)} alt={alt} className="w-full rounded-lg border border-black/10 dark:border-white/15" />;
}
