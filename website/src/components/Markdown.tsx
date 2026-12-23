import { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { Checkbox } from "@/components/ui/checkbox";
import { cn, resolveContentAsset } from "@/lib/utils";

interface MarkdownProps {
  source: string;
  /** base dir of the md file, used to resolve relative image paths */
  baseDir: string;
  /** stable key for persisting interactive checklist state */
  persistenceKey?: string;
  className?: string;
}

const CK_PREFIX = "workbook-checklist:";

function useCheckboxState(persistenceKey?: string) {
  const [version, setVersion] = useState(0);
  const state = useMemo(() => {
    if (!persistenceKey) return null;
    const raw = localStorage.getItem(CK_PREFIX + persistenceKey);
    return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
  }, [persistenceKey, version]);

  const toggle = (itemKey: string) => {
    if (!persistenceKey) return;
    const raw = localStorage.getItem(CK_PREFIX + persistenceKey);
    const current = raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
    current[itemKey] = !current[itemKey];
    localStorage.setItem(CK_PREFIX + persistenceKey, JSON.stringify(current));
    setVersion((v) => v + 1);
  };
  return { state, toggle };
}

/**
 * Markdown renderer for seeded book / workbook / tutorial content.
 * - GFM tables, task lists and code highlighting are on.
 * - Images resolve relative to the markdown file's own directory (base-path safe).
 * - "- [ ]" checklist items become interactive checkboxes persisted in localStorage.
 */
export default function Markdown({ source, baseDir, persistenceKey, className }: MarkdownProps) {
  const { state, toggle } = useCheckboxState(persistenceKey);

  return (
    <div className={cn("prose-book", className)}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHighlight]}
        components={{
          img: ({ src, alt, title }) => {
            const href = typeof src === "string" ? src : "";
            return (
              <img
                src={resolveContentAsset(href, baseDir)}
                alt={alt ?? ""}
                title={title}
                loading="lazy"
              />
            );
          },
          a: ({ href, children }) => {
            const target = typeof href === "string" && href.startsWith("http")
              ? { target: "_blank", rel: "noreferrer" }
              : {};
            return <a href={href} {...target}>{children}</a>;
          },
          li: ({ children, className, ...props }) => {
            const isTask = typeof className === "string" && className.includes("task-list-item");
            if (isTask && persistenceKey) {
              const rest = Array.isArray(children)
                ? children.filter((c) => !isDisabledCheckbox(c))
                : children;
              const itemText = extractText(rest).trim();
              const itemKey = `${persistenceKey}::${hash(itemText)}`;
              const isDone = state?.[itemKey] ?? false;
              return (
                <li className="flex list-none items-start gap-2.5" {...props}>
                  <Checkbox
                    className="mt-1"
                    checked={isDone}
                    onCheckedChange={() => toggle(itemKey)}
                    aria-label={itemText}
                  />
                  <span className={cn(isDone ? "text-slate-400 line-through" : "")}>{rest}</span>
                </li>
              );
            }
            return <li {...props}>{children}</li>;
          },
          table: ({ children }) => (
            <div className="table-scroll">
              <table>{children}</table>
            </div>
          ),
        }}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}

function extractText(node: unknown): string {
  if (typeof node === "string") return node;
  if (typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractText).join("");
  if (node && typeof node === "object" && "props" in (node as never)) {
    const props = (node as { props?: { children?: unknown } }).props;
    return extractText(props?.children);
  }
  return "";
}

function hash(text: string): string {
  let h = 5381;
  for (let i = 0; i < text.length; i++) {
    h = ((h << 5) + h + text.charCodeAt(i)) | 0;
  }
  return (h >>> 0).toString(36);
}

function isDisabledCheckbox(node: unknown): boolean {
  if (node && typeof node === "object" && "type" in (node as never)) {
    return (node as { type?: unknown }).type === "input";
  }
  return false;
}
