import type { Citation } from "../types";

export default function CitationList({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null;
  return (
    <ul className="citations">
      {citations.map((c) => (
        <li key={c.chunk_id}>
          <span className="ref">[{c.ref}]</span> {c.document_title}
          {c.section ? `, ${c.section}` : ""}, trang{" "}
          {c.end_page && c.start_page && c.end_page > c.start_page ? `${c.start_page}–${c.end_page}` : c.page}
          <span className="muted small"> — {c.source}</span>
        </li>
      ))}
    </ul>
  );
}
