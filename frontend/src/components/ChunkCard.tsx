import { useState } from "react";
import type { ChunkHit } from "../types";

export default function ChunkCard({ hit, index }: { hit: ChunkHit; index: number }) {
  const [open, setOpen] = useState(false);
  const long = hit.text.length > 360;
  const text = open || !long ? hit.text : hit.text.slice(0, 360) + "…";
  const pages = hit.start_page === hit.end_page ? `${hit.page}` : `${hit.start_page}–${hit.end_page}`;

  return (
    <article className="chunk">
      <header>
        <strong>
          [{index + 1}] {hit.document_title}
        </strong>
        <span className="muted small">
          {hit.section ? `${hit.section} · ` : ""}trang {pages} · chunk #{hit.chunk_id}
        </span>
      </header>
      <p>{text}</p>
      <footer className="small muted">
        <span>điểm {hit.score}</span>
        <span>BM25: {hit.bm25_rank ?? "—"}</span>
        <span>FAISS: {hit.faiss_rank ?? "—"}</span>
        {long && (
          <button className="link" onClick={() => setOpen(!open)}>
            {open ? "Thu gọn" : "Xem thêm"}
          </button>
        )}
      </footer>
    </article>
  );
}
