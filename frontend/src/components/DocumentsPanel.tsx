import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { DocumentOut } from "../types";

export default function DocumentsPanel() {
  const [docs, setDocs] = useState<DocumentOut[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const formRef = useRef<HTMLFormElement>(null);

  const refresh = useCallback(() => {
    api.listDocuments().then(setDocs).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(refresh, [refresh]);

  // Polling khi còn tài liệu đang xử lý
  const processing = docs.some((d) => d.status === "processing");
  useEffect(() => {
    if (!processing) return;
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [processing, refresh]);

  async function onUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const file = form.get("file");
    if (!(file instanceof File) || !file.name) return;
    // bỏ trường rỗng để server dùng giá trị mặc định
    for (const [k, v] of Array.from(form.entries())) if (v === "") form.delete(k);
    setUploading(true);
    setError(null);
    try {
      await api.uploadDocument(form);
      formRef.current?.reset();
      refresh();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setUploading(false);
    }
  }

  async function act(fn: () => Promise<unknown>) {
    setError(null);
    try {
      await fn();
      refresh();
    } catch (err) {
      setError((err as Error).message);
    }
  }

  return (
    <section>
      <form ref={formRef} className="card" onSubmit={onUpload}>
        <h3>Tải tài liệu PDF</h3>
        <div className="controls">
          <input type="file" name="file" accept="application/pdf,.pdf" required />
          <input name="title" placeholder="Tên giáo trình / tài liệu" />
          <input name="course" placeholder="Học phần" />
          <input name="author" placeholder="Tác giả" />
          <input name="year" type="number" placeholder="Năm" min={1900} max={2100} />
        </div>
        <button className="primary" disabled={uploading}>
          {uploading ? "Đang tải lên…" : "Tải lên"}
        </button>
      </form>

      {error && <div className="banner error">{error}</div>}

      <div className="card">
        <h3>Tài liệu ({docs.length})</h3>
        {docs.length === 0 && <p className="muted">Chưa có tài liệu nào.</p>}
        <table>
          <thead>
            <tr>
              <th>Tên</th>
              <th>Học phần</th>
              <th>Trang</th>
              <th>Trạng thái</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.id}>
                <td>
                  {d.title}
                  <div className="muted small">{d.filename}</div>
                </td>
                <td>{d.course ?? "—"}</td>
                <td>{d.num_pages || "—"}</td>
                <td>
                  <span className={`badge ${d.status}`}>{d.status}</span>
                  {d.error && <div className="small error-text">{d.error}</div>}
                </td>
                <td className="row-actions">
                  <button disabled={d.status === "processing"} onClick={() => act(() => api.reindexDocument(d.id))}>
                    Index lại
                  </button>
                  <button
                    className="danger"
                    disabled={d.status === "processing"}
                    onClick={() => {
                      if (confirm(`Xoá "${d.title}"?`)) act(() => api.deleteDocument(d.id));
                    }}
                  >
                    Xoá
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
