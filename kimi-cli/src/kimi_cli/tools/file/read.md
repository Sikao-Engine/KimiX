Read a UTF-8 text file and return line-numbered content.
file_path: path or list. offset/limit/max_char/char_offset: scalar or per file. Lines > ${MAX_LINE_LENGTH} chars truncated; ${MAX_LINES} lines/file; bytes scale with context (≥${MAX_BYTES}, up to 1MiB). Negative offset = tail. Glob path reads up to ${MAX_FILES} files. Prefer glob/grep then read.
Progressive: outline=true returns a compact outline (classes/methods/functions, signatures, line ranges, imports); symbol="Class.method" reads its span; unchanged re-read in same epoch returns a compact pointer (force_reread=true re-emits).
Rich formats (scalar params apply per file):
- Archives (zip/jar/war/whl/cbz/tar/gz/bz2/xz): zip path lists up to 500 entries; archive_member="src/main.py" reads a member (forward slashes; backslash rejected); binary gets a notice.
- SQLite (.sqlite/.sqlite3/.db/.db3): db lists tables; sql_table/sql_* paginate; sql_query read-only SELECT (≤1000 rows; no ;, comments, LIMIT/UNION/ATTACH).
- PDF: text layer by page (`# ── Page N ──`); scanned needs pdf_page; stops at 500 pages; pdf_page=3 renders PNG (needs image_in; DPI 150→96→72).
- Documents: render_markdown=True for .docx/.md/.html; False = legacy extractor.
- Profiles: .cpuprofile/*.sample.txt → bottleneck summary; profile_raw=True raw data.
- Conflicts: unresolved blocks add a footer with ids; read conflict://<N> (/ours,/theirs,/base) or <path>:conflicts; resolve via write({ path: "conflict://<N>", content }).
