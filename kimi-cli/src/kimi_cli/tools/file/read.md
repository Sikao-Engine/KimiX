Read a UTF-8 text file and return line-numbered content.
file_path: path or list. offset/limit/max_char/char_offset: scalar, or one per file. Lines over ${MAX_LINE_LENGTH} chars truncated; ${MAX_LINES} lines per file; bytes scale with context (≥${MAX_BYTES}, up to 1MiB). Negative offset = tail. A glob path reads up to ${MAX_FILES} files. Prefer glob/grep to find, then read.

Rich formats (one per call; scalar params apply to every file):
- Archives (zip/jar/war/apk/whl/cbz, tar/tgz/tbz2/txz, bare gz/bz2/xz): a zip path lists up to 500 root entries; archive_member="src/main.py" reads one member (forward slashes; backslash rejected). Binary members get a notice.
- SQLite (.sqlite/.sqlite3/.db/.db3): db path lists tables; sql_table/sql_* paginate rows; sql_query runs read-only SELECT (≤1000 rows; no ;, comments, LIMIT/UNION/ATTACH).
- PDF: text layer page by page (`# ── Page N ──`); scanned PDFs need pdf_page. Stops at 500 pages. pdf_page=3 renders page 3 as PNG (needs image_in; DPI falls back 150→96→72).
- Documents: render_markdown=True renders .docx as markdown and .md/.html as plain text; False = legacy extractor.
- Profiles: .cpuprofile / *.sample.txt → bottleneck summary; profile_raw=True returns raw data.
- Conflicts: unresolved git conflict blocks append a footer with ids. read conflict://<N> (/ours, /theirs, /base) inspects one block; <path>:conflicts indexes the file; resolve via write({ path: "conflict://<N>", content }).
