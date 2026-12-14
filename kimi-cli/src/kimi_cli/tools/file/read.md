Read a UTF-8 text file and return line-numbered content.
file_path: path or list. offset/limit/max_char/char_offset: scalar, or one per file. Lines over ${MAX_LINE_LENGTH} chars truncated; ${MAX_LINES} lines per file; bytes scale with context (≥${MAX_BYTES}, up to 1MiB). Negative offset = tail. A glob path reads up to ${MAX_FILES} files. Prefer glob/grep to find, then read.

Rich formats (one per call; scalar params apply to every file):
- Archives (zip/jar/war/apk/whl/cbz, tar/tgz/tbz2/txz, bare gz/bz2/xz): a zip path lists up to 500 root entries; archive_member="src/main.py" reads one member as text. Traversal (.., absolute, backslash) rejected; binary members get a notice.
- SQLite (.sqlite/.sqlite3/.db/.db3): a db path lists tables with counts; sql_table/sql_where/sql_order/sql_limit/sql_offset paginate rows; sql_query runs read-only SELECT (≤1000 rows; rejects ;, comments, LIMIT/UNION/ATTACH).
- PDF text: extracts the text layer page by page, each page marked `# ── Page N ──`; a scanned PDF has no layer and needs pdf_page. Stops at 500 pages and marks the cut.
- PDF images: pdf_page=3 renders page 3 as PNG (needs image_in); DPI falls back 150→96→72 on over-budget.
- Documents: render_markdown=True renders .docx as markdown (headings, code fences, pipe tables) and .md/.html as clean text; False uses the legacy extractor.
- Profiles: .cpuprofile / *.sample.txt returns a bottleneck summary (hot paths, top-20 self time, idle excluded); profile_raw=True returns raw data.
- Conflicts: reading a file with unresolved git conflict blocks appends a footer with conflict ids. read conflict://<N> (plus /ours, /theirs, /base) inspects one block; <path>:conflicts indexes the file. Resolve via write({ path: "conflict://<N>", content }).
