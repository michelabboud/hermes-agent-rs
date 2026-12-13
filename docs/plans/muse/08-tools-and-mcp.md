# Agent tools and connections

**Goal** Read documents and notebooks, discover and call deferred tools, manage connections, connect remote MCP servers,
use web and media providers, and handle browser dialogs and saved logins. Verify all seven parts from normal agent turns.

**State today** `hermes-tools::file_read::read_file_payload` reads text and rejects binary documents.
`hermes-tools::catalog::search_catalog` ranks tools, while `hermes-agent::agent::Agent` sends every
registry schema directly and has no discovery bridge. The core builder has no manage_connections or manage_catalog.
`hermes-tools::mcp_tools::McpClient::connect` starts stdio only. `web_extract::convert_body` rejects PDF,
and `hermes-media::WebSearchClient` supports DDGS, Brave, Tavily and Exa. The core builder passes Brave credentials only.
`image_generate::resolve_provider` admits fal, DeepInfra and OpenAI, and `video_generate_payload` admits fal.
`browser_dialog_handler` and `browser_vault_handler` return refusals. `CdpClient::call_inner` drops CDP events.

**Upstream reference** Paths beginning with `tools/`, `agent/`, `browser/`, `plugins/` and `hermes_cli/`
in Read first refer to the read-only Python checkout. The implementation target is Rust commit `2c2ff29`.

**Threat sketch** Dev mode: not set by the owner yet; credential paths are written to the strictest level. Keep every admitted upload, fetch, parse and RPC bounded.
- Untrusted files and web pages can exhaust parsers. Cap the raw bytes and decoded output, even after decompression.
- A model or hostile page can induce calls outside a profile. Build the catalogue from its actual scoped registry.
- A malicious MCP server can send a callback, redirect or fake issuer. Bind consent, credentials and token storage.
- A provider can return a private URL or a signed one. Revalidate every hop and scrub secrets from results and logs.
- A page can swap tabs or documents during vault approval. Bind the exact origin and document to the scoped fill.

**Decisions**

- A. Share bounded Poppler PDF parsing across local and web reads. It gives page coverage with local tools. Python's
  anydoc PDF layout and hosted OCR require different dependencies. Prefer native OOXML for DOCX/XLSX and the pinned
  opt-in anydoc adapter for other Office files over a full interpreter dependency for common reads.
- B. Reuse Rust's BM25 and existing policy wrappers with the upstream three-tool bridge. Dynamic direct schema injection
  would give a different model-facing contract and could bypass the wrapper's admission decisions.
- C. Bind catalogue writes and connection actions to the profile and session. Direct background installs cannot verify
  per-row desktop approval. Detached authorization links use the upstream headless workflow.
- D. Extend the lazy MCP client with one wire seam. Replacing stdio with a new SDK would replace its tested lifecycle,
  deadlines and discovery caps. TLS verification stays on, and cross-origin auth redirects require a fresh binding.
- E. Preserve the direct fetcher as the default when no extract backend is configured. An explicit search/extract pin
  fails visibly so a missing key cannot bill another provider.
- F. Reuse the guarded media output path and implement each provider's wire separately. Vendor capability differences
  make a single generic request unsafe for edits and references. xAI public storage requires opt-in here.
- G. Share the actor for each admitted browser, and bind vault writes to its page session. JS-only dialog probing misses
  native dialogs, and filling by unfenced selectors can put a secret in another document. Keep a separate encrypted
  Rust vault format to avoid rewriting Python vault data. Preserve metadata and model-facing actions.

**Interfaces**

- Configuration, signatures and wire objects are specified in the owning tasks. Paths in the table are Rust basenames,
  and the Files blocks name exact paths. Each task has a single owner. Start the next ready task after close-out.
- Tool JSON is dispatched through the existing `ToolRegistry` contract. SQL is unchanged. The vault and OAuth
  stores are profile files with their own locks. No migration modifies the Python checkout or state database.
- Desktop host work depends on the authenticated session and request-delivery seam in
  `docs/plans/muse/10-desktop.md` (D07a and D08). In detached use, keep the host-free behavior named in each task.

**Tasks**

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| A1 | Local PDF extraction | M | — | file_read.rs |
| A2a | OOXML package and Word extraction | M | A1 | Cargo.lock, file_read.rs |
| A2b | Excel worksheets | M | A2a | file_read.rs |
| A2c | PowerPoint and legacy Office | M | A2b | file_read.rs |
| A3a | Notebook cells | S | A2c | file_read.rs |
| A3b | Notebook outputs | M | A3a | — |
| B1 | Deferred catalogue settings and schemas | M | — | hermes-tools/lib.rs |
| B2 | Search and description wire results | M | B1 | hermes-tools/lib.rs |
| B3 | Agent bridge dispatch | M | B2 | agent.rs, hermes-tools/lib.rs |
| B4 | Profile deferral settings | S | B3 | turn_factory.rs, main.rs |
| C1 | Connection and catalogue arguments | M | — | hermes-tools/lib.rs |
| C2 | Hosted gateway wire client | M | C1 | connections.rs |
| C3 | Hosted connection operations | M | C2 | turn_factory.rs, connections.rs |
| C3b | Interactive connections | M | C3, 10 D07a/D08 | gateway dispatch.rs, state.rs |
| C4 | Hosted tool discovery and invocation | M | B4, C3 | agent.rs, turn_factory.rs |
| C4b | Hosted file staging | M | C4 | connections.rs, gateway.rs |
| C5 | Configured MCP enable | M | C3 | turn_factory.rs, connections.rs |
| C6 | Desktop catalogue contract | M | C1 | connections.rs |
| C6b | Approved desktop catalogue install | M | C6, 10 D07a/D08 | dashboard_api.rs, dashboard_api_ext.rs |
| C7 | Real dashboard toolset inventory | S | C5 | dashboard_api_ext.rs |
| D1 | Streamable HTTP wire | M | — | Cargo.lock, mcp_tools.rs |
| D2 | SSE wire and fallback | M | D1 | mcp_tools/http.rs |
| D3 | Profile transport settings | S | D2 | turn_factory.rs, mcp_tools.rs |
| D4a | OAuth metadata and client binding | M | D3 | turn_factory.rs |
| D4b | OAuth store and refresh | M | D4a | mcp_tools.rs, mcp_tools/http.rs |
| D5a | OAuth start and completion | M | C5, D4b | — |
| D5b | OAuth dashboard routes | S | D5a | dashboard_api_ext.rs |
| D5c | OAuth registration and device flow | M | D5a | — |
| D6 | MCP pings and live catalogue updates | M | B3, D3 | mcp_tools.rs, registry.rs, agent.rs |
| D7a | MCP elicitation requests | M | D6 | mcp_tools.rs |
| D7b | MCP sampling requests | M | D7a | mcp_tools.rs |
| D7c | Bind MCP request hosts | M | D7b | turn_factory.rs, approval.rs |
| E1 | Direct web PDF handling | S | A1 | web_extract.rs |
| E2a | Web provider selection and slots | M | — | turn_factory.rs, web_search.rs |
| E2b | SearXNG and Keenable search | M | E2a | turn_factory.rs, web_search.rs |
| E2c | Firecrawl and Perplexity search | M | E2b, C2 | turn_factory.rs, web_search.rs |
| E2d | Parallel and Codex native search | M | E2c | turn_factory.rs, web_search.rs, codex.rs |
| E2e | xAI web search | M | E2d | turn_factory.rs, web_search.rs |
| E3a | Extract dispatch, Tavily and Exa | M | E1, E2a | turn_factory.rs, web_extract.rs |
| E3b | Other extract backends | M | E2d, E3a | turn_factory.rs |
| F1a | Meta images | M | — | turn_factory.rs, image_generate.rs |
| F1b | Krea submit and poll | M | F1a | turn_factory.rs, image_generate.rs |
| F1c | Krea style, edit and enhance | M | F1b | image_generate.rs |
| F2 | xAI images and edits | M | F1c | turn_factory.rs, image_generate.rs |
| F3a | OpenRouter chat image generation | M | F2 | turn_factory.rs, image_generate.rs |
| F3b | OpenRouter Images API | M | F3a | image_generate.rs |
| F3c | Codex images and edits | M | F3b | turn_factory.rs, image_generate.rs |
| F4 | Nous managed image routing | M | C2, F3b | turn_factory.rs, image_generate.rs |
| F5 | DeepInfra video | M | — | turn_factory.rs, video_generate.rs |
| F6 | OpenRouter video | M | F5 | turn_factory.rs, video_generate.rs |
| F7a | xAI video generation | M | F2, F6 | turn_factory.rs, video_generate.rs |
| F7b | xAI video edit, extend and storage | M | F7a | turn_factory.rs, video_generate.rs |
| G1a | Multiplexed browser CDP session | M | — | hermes-browser/lib.rs |
| G1b | Native browser dialog queue | M | G1a | turn_factory.rs, browser_exec.rs |
| G1c | Browserbase dialog bridge | M | G1b | — |
| G2a | Vault record contract | M | — | Cargo.lock, hermes-browser/lib.rs |
| G2b | Local encrypted vault | M | G2a | Cargo.lock |
| G2c | Vault tool and masked prompt seam | M | G1b, G2b | turn_factory.rs, browser_exec.rs |
| G2d | Password-manager CLI adapters | M | G2c | turn_factory.rs |
| G2e | Bound-page credential fill | M | G2c | cdp_session.rs |
| G2f | One-time code input | M | G2d, G2e | — |
| G2g | CLI and desktop prompt bindings | M | G2f, 10 D07a/D08 | approval.rs, tui.rs, turn_factory.rs |
| G2h | Desktop vault records | M | G2g | gateway dispatch.rs, state.rs |

### A1. Local PDF extraction — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/file_read.rs` (`read_file_payload`, `read_file_spec`), and
`crates/hermes-tools/tests/file_read.rs` (`setup`, `dispatch`). Add `crates/hermes-tools/src/file_read/pdf.rs`.

**Read first** Rust `read_file_payload`, `assemble_text_payload`, `normalize_read_pagination`, and
`execute_code::ExecuteCodeKernel`. Python `tools/file_tools.py:_read_extracted_document`
and `tools/read_extract.py:extract_document_bytes`, `_pdf_page_texts`, `_pdf_coverage_note`, `_needs_ocr_warning`.

**Interface** In `file_read`, re-export `pub(crate) async fn extract_pdf(bytes: &[u8], display: &str)
-> Result<String, String>`. Keep the `read_file` schema keys. Add `extracted_document: true` to extracted results.
`MAX_DOCUMENT_BYTES: usize = 50 * 1024 * 1024`.

**Tests first** In `file_read.rs` under `tests`, add `pdf_uses_extracted_line_offsets` and `pdf_rejects_over_limit`.
Generate a PDF with two uncompressed text pages in a temporary file. Assert a one-line page and a continuation
with `extracted_document` and original byte size. Write a sparse file of 52,428,801 bytes and assert the limit message.
The current reader returns a binary error in both cases. Add unit tests in `pdf.rs` for mixed and empty text layers.

**Do**

1. Match the lowercase resolved suffix after the metadata guard and before the binary bypass. Keep missing documents on the
   existing missing-file path. Open once, require a regular file again on the handle, and read at most 52,428,801 bytes.
   Reject oversize with `Document too large to convert (52,428,801 bytes, limit is 52,428,800)` for that test input.
2. Feed bytes through a private `tempfile::NamedTempFile`. Invoke `pdftotext -enc UTF-8 <temp-path> -` directly with
   null stdin/stderr, piped stdout, no shell, a 20-second timeout, and kill-on-drop. Cap stdout at 50 MiB via
   `AsyncReadExt::take` plus one. Kill and reap on cap or timeout. On launch failure report
   `PDF text extraction requires pdftotext (Poppler)`. Map nonzero status to `PDF is malformed or encrypted`.
3. Split pages on form feed, removing only the terminal separator segment. Trim page text. Count pages with fewer than 20
   trimmed Unicode characters for the coverage note. Prepend the exact `_pdf_coverage_note` text if at least two pages
   are short and they are at least 20% of all pages or number at least ten. Port `_gap_map` with its 20 ranges and
   60-character predecessor snippet. If all pages are blank, render `_needs_ocr_warning` with their page numbers.
   Quote the original display path for the recovery command. Use newline between pages and normalize the final newline.
4. Call `assemble_text_payload` on the rendered UTF-8 and insert the flag. Use the established gutter, tail and character
   bounds. Format binary conversion errors as `Cannot read '{path}' (.pdf): document extraction failed — {error}.`
   Append ` Use terminal utilities to inspect or convert the file.` Update the schema description to list PDF.

**Accept** `cargo test -p hermes-tools --test file_read` passes on a runner with Poppler. Unit coverage and oversize tests
work without Poppler. Check `cargo test -p hermes-tools file_read::pdf` for the pure formatting tests.

**If** The fixture's parser rejects it, generate correct byte offsets for its xref table using the test buffer length before
each object. Poppler supplies text and coverage in this port. Upstream anydoc Markdown layout and hosted OCR are excluded
from the local converter. A blank text layer produces the upstream OCR guidance without uploading document bytes.

### A2a. OOXML package and Word extraction — M, **STRONG**

**Files** Existing `crates/hermes-tools/Cargo.toml`, `Cargo.lock`, `crates/hermes-tools/src/file_read.rs`;
new `crates/hermes-tools/src/file_read/ooxml.rs`. Put tests beside the code in `ooxml.rs`.

**Read first** Rust `file_read::read_file_payload` and `hermes-daemon`'s `Cargo.toml` zip flags. Python
`tools/read_extract.py:_open_zip`, `_zip_xml`, `_extract_docx`, `_joined`.

**Interface** `pub(super) fn extract_docx(bytes: &[u8]) -> Result<String, String>`.
In `ooxml.rs`, `fn read_part(archive: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>, name: &str,
remaining: &mut usize) -> Result<Option<String>, String>`.

**Tests first** `docx_preserves_runs_and_breaks`: a namespaced package with multiple runs, a tab, a break and a
`w:rt` annotation. Expect base text, tab and two lines, excluding annotation. `document_xml_refuses_dtd` and
`package_rejects_expanded_limit` are refused at the reader. Invoke the registered handler in the first test.

**Do**

1. Add the existing workspace-resolved `zip = { version = "9.9.0", default-features = false, features = ["deflate"] }`
   and `roxmltree = "=0.21.3"` for XML. Open the ZIP from a cursor. Never unpack entries to disk.
2. Look up exact package parts by name. Limit the archive to 4096 entries and all inflated XML read to 50 MiB.
   Check declared uncompressed size and read through `take(remaining + 1)`. Decrement only by actual inflated bytes.
   Reject invalid UTF-8. Parse with roxmltree's default DTD prohibition and a 500,000-node limit per document.
   Missing required parts say `Missing {name}`. Report malformed or prohibited XML with the part name, excluding its body.
3. Read `word/document.xml` in WordprocessingML namespace. For each paragraph `p`, join `t`, tabs and line breaks
   in traversal order, skipping all descendants of `rt`. Split breaks, apply `_joined`, and use
   `DOCX contains no extractable text` if empty. Dispatch bounded bytes from `read_file_payload` on a blocking worker.
   Use A1's common extraction result assembly and name DOCX in `read_file_spec`.

**Accept** `cargo test -p hermes-tools file_read::ooxml` passes and the existing read tests still pass.

**If** An XML part has an unexpected prefix, match namespaces by URI. Never admit an external relationship or archive
symlink.

### A2b. Excel worksheets — M

**Files** Existing `crates/hermes-tools/src/file_read/ooxml.rs` (`read_part`), `crates/hermes-tools/src/file_read.rs`
(`read_file_payload`, `read_file_spec`). Unit tests in `ooxml.rs`.

**Read first** Python `tools/read_extract.py:_extract_xlsx`, `_xlsx_string_text`, `_sheet_rows`, `_col_index`,
`_cell_value`. Rust A2a's ZIP budget and A1's result assembly.

**Interface** `pub(super) fn extract_xlsx(bytes: &[u8]) -> Result<String, String>`.

**Tests first** `xlsx_visible_sheets_keep_sparse_columns` covers shared strings with ruby, inline text, cells A1/C1,
a cached value, a boolean, an error and a hidden sheet. Assert heading, literal tabs, `TRUE`, `#ERROR`, and no
hidden text. `xlsx_clamps_rows_and_columns` includes row 5001 and column IW, both omitted. The current reader refuses XLSX.

**Do**

1. Use A2a's shared byte budget. Open optional `xl/sharedStrings.xml` and `xl/_rels/workbook.xml.rels`.
   Open required `xl/workbook.xml`. Follow worksheet relationships in workbook order. Reject external relationships,
   normalize internal paths under `xl/`, and skip missing, hidden and veryHidden worksheets.
2. In each sheet cap at 5000 row elements and 256 columns (A through IV). Convert column letters from bijective base 26,
   use the next column when no reference is given, and preserve gaps with empty strings. Read base text from direct
   `t` and `r/t` children of shared and inline strings. Drop phonetic runs.
3. Read `v` as cached text including for formulas. Map `b` values `1`, `true`, `TRUE` to `TRUE` and others
   to `FALSE`. Missing shared string index gives empty. For `e`, keep `v` or use `#ERROR`.
   Remove trailing all-blank rows. Render `# ── Sheet: {name} ──`, tab-separated lines or `(empty)`, then a blank line.
   Use `XLSX has no visible sheets with content` if all sheets were skipped.
4. Dispatch `.xlsx` in the bounded document branch and update `read_file_spec`.

**Accept** `cargo test -p hermes-tools file_read::ooxml` passes.

**If** An optional XML part is malformed, preserve upstream's fallback to an empty part. A package budget error is fatal.

### A2c. PowerPoint and legacy Office extraction — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/file_read.rs` (`read_file_payload`, `read_file_spec`),
`crates/hermes-tools/src/file_read/pdf.rs` (factor bounded subprocess output); new
`crates/hermes-tools/src/file_read/anydoc.rs` with unit tests.

**Read first** Python `tools/read_extract.py:ANYDOC_EXTENSIONS`, `_extract_anydoc_bytes`, `_anydoc_missing_error`,
`_finalize_anydoc_text`; Python `pyproject.toml` pin for `firecrawl-anydoc`.

**Interface** `pub(super) async fn extract_anydoc(bytes: &[u8], display: &str) -> Result<String, String>`.
`HERMES_ANYDOC_PYTHON` selects an absolute executable path at process launch. Default `python3` on PATH.

**Tests first** `legacy_suffixes_dispatch_to_anydoc` covers all admitted suffixes including `.pptx`; today all refuse.
`anydoc_empty_output_fails` passes whitespace and expects `Document contains no extractable text`.
`anydoc_pipe_never_interprets_path_as_code` supplies a quoted filename and asserts only its bytes reach the helper.

**Do**

1. Admit `.doc`, `.docm`, `.ppt`, `.pps`, `.pot`, `.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.xls`,
   `.xlsm`, and `.xlsb`. Keep DOCX/XLSX on the native paths. Use the pinned upstream `firecrawl-anydoc==0.2.4`
   in an operator-provisioned Python 3.14+ interpreter. There is no on-demand package install.
2. Invoke Python with `-I -c` and a constant script. Import `anydoc`, read `sys.stdin.buffer`, call
   `anydoc.to_markdown_bytes(data)`, and write UTF-8 stdout. Use exit 75 for import failure and 76 for conversion
   failure. Check the import module against `_anydoc` in the Python source. Reuse A1's timeout and output cap, write
   stdin concurrently with reading, close stdin on completion, and keep stderr null. Keep the user path out of argv.
3. On import failure say `This format needs firecrawl-anydoc 0.2.4 in HERMES_ANYDOC_PYTHON; convert it via terminal.`
   On conversion failure say `Document conversion failed (malformed, encrypted, or unsupported input)`. Prepend the
   A1 error wrapper and normalize successful output to one trailing newline. Strip inherited provider credentials from
   the child environment. Keep platform-required executable lookup variables from the existing subprocess pattern.

**Accept** `cargo test -p hermes-tools file_read::anydoc` passes using a fake executable for wire tests where supported.
On a runner with the pinned converter, read a two-slide PPTX and a legacy DOC, expecting ordered slide and paragraph text.

**If** The interpreter lacks the package, preserve the action message. The adapter deliberately differs from Python's
self-install and five-minute retry to keep installation under operator control. ODT/ODS/ODP/RTF/EPUB and SQLite are separate
scope.

### A3a. Notebook cells — S

**Files** Existing `crates/hermes-tools/src/file_read.rs` (`read_file_payload`, `read_file_spec`), new
`crates/hermes-tools/src/file_read/notebook.rs` (inline tests).

**Read first** Python `tools/read_extract.py:_extract_notebook`, `_source_text`, `_joined` and
`tools/file_tools.py:_read_extracted_document`. Rust `file_read::assemble_text_payload`.

**Interface** `pub(super) fn extract_notebook(bytes: &[u8], display: &str) -> Result<String, String>`.

**Tests first** `notebook_renders_cell_kinds_and_legacy_worksheets` feeds v4 cells and v3 worksheets through the handler.
Expect per-kind counters, raw heading without a number and concatenated source. Today it prints raw JSON.
`invalid_notebook_falls_back_to_text` asserts ordinary pagination on malformed JSON.

**Do**

1. Read `.ipynb` via the bounded document branch before the UTF-8 binary sniff. Decode lossy UTF-8, strip BOM,
   and parse JSON using existing serde_json. Prefer an array at `cells`; otherwise walk `worksheets[].cells[]`.
2. Render `# ── Markdown cell {n} ──`, `# ── Code cell {n} ──`, and `# ── Raw cell ──`.
   Keep counters per kind. Join string fragments in `source`, remove trailing newlines, and add an empty line after
   each rendered cell. Skip unknown kinds. Return the exact empty/bad-root messages from `_extract_notebook`.
3. Use A1's extracted pagination. For parse/render error use ordinary text. If the capped read detects oversize,
   return a document budget error. Do not re-read it through the unbounded text branch. Add notebooks to the schema.

**Accept** `cargo test -p hermes-tools file_read::notebook` passes.

**If** A notebook has both arrays, even an empty v4 `cells` wins. Keep raw source when no cells are readable.

### A3b. Notebook outputs — M

**Files** Existing `crates/hermes-tools/src/file_read/notebook.rs` (`extract_notebook` and inline tests).

**Read first** Python `tools/read_extract.py:_clean_stream_text`, `_notebook_output_text`, `_notebook_outputs`,
`_base64_bytes`, `_human_size`. Rust A3a's cell renderer.

**Tests first** `notebook_outputs_prefer_text_and_hide_binary` tests ANSI and CR redraws, traceback, v3 `pyout`,
a widget, image and HTML. Assert final text and sized placeholders with raw payloads absent.
`notebook_cell_output_caps_at_20000_chars` asserts the omitted count and v3/v4 jq pointer. A3a renders source only.

**Do**

1. For code cells render `# ── Output (cell {n}) ──` after source and a blank line when output is nonempty.
   Join string/list text, strip ANSI and keep the final nonempty carriage-return frame per line after CRLF normalization.
2. Handle `stream`, `error`/`pyerr`, `execute_result`, `display_data` and `pyout` in the Python priority order.
   Use `Error: {ename}: {evalue}`, traceback lines, `[interactive widget — omitted]`, then plain text, Markdown,
   image placeholder based on estimated decoded bytes, HTML placeholder in characters, or MIME names. For v3 use
   `text`, `png`, `jpeg`, `svg`, and `html` fields. Use Python's comma grouping and round-to-even kilobytes.
3. Cap the joined outputs at 20,000 Unicode characters per code cell and append the upstream truncation hint with the
   original filename shell-quoted once and the exact array indices in the jq pointer. Never include embedded image bytes.

**Accept** `cargo test -p hermes-tools file_read::notebook` passes.

**If** JSON map order differs between runtimes for multiple image MIME keys, keep deterministic map order in Rust.

### B1. Deferred catalogue settings and schemas — M

**Files** Existing `crates/hermes-tools/src/catalog.rs` (`build_catalog`, `build_catalog_listing`, inline tests) and
`crates/hermes-tools/src/lib.rs` (catalogue export block).

**Read first** Python `tools/deferral.py:ToolSearchConfig`, `is_deferrable_tool_name`, `listing_token_budget`,
`bridge_tool_schemas` and `assemble_tool_defs`; `hermes_cli/config_defaults.py:DEFAULT_CONFIG`.
Rust `catalog::build_catalog_listing` and `registry::HermesToolRegistry::definitions`.

**Interfaces**

```rust
pub struct ToolSearchConfig { /* private fields */ }
impl ToolSearchConfig {
    pub fn from_raw(raw: Option<&serde_json::Value>) -> Self;
    pub fn is_deferred(&self, name: &str) -> bool;
}
pub fn assemble_deferred(
    original: &[serde_json::Value], config: &ToolSearchConfig, context_length: Option<usize>,
) -> (Vec<serde_json::Value>, Vec<CatalogEntry>);
```

**Tests first** `deferral_auto_replaces_only_deferred_tools` preserves read_file and clarify and hides todo_list and
mcp__time__now. `deferral_off_and_empty_override` pins legacy false and explicit empty list. `deferral_listing_budget`
uses 0% and expects bare bridge; a larger window includes the listing. There is no current assembly function.

**Do**

1. Read `tools.tool_search`: `enabled: auto`, `listing: auto`, `threshold_pct: 5`, `search_default_limit: 5`,
   `max_search_limit: 25`, `listing_max_tokens: 4000`. Respect the exact aliases and clamp bounds from
   `ToolSearchConfig.from_raw`. Absent/invalid `defer` uses the full curated list in `DEFAULT_CONFIG`. An explicit
   array replaces the list. Legacy false disables. Derive Clone and Debug for the settings with private fields. Use
   `min(listing_max_tokens, floor(context * pct / 100))` with
   the 10,000-token percentage leg when context is unavailable.
2. In `is_deferred`, classify explicit names and `mcp__` names; keep the bridge names eager. The port's flat
   `ToolSpec` lacks plugin toolset metadata. For dynamic tools registered by this plan, reserve `connectors__` (C4).
   Keep unrelated built-ins eager. Take the caller's scoped list as the only source of callable tools.
3. Strip any existing bridge definitions. Partition and run existing `build_catalog` on deferred tools. With
   `off` or an empty catalogue, return the original nonbridge definitions. Otherwise append three schemas
   from `bridge_tool_schemas`, in order. Embed the existing full/names/bare listing in tool_search.
   Read schemas, including optional legacy fields, directly from that exact Python symbol.

**Accept** `cargo test -p hermes-tools deferral_` passes.

**If** No context length is upstream of a caller, pass `None`; it has a defined budget with no model lookup.

### B2. Tool search and description results — M

**Files** Existing `crates/hermes-tools/src/catalog.rs` (`search_catalog`, `describe_entry`),
`crates/hermes-tools/src/lib.rs`.
New `crates/hermes-tools/src/catalog/bridge.rs` with inline tests.

**Read first** Python `tools/deferral.py:_string_list_arg`, `_shared_tool_record`, `dispatch_tool_search`,
`dispatch_tool_describe`; Rust `catalog::short_desc`, `search_catalog`, `CatalogEntry`.

**Interface** `pub fn read_tool_bridge(name: &str, args: &Value, scoped: &[CatalogEntry], cfg: &ToolSearchConfig)
-> Option<Result<Value, String>>`. In the same module add `pub fn register_tool_search(
registry: &HermesToolRegistry, scoped: Arc<[CatalogEntry]>, cfg: ToolSearchConfig) -> ContractsResult<()>`.
This registers `tool_search` and `tool_describe` as read-only handlers when B1 activates.

**Tests first** `search_groups_queries_and_deduplicates_records`: use two queries matching one catalogue tool.
Both groups name it, while `tools` contains a single record. `describe_bounds_and_names`: duplicate exact name
and unknown name, then 11 unique names. Expect one description, one `not_found`, and an error on the latter call.
`search_reports_available_sources_on_miss`: no lexical matches and two named sources. The helpers currently return
only raw hit rows, with no bridge response shape. `tool_search_registration_is_dispatchable` builds a scoped
catalogue, registers the read bridge, and dispatches search through the registry. Expect `total_available:1`.

**Do**

1. Validate `queries` and `names` as in `_string_list_arg`: accept bare string as a singleton, trim, drop blanks,
   dedupe describe only, and cap at seven queries or ten describe names. Copy its field-specific errors and retry hints.
2. Clamp requested limit to 1 through the configured max using the configured default if absent or malformed.
   Return `{"queries":[],"total_available":0,"results":[],"tools":{}}` with populated groups
   `{"query":"...","matches":["..."]}`. On a miss attach `available_sources` in sorted order and Python's hint.
   Share records by name with `source`, `source_name`, `description`, `required`. Clip description at 500
   Unicode characters plus ellipsis and required names at 32 fields / 64 characters.
3. For describe, return `{"tools":{"name":{"description":"...","parameters":{}}}}`. Add `not_found` only
   when needed with the exact `dispatch_tool_describe` hint. The scope has only catalogue entries; do not query a
   global registry to explain absent names. C4 adds hosted source metadata using the current profile's grant.
4. Bind both read schemas through `register_with_handler_opts`, parallel_safe true. Capture only the provided
   scoped entries and settings. Agent calls may use `read_tool_bridge` with a fresher allowlisted snapshot.
   Keep `tool_call` in the policy-wrapped Agent path in B3, with no directly bound nested-dispatch handler.

**Accept** `cargo test -p hermes-tools catalog::bridge` passes.

**If** An entry's JSON lacks parameters, use an empty object. Result names are exact and case-sensitive after trimming.

### B3. Deferred tool invocation through the agent — M, **STRONG**

**Files** Existing `crates/hermes-agent/src/agent.rs` (`AgentConfig`, `Agent::run_conversation_with_images`),
`crates/hermes-tools/src/catalog/bridge.rs`, `crates/hermes-tools/src/lib.rs`. Agent inline tests in `agent.rs`.

**Read first** Python `tools/deferral.py:normalize_tool_call_entries`, `resolve_underlying_call`,
`validate_deferred_call_args`, `tools/calls.py:_dispatch_bridge_tool`; Rust
`registry::HermesToolRegistry::dispatch`, `turn_factory::DenyPromptRegistry`'s dispatch, and `agent::value_to_content`.

**Interface** `pub fn resolve_tool_bridge_calls(args: &Value, scoped: &[CatalogEntry]) -> Result<Vec<ToolCall>, String>`.
Add `pub tool_search: hermes_tools::ToolSearchConfig` to `AgentConfig`.

**Tests first** `agent_defers_then_searches_describes_and_calls` uses scripted model chunks and one registered deferred
test tool. Assert all three model schemas, description, ordered result, and the original outer call ID in the transcript.
`agent_bridge_calls_pass_through_policy_gate` denies a real nested call using the outer registry and asserts zero handler
invocations. `agent_bridge_rejects_out_of_scope_and_self_calls` sends a missing name and tool_call itself.
Today no bridge is advertised or dispatched.

**Do**

1. In `resolve_tool_bridge_calls`, port normalization including singleton object and JSON string forms, the legacy
   name/arguments shape, blank args as `{}` and the exact field errors. Require an exact scoped name. Use
   `'{name}' is not available in this session. Use tool_search to find tools you can call.` for a miss.
   Validate the entire structural batch before calling anything. Reject directly calling hidden names through the model.
2. In `Agent::run_conversation_with_images`, build from `self.tools.list()` so wrapper filters apply before assembly.
   Advertise the bridge schemas in the real model request. When deferral is active, dispatch search and describe to
   `read_tool_bridge`. Dispatch each nested call in order through the same `self.tools.dispatch` as a direct tool.
   Leave the bridge outer ID and name paired in the persisted exchange. Use the current envelope and include each
   nested name, payload and error status. Do not expose access to an unwrapped registry or pass a bridge through itself.
3. Run the registry's concrete schema checker for the nested call. Test the applicable approval wrapper with an unsafe
   operation denied through a synthetic tool. After one nested call starts, never retry the batch automatically.

**Accept** `cargo test -p hermes-agent agent_bridge` and
`cargo test -p hermes-agent agent_defers_then_searches_describes_and_calls` pass.

**If** The port's schema checker lacks a Python JSON Schema constraint, keep the underlying tool's ordinary policy and
handler path. Do not promise new global JSON Schema support in this task. Add concrete tests when a nested handler
relies on a constraint the Rust checker does not cover.

### B4. Load deferral settings in production turns — S

**Files** Existing `crates/hermes-agent/src/turn_factory.rs` (config readers and cron agent creation),
`crates/hermes-cli/src/main.rs` (`chat_agent_config`, fallback config creation), with inline tests.

**Read first** Rust `turn_factory::config_max_turns_at`, `chat_agent_config`, `AgentConfig::new`;
Python `tools/deferral.py:_config_from_loader`, `tools/schemas.py:_compute_tool_definitions`.

**Interface** `pub fn tool_search_config_at(profile_home: &Path) -> hermes_tools::ToolSearchConfig`.

**Tests first** `profile_tool_search_off_is_loaded` uses a temporary profile and asserts eager schema behavior
after writing `tools: {tool_search: false}`. Add a sibling to `chat_agent_config_applies_max_turns_cap` asserting
the CLI reads the same profile setting. Today the setting is unused.

**Do** Use the same profile-resolved YAML reader as `config_max_turns_at`, pass the `tools.tool_search` node to B1,
and set `config.tool_search` at both normal chat and cron creation. Carry it unchanged during fallback model switch.

**Accept** `cargo test -p hermes-agent profile_tool_search_off_is_loaded` and
`cargo test -p hermes-cli chat_agent_config` pass.

**If** A surface creates an AgentConfig directly without a profile, retain the B1 defaults.

### C1. Connection and catalogue argument contracts — M

**Files** New `crates/hermes-tools/src/connections.rs` with inline tests; existing `crates/hermes-tools/src/lib.rs`
for the module export.

**Read first** Python `tools/connectors/tool.py:MANAGE_CONNECTIONS_SCHEMA`,
`tools/connectors/targets.py:normalize_targets`, `validate_action`, `_validate_accounts`,
and `tools/connectors/catalog_tool.py:MANAGE_CATALOG_SCHEMA`, `_check_args`. Rust `registry::handler_fn`.

**Interfaces** `pub fn manage_connections_spec() -> ToolSpec`, `pub fn manage_catalog_spec() -> ToolSpec`.
`pub enum ConnectionAction { Display, Status, Connect, Reconnect, Rename, Enable, Authorize }`.
`pub struct HostedTarget { pub name: String, pub alias: Option<String>, pub to: Option<String> }`.
`pub struct ConnectionRequest { pub action: ConnectionAction, pub hosted: Vec<HostedTarget>, pub mcp: Vec<String> }`.
`pub fn parse_connection_request(args: &Value) -> Result<ConnectionRequest, String>`.
`pub fn validate_manage_catalog(args: &Value) -> Result<(), String>`.

**Tests first** `connection_targets_keep_kind_order_and_alias` covers default status, lowercase trim, stable dedup and
single/multi target forms. `connection_rejects_cross_kind_and_model_credentials` covers MCP target in hosted action,
injected URL and denied install. `catalog_rejects_model_selected_source_profile_and_ref` covers unknown top-level
and nested fields. Tests fail until schemas and parser exist.

**Do**

1. Copy the two Python schemas, using the exact case-sensitive JSON keys. Default action status and normalize target
   names to lowercase. Dedup hosted by name/alias and MCP by name while retaining order. Reject unknown object keys
   before dispatch. Match the seven actions and exact validation messages from `targets.py`.
2. Alias validation is `^[a-z0-9][a-z0-9-]{0,31}$`. Require exactly one aliased target, permit a vendor label as
   an existing account identifier for rename/reconnect, require `to` for rename and validate it. Keep the Python
   errors for retired install and unsupported disconnect/delete/revoke.
3. Validate manage_catalog as desktop-only at its future handler. Its parser accepts action search/install, kind
   plugin/skill, query, items and reason. Each install item is exactly `{"kind":"plugin","id":"catalog-id"}` or
   kind skill. Reject other fields before any lookup. Use `_check_args` messages.

**Accept** `cargo test -p hermes-tools connections::` passes.

**If** `mcp: "false"` arrives, require a JSON boolean. This deliberately avoids Python's truthy-string ambiguity.

### C2. Hosted connection gateway client — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/connections.rs` (declare submodule); new
`crates/hermes-tools/src/connections/gateway.rs` (inline tests).

**Read first** Python `tools/connectors/gateway/client.py:ConnectorClient` (`list_connectors`, `connections`,
`account_status`), `tools/connectors/gateway/wire.py:ConnectorListResponse`, `ConnectorConnectionsResponse`,
`tools/connectors/portal/client.py:PortalConnectorClient` (`list_accounts`, `rename_account`).
Rust `hermes_media::HttpTransport::execute_limited` and `ReqwestTransport::no_redirect`.

**Interface** `pub struct ConnectorGateway` with `pub fn new(http: Arc<dyn HttpTransport>, gateway_origin: String,
portal_origin: String, bearer: String) -> Result<Self, String>`. Methods return `Result<Value, String>`:
`pub async fn list(&self) `, `pub async fn accounts(&self)`, `pub async fn mint(&self, body: Value)`,
`pub async fn rename(&self, id: &str, alias: &str)`. Private fields, no derived Debug.

**Tests first** `connector_list_uses_cursors_and_twenty_page_limit`, `connector_mint_never_retries`,
`connector_account_path_is_encoded_once`. Record wire with fake transport. A 307 to another host must be returned
as an error with no follow-up, 503 mint emits exactly one request, and account ID slash is one encoded segment.
No gateway client currently exists in the Rust tool crate.

**Do**

1. Validate configured HTTPS origins at construction, with loopback HTTP accepted for tests. Require host, reject
   userinfo, query and fragments. Pin allowed destinations to the parsed gateway and portal origins.
   Add `Authorization: Bearer` only to calls built by this client. Use no-redirect transport, 2 MiB cap, timeout
   per request and safe status-only diagnostics. Exclude request/response bodies and headers from errors.
2. Implement GET gateway `/v1/connectors?limit=50[&cursor=...]` -> `{"items":[...],"nextCursor":null}`.
   Encode cursor as a query value. Read at most 20 pages; return `connector list pagination incomplete` if still open.
   POST gateway `/v1/connectors/connections` takes `connectors`, `reinitiate`, optional `alias` or
   `connectionId`, and `initiator:"agent_tool"`. Return the typed `results` and `summary` from wire.py.
3. GET portal `/api/v1/connectors/accounts` -> `{"accounts":[...]}`. PATCH portal
   `/api/v1/connectors/accounts/{connectionId}` with `{"alias":"new"}` -> account object. Validate shapes and
   retain the statuses from `ConnectionStatus`. Preserve a machine-readable conflict versus missing account result
   for C3. No retry on mutations, including timeouts.

**Accept** `cargo test -p hermes-tools connections::gateway` passes.

**If** The origin has a path prefix, use the same join rule as upstream `ConnectorClient._request` so it is kept once.

### C3. Hosted manage_connections operations — M

**Files** Existing `crates/hermes-tools/src/connections.rs` and `crates/hermes-agent/src/turn_factory.rs`
(`build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`, `merged_profile_config_at)).
New `crates/hermes-tools/src/connections/hosted.rs` with inline tests.

**Read first** Python `tools/connectors/managed.py:_status_result`, `_rename_result`, `_prepare`, `_no_card_result`,
`tools/connectors/operation.py:ConnectionOperation.result`, `tools/connectors/gateway/config.py:connectors_available`,
and `tools/managed_tool_gateway.py:_read_user_token_override`. Rust `turn_factory::vision_config_at_with_fallback_model`
for a profile-scoped dependency injection pattern.

**Interface** `pub fn register_manage_connections(&self, gateway: Arc<ConnectorGateway>)
-> hermes_contracts::ContractsResult<()>` on HermesToolRegistry. Add `pub force: bool` to ConnectionRequest.
Config `tools.connectors.enabled: true`. Honor upstream `CONNECTOR_GATEWAY_URL`, `TOOL_GATEWAY_DOMAIN`,
`TOOL_GATEWAY_SCHEME` and `TOOL_GATEWAY_USER_TOKEN`. Default gateway `https://connector-gateway.nousresearch.com`;
portal `https://portal.nousresearch.com`, overridden by `NOUS_PORTAL_BASE_URL`. Token comes from the profile's
secret view, authorized for those destinations. A missing scope or token leaves hosted actions unavailable.

**Tests first** `manage_connections_status_groups_accounts`, `reconnect_active_skips_mint_unless_forced` and
`rename_resolves_alias_then_unnamed_label` use the C2 fake. `no_card_result_omits_connection_ids` expects only
links for initiated targets. No hosted handler exists today.

**Do**

1. Implement status and no-card display via list and account grouping, with optional slug filters. Preserve status if
   account lookup fails. Return `connectors`, the exact Python `hint`, and `unknown` only for missing slugs.
2. For rename match exact alias first, then an unnamed account's label. Use only one matched ID; preserve conflict
   and missing-account messages. Return `renamed:{connector,alias,label}` and Python's `notice`.
3. For connect/reconnect implement `_prepare` selection. Unknown slugs produce failed rows. On reconnect inspect
   target status first, skip active by default, and use repair ID for an existing account. Never retry mint or
   open a browser. Return `status`, `targets` and the Python no-card note; preserve
   `op_id`, `seq`, `deadline_at`, `settled_at`, `settled_by` from `_snapshot_locked`.
   Map `active -> connected`, `initiated -> initiated`, `failed -> failed`.
   Use a 600-second lifetime. Include only HTTPS connect URLs and omit IDs, raw headers and credentials.
4. Register in the core builder only with a valid profile gateway grant. Recheck the scope for handler calls.
   Keep the profile override explicit until the shared Nous portal entitlement and guest bootstrap owners land
   their runtime resolver. Profile `tools.connectors.enabled:false` disables hosted and locally managed activation. Do not
   mint guest identities from this handler. An MCP target with no installed backend
   returns its named unavailable error until C5 wires the backend.

**Accept** `cargo test -p hermes-tools connections::hosted` and the core registry tests pass.

**If** The upstream gateway slug differs from the literal here, use the verified `connector_gateway_origin` value and
fixtures.

### C3b. Interactive connection operations — M, **STRONG**

**Files** Existing `crates/hermes-tui-gateway/src/dispatch.rs` (`dispatch_method`),
`crates/hermes-tui-gateway/src/state.rs` (`AppState`); new
`crates/hermes-tui-gateway/src/state/connection_ops.rs` and existing
`crates/hermes-tools/src/connections/hosted.rs` (`manage_connections` host branch).

**Read first** Python `tools/connectors/operation.py:ConnectionOperation`, `tools/connectors/managed.py:_observe`,
`_display_result`, `tui_gateway/methods_connectors.py:_apply_connection_answer`, `_connection_update` and
`tui_gateway/contracts/connectors_operation.py:ConnectionRespondParams`. Rust `AppState::enqueue_srq`.

**Tests first** `connector_card_does_not_disclose_urls_to_tool_transcript`, `connector_card_wrong_owner_refused`
and `connector_card_resolves_once_on_continue_or_timeout`. C3 implements detached mode only.

**Do**

1. Store one live operation per session with a cryptographic op_id, monotonic sequence and owner. Emit
   `connection.request` and `connection.update` with the upstream target view. Connect/reconnect waits up to
   600 seconds; desktop display waits 300 seconds and lists the connected/newly_connected slugs, plus timed_out.
   Attach the same card host to C5 enable and C6 catalogue where supported.
2. Implement `connection.respond` as `{owner,op_id,result:{targets:[{name,status:"approved"|"skipped",
   detail?,env?}],settled_by?,said?}}` -> `{status:"ok",settled:bool}`. Bind owner to the authenticated peer and
   profile. Validate current operation ID and legal per-target transitions. Replayed replies may not mint a link,
   retry a skipped target or repeat install. Pass credentials only to the approved installer in memory.
3. `connectors.operation.status` and `connectors.operation.wake` take `{owner,op_id}`. Poll one-second with
   upstream bounded windows and respect 429 Retry-After. Wake reads on authorization completion. On missing UI or
   one-shot run use detached C3 mode. Only card transport sees links on interactive turns. Report settled target states
   to the model. Cancel all outstanding waiters on stop and do not publish secret-bearing events to replay.

**Accept** `cargo test -p hermes-tui-gateway connector_card_` and hosted tool tests pass.

**If** The verified desktop owner binding from plan 10 is absent, use C3 detached replies and leave card capability off.

### C4. Discover, describe and invoke hosted connector tools — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/connections/gateway.rs`, `crates/hermes-tools/src/catalog/bridge.rs`,
`crates/hermes-agent/src/agent.rs` (`Agent::run_conversation_with_images`),
`crates/hermes-agent/src/turn_factory.rs` (core assembly).

**Read first** Python `tools/connectors/search.py:connector_entries_by_group`, `remote_schemas_for`,
`tools/connectors/gateway/bridge.py:connector_search_hits`, `connector_describe`,
`tools/connectors/gateway/wire.py:ConnectorSearchResponse`, `ConnectorSchemasResponse`,
`ConnectorExecuteSingleRequest`, `ConnectorExecuteSingleResponse`. Rust B2/B3 and C2.

**Tests first** `connector_hits_follow_query_positions` sends swapped response indexes and expects positional mapping.
`connector_scope_blocks_names_from_other_turns` injects a connector tool absent from the current scope and expects
zero execute requests. `connector_unavailable_keeps_local_hits` simulates 503. B3 has only local catalogue entries.

**Do**

1. Add gateway POST `/v1/connectors/search` with `{"queries":[{"useCase":"query"}]}`; consume
   `results`, `schemas`, `connections`, and `nextSteps`. Match result groups by array position.
   Add POST `/v1/connectors/schemas` with `{"tools":["VENDOR_TOOL_SLUG"]}`. Resolve candidates in
   `connector_describe` order. Validate the exact composed name, connector and schema before admitting it. No grant means
   zero connector HTTP.
2. Fill B2 query groups with validated remote entries. Register those names through the scoped registry when discovered,
   recompute the turn's deferrable catalogue and keep remote names off the direct model schema. Preserve local results
   if remote lookup fails. Port the grouped `connectors_unavailable` notice. Only describe names in this grant's catalogue.
3. POST `/v1/connectors/execute` via the registered handler with
`{"call":{"connector":"service","tool":"VENDOR_TOOL_SLUG","arguments":{}}}`.
   Expect `{"result":{"connector":"service","tool":"VENDOR_TOOL_SLUG","data":{}}}`. Pass
   `connector_alias` in arguments and never accept `account` as a model field. Apply policy. Before the result
   reaches the transcript, enforce optional result `dataUse.requires` (`no_training`, `zero_retention`).
   Under unknown or unsatisfied retention policy, withhold the payload and return a named policy refusal. Preserve
   `CONNECTION_REQUIRED`, `ALIAS_REQUIRED` and gateway error codes. Leave file staging for C4b.
   Never turn a model-supplied name or URL into a new connector grant. No cached entry survives profile switch.

**Accept** `cargo test -p hermes-tools connector_` and `cargo test -p hermes-agent connector_` pass.

**If** A narrow registry interface cannot register a bound handler, inject the real HermesToolRegistry into the same
turn wrapper that owns it. The B3 invocation must still go through its outer policy wrapper.

### C4b. Hosted connector file staging — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/connections/gateway.rs` (`ConnectorGateway`); new
`crates/hermes-tools/src/connections/files.rs` (inline tests); existing
`crates/hermes-tools/src/connections.rs` (submodule).

**Read first** Python `tools/connectors/gateway/client.py:ConnectorClient.stage_file`, `put_file`, `get_file`,
and `tools/connectors/gateway/wire.py:ConnectorFileUploadRequest`, `ConnectorFileUploadResponse`. Rust
`image_generate::read_confined_source`, `web_extract::fetch_one` for file and URL guards.

**Tests first** `connector_file_stage_drops_bearer_on_storage_put`, `connector_file_stage_refuses_escape_and_oversize`,
and `connector_stage_once_per_object` exercise a fake gateway and storage. C4 cannot upload any local file input.

**Do**

1. Find only file-input schema slots explicitly marked by upstream connector gateway metadata. Read regular files
   under the turn workspace through the same confinement as image inputs, cap at 20 MiB, and send metadata through
   POST `/v1/connectors/files/upload` with `toolkit`, `tool`, `filename`, `mimetype`, `size`.
2. Require the wire `uploadUrl`, `headers`, `descriptor:{name,mimetype,s3key}`, `expiresAt`. Validate and pin the HTTPS
destination
   using the existing outbound URL guard. Never attach connector bearer on storage traffic or follow redirects.
   Send only the authorized storage headers, reject header injection, never retry the stage or PUT, and replace the
   typed argument with its descriptor after successful upload. Use `FILE_NOT_ALLOWED`, `FILE_NOT_FOUND`,
   `FILE_TOO_LARGE`, `FILE_UPLOAD_FAILED` from wire.py.
3. Stream any documented output file descriptor through the matching bounded download path. Keep presigned URLs
   and upload headers out of result text and logs. Reuse existing artifact output plumbing.

**Accept** `cargo test -p hermes-tools connections::files` passes.

**If** A response supplies no descriptor, return the upstream upload-failed code and never execute with a local filename.

### C5. Enable configured MCP servers — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/connections.rs`, `crates/hermes-agent/src/turn_factory.rs`
(`mcp_server_configs`, core registry builder); new `crates/hermes-agent/src/turn_factory/mcp_connections.rs`.

**Read first** Python `tools/connectors/mcp.py:validate_mcp_names`, `_McpBackend.enable`, `_do_enable`,
`_start_oauth`, `_no_card_result`. Rust `hermes_config::ConfigWriteLock`, `atomic_write_config_file`,
`HermesToolRegistry::register_mcp_tools` and `mcp_tools::mcp_proxy_handler`.

**Interface** `#[async_trait::async_trait] pub trait LocalMcpConnections: Send + Sync` in `hermes-tools`:
`async fn enable(&self, names: &[String]) -> Result<Value, String>` and matching `authorize` method.
Allow the MCP backend independently of a hosted profile grant.

**Tests first** `enable_existing_mcp_updates_only_profile_and_lazily_discovers` seeds two temporary profiles with
the same disabled stdio server. Expect only the selected profile to flip, and the proxy live in the same registry.
`enable_unknown_mcp_never_writes` expects unchanged bytes. The core builder currently drops disabled entries.

**Do**

1. Check all names against the profile config. Under the config lock re-read YAML, set `enabled: true`, remove legacy
   `disabled`, validate, and atomically write. For an inherited entry, copy only that stanza into writable config.
   Never take command, URL or environment from the tool. Release the write lock before discovery.
2. Register enabled servers idempotently in the existing scoped registry. Discover through the admitted proxy and
   return its extracted tool names and `tools_listing` via `build_catalog_listing` with 1500 tokens. If discovery
   fails after enable, preserve the committed state and put the reason on that target, allowing later proxy retry.
3. Return `status:"settled"` and `targets:[{name,kind:"mcp",action,state,detail,tools}]`.
   Use `authorize`'s named unavailable result until D5 installs its implementation.
   Use an optional host approval before launch on interactive surfaces, as in `_do_enable`.

**Accept** `cargo test -p hermes-agent mcp_connections` passes.

**If** The backend refers to its own registry, use Weak to avoid a handler retaining its registry. Preserve cancellation.

### C6. Desktop manage_catalog contract — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/connections.rs`; new
`crates/hermes-tools/src/connections/catalog_manager.rs` with inline tests.

**Read first** Python `tools/connectors/catalog_tool.py:manage_catalog`, `install`, `search`, `_plugin_rows`,
`_skill_rows`; `tools/connectors/catalog.py:HostInstaller`; Rust `hermes_security::ApprovalPrompt`.

**Interface** `#[async_trait::async_trait] pub trait CatalogHost: Send + Sync` with
`async fn search(&self, query: &str, kind: Option<&str>) -> Result<Value, String>` and
`async fn approve_and_install(&self, items: Vec<(String, String)>, reason: &str) -> Result<Value, String>`.
`pub fn register_manage_catalog(&self, host: Option<Arc<dyn CatalogHost>>) -> ContractsResult<()>`.

**Tests first** `catalog_no_card_returns_terminal_guidance`, `catalog_install_deduplicates_ordered_rows`
and `catalog_search_has_no_install_effect`. Fake the host. Rust currently has no registered tool.

**Do** Validate C1's wire. For no host return exact `NOT_HERE`. Search returns
`{"results":[{"id":"...","kind":"plugin","display":"...","tier":"verified","platforms":[],"installed":false}],
"installed_in":"profile"}`. Match 10 per kind and skip skills with blank query. Dedup install by (kind,id) in order,
offer one card, wait for settled rows and return the Python operation result without links. Use
`target_profile` for installed rows. Sources, refs, credentials and profile selection belong to the host.

**Accept** `cargo test -p hermes-tools connections::catalog_manager` passes.

**If** A plugin is installed but disabled, the approved host action may enable the reviewed installed copy.

### C6b. Bind catalogue to authenticated desktop installers — M, **STRONG**

**Files** Existing `crates/hermes-daemon/src/dashboard_api_ext.rs` (`get_plugins_hub`, `install_agent_plugin`),
`crates/hermes-daemon/src/dashboard_api.rs` (`search_skills_hub`); new
`crates/hermes-daemon/src/dashboard_api_ext/catalog_host.rs` with inline tests.

**Read first** Python `tools/connectors/catalog.py:HostInstaller`, `_Runner`, `apply_answer`,
`tools/connectors/operation.py:ConnectionOperation.request_payload`.
Rust `dashboard_api_ext::publish_staged_plugin`, `catalog_git_and_zip_install_via_stub_and_update_all`.

**Tests first** `desktop_catalog_denial_does_not_publish` and `desktop_catalog_approved_plugin_uses_reviewed_pin`
use the dashboard's fake catalogue. Include one approved skill, one skipped row and a stale answer.
The current HTTP installer has no chat approval backend.

**Do**

1. Extract callable helpers from the existing handlers so the host can list and install by reviewed ID in the
   stamped profile. Keep HTTP routes compatible. Reuse staged scanning, pin checks and atomic plugin publish.
2. Implement C6 against the authenticated desktop chat approval hook. Send `connection.request` with `op_id`,
   `seq`, `deadline_at`, `timeout_seconds:600`, `targets`, `tool_call_id`. Match every answer's
   session, operation and current sequence. Install only approved rows. Reject stale answers without side effects.
3. Bind only eligible desktop sessions. Mark the state of each approved row `installed` or `failed`, and denied
   rows `skipped`. Notify the in-profile tool/skill view after commit. Use C6's fallback on surfaces without the hook.

**Accept** `cargo test -p hermes-daemon desktop_catalog_` and the staged-install regression pass.

**If** Desktop approval delivery is owned by the companion desktop plan, integrate against its authenticated callback.
If a hub search result has no Rust install helper, use its pinned catalogue source plus the `hermes_skills` scan path.

### C7. Show real toolsets in the dashboard catalogue — S

**Files** Existing `crates/hermes-daemon/src/dashboard_api_ext.rs` (`registry_tool_names`, `toolset_tools`,
`list_toolsets_at`, `toggle_toolset`, inline tests).

**Read first** Python `tools/schemas.py:get_tool_definitions` and
`hermes_cli/web_routers/tools.py:get_toolsets`, `toggle_toolset`.
Rust `turn_factory::build_core_tool_registry`, `toolset_catalog_only_dispatchable_and_enable_refused`.

**HTTP** GET `/api/tools/toolsets` returns a bare array of rows:
`[{"name":"web","label":"Web","description":"...","platform":"cli","platform_label":"CLI","enabled":true,
"available":true,"configured":true,"tools":["web_search","web_extract"]}]`. PUT `/api/tools/toolsets/{name}`
takes `{"enabled":true}` and returns `{"ok":true,"name":"web","platform":"cli","enabled":true,
"post_setup_started":null}`. Keep the existing refusal statuses. No new SQL.

**Tests first** `toolset_catalog_lists_core_web_tools` expects web_search and web_extract from the normal profile
builder and successful web toggle. Move the existing test's unavailable assertion from web to a still-absent group.
The catalogue currently hardcodes file and terminal specs.

**Do** Use the same profile builder for inventory and enable admission. Read actual specs before B1 deferral. Extend
mappings only for callable tools. Keep STT's config-only row. Persist through the same locked profile config path. Thread
the selected
platform's toolset list into normal tool assembly, while inventory remains a capability view of all registered specs.
Load secrets with `ProfileSecrets::load` for that resolved profile before building. Keep an unavailable toolset
outside enable admission. Use the exact `TOOLSETS` entries in upstream `tools/toolsets.py` where supported.

**Accept** `cargo test -p hermes-daemon toolset_` passes.

**If** A provider registers lazily, show its current dispatchable capability without probing it or spawning a process.

### D1. MCP transport seam and Streamable HTTP — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/mcp_tools.rs` (`Conn`, `McpClient::connect`);
new `crates/hermes-tools/src/mcp_tools/http.rs`; existing `crates/hermes-tools/Cargo.toml` and `Cargo.lock`.

**Read first** Rust `Conn::exchange`, `write_message`, `McpClient::list_blocking_locked`, `shutdown_conn`,
`hermes_media::ReqwestTransport::no_redirect`. Python `tools/mcp/connection.py:MCPServerTask._run_http`,
`_streamable_http_transport`, `_serve_session`, `_discover_tools`.

**Interface** `McpServerConfig` adds `pub headers: BTreeMap<String,String>`,
`pub connect_timeout: Duration`, default 60 seconds, and `pub read_timeout: Duration` for idle reads.
Keep existing `timeout` default 300 seconds. Add private `enum Wire` for stdio and HTTP.
`fn connect_http(spec: &SpawnSpec, deadline: Instant) -> Result<Conn, String>`.

**Tests first** `http_json_initialize_list_call` creates fake loopback server, returns an initialize session ID, and
asserts Accept, negotiated protocol header, session propagation, typed call response and cleanup.
`http_no_cross_origin_redirect_and_no_post_replay` expects only the original request. Today registration refuses URLs.

**Do**

1. Add workspace-resolved `reqwest = { version = "0.13.5", default-features = false,
   features = ["rustls", "json"] }`. Use explicit no-redirect and no-proxy client. Parse HTTP URLs once. Require
   HTTPS except owner-configured loopback HTTP. Reject userinfo and fragments. Keep request headers out of Debug.
2. Retain `Conn::exchange` and the existing bounded inbound queue. HTTP wire uses a cancellable worker on the current
   Tokio handle, with bounded outbound requests and an independent reader per streaming response. The blocking caller
   may wait only for request admission and until its existing absolute deadline. Preserve stdio child ownership.
3. POST JSON-RPC to the configured endpoint with `Accept: application/json, text/event-stream`. Support JSON now and
   feed SSE via D2. Return responses to the queue keyed by JSON-RPC ID. Accept empty HTTP 202 for notifications and
   replies. Carry validated `Mcp-Session-Id` from initialize and negotiated `MCP-Protocol-Version` after initialize.
   Reuse initialize and initialized notification. Treat 404 with session as disconnect and reconnect on the next call.
   Send best-effort session DELETE once on drop using a short bounded timeout. Never replay tools/call automatically.
4. Apply the NDJSON message byte cap to JSON bodies during read. Close on protocol violation or timeout. Do not log raw URLs,
   server bodies or credentials. A failure before discovery affects only the named server.

**Accept** `cargo test -p hermes-tools http_` and existing `mcp_tools` tests pass.

**If** A header contains control characters or attempts to override protocol/session/host headers, reject registration.

### D2. MCP SSE framing and legacy transport — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/mcp_tools/http.rs` (HTTP worker), new
`crates/hermes-tools/src/mcp_tools/sse.rs` with inline tests.

**Read first** Python `tools/mcp/connection.py:MCPServerTask._sse_transport`, `_run_http`,
`_streamable_http_transport`, `tools/mcp/errors.py:_is_streamable_http_rejection`; Rust `mcp_tools::read_line_capped` and D1.

**Interface** `struct SseDecoder` with `fn push(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, String>`;
`struct SseEvent { event: String, data: String, id: Option<String> }`. Incremental across UTF-8 and CRLF splits.

**Tests first** `sse_splits_event_and_utf8_across_chunks` handles comments, repeated data lines and IDs.
`legacy_sse_endpoint_is_same_origin` rejects an external endpoint before POST.
`http_sse_does_not_wait_for_stream_close` returns response while SSE remains open. D1 currently handles JSON only.

**Do**

1. Bound bytes across event lines and incomplete UTF-8 before allocation growth, using MCP message cap.
   Parse CRLF/LF, comments, blank event separators, multiline data joined with newline and optional event IDs.
   Ignore heartbeat/control fields. Never use an unvalidated event ID as a header.
2. Feed Streamable HTTP SSE responses into the common reader queue immediately. Open optional same-origin GET stream
   after initialize for session notifications. Use idle timeout, cancellation and bounded queue, dropping with the
   session. Scope resumption IDs to that session. No automatic tool replay after disconnect.
3. For explicit SSE, GET the configured URL with `Accept: text/event-stream` and await the `endpoint` event.
   Resolve path against the configured URL, require exact origin, and send POST JSON-RPC to that endpoint. Consume
   `message` events from the original stream. Run _run_http's initial fallback only when the handshake has never
   succeeded, rejection matches `tools/mcp/errors.py:_is_streamable_http_rejection` (400, 405, 406, 411 or SDK
   equivalent -32603), and `strict_redirect_headers` is false.
   No fallback for 401/403 or mid-call failure. Refuse strict header mode on legacy SSE as upstream does.

**Accept** `cargo test -p hermes-tools sse_` passes and stdio remains green.

**If** A server closes the optional GET with 405, keep POST exchanges. A legacy SSE session cannot continue without GET.

### D3. Wire profile MCP transport settings — S

**Files** Existing `crates/hermes-agent/src/turn_factory.rs` (`mcp_server_configs` and the two HTTP-skip tests),
`crates/hermes-tools/src/mcp_tools.rs` (`HermesToolRegistry::register_mcp_tools` inline tests).

**Read first** Python `tools/mcp/models.py:mcp_server_enabled`, `tools/mcp/connection.py:MCPServerTask._run_http`,
Rust `turn_factory::mcp_server_configs`, `mcp_tools::register_and_call_echo_roundtrip`.

**Tests first** Replace `mcp_server_configs_keep_stdio_skip_http_and_disabled` and
`core_registry_with_http_only_mcp_config_builds_without_mcp_tools` with tests expecting URL entries and lazy
`mcp__notion__call` without network activity. Assert disabled and malformed entries still drop out.

**Do** Select `url` + optional `transport: http|sse|streamable-http|streamable_http`; default HTTP. Retain stdio
`command/args/env` forms and `enabled` precedence over legacy `disabled`. Parse string-map `headers`,
`connect_timeout:60`, `timeout:300`, and `strict_redirect_headers:false`. Use `max(300s, tool_timeout)` for idle HTTP/SSE
reads per
`tools/mcp/transport.py:_resolve_http_read_timeout`. Resolve supported config environment references only from the profile
secret view.
Keep TLS verification on. Reject explicit `ssl_verify:false` and unsupported custom cert fields with named errors.
Use the existing placeholder and no connection at registration.

**Accept** `cargo test -p hermes-agent mcp_server_configs` and `cargo test -p hermes-tools mcp_tools` pass.

**If** A configured server has both command and URL, select the URL just as the upstream HTTP predicate does.

### D4a. OAuth metadata and client binding — M, **STRONG**

**Files** New `crates/hermes-agent/src/turn_factory/mcp_oauth.rs` and
`crates/hermes-agent/src/turn_factory/mcp_oauth/discovery.rs`; existing `crates/hermes-agent/src/turn_factory.rs`
(module declaration), and `crates/hermes-agent/Cargo.toml` (`hermes-providers` feature).
Keep tests in discovery.rs. Enable the existing `oauth2-pkce` feature for standalone agent tests.

**Read first** Python `tools/mcp/auth/flows.py:_discover`, `_register`, `_build_client_metadata`,
`tools/mcp/auth/coordinator.py:metadata_issued_by_origin`, `bind_configured_client`;
Rust `hermes_providers::oauth_pkce::PkceConfig::validate_config`, `hermes_media::HttpTransport::execute_pinned`.

**Interface** `async fn discover_oauth(http: &dyn HttpTransport, resource: &str, challenge: Option<&str>,
cfg: &Value) -> Result<OAuthMetadata, String>`. `OAuthMetadata` carries canonical resource, issuer,
authorization endpoint, token endpoint, optional registration endpoint and scopes.

**Tests first** `oauth_resource_and_issuer_are_bound` exercises protected resource metadata, issuer mismatch, and
auth/token origins. `oauth_metadata_refuses_redirect_and_private_destination` asserts no second request and no
credential headers on metadata. Current MCP rejects OAuth entirely.

**Do**

1. From the configured MCP URI obtain protected resource metadata using the 401 challenge's `resource_metadata`,
   then standard well-known path forms per `_discover`. Require an exact resource match and a supported issuer.
   Discover OAuth authorization server metadata and OIDC fallback in upstream order. Check canonical issuer against
   the advertised issuer before accepting endpoints. No redirects to unchecked origins, private destinations, or
   network access from model-supplied strings. Use capped JSON and pinned DNS for untrusted discovered hosts.
2. Use `oauth.client_id`, optional secret resolved from profile, and `oauth.scopes` from config when present.
   With no registration, use upstream dynamic registration request metadata and public client authentication.
   Register only at the validated issuer's endpoint, once per missing binding. Keep the client ID and issuer paired.
   Never send a configured client secret when the issuer binding differs. Fail closed if issuer cannot be verified.
3. Produce `PkceConfig` using the validated endpoints and the exact allowed-origin list. Add `resource` to
   authorization and token requests for OAuth audience binding. Never silently retry registration or token grant on a
   different origin. Prefer explicitly configured client or DCR. CIMD, device flow and vendor-specific exceptions
   are separate D5c work.

**Accept** `cargo test -p hermes-agent oauth_resource_and_issuer_are_bound` and metadata redirect tests pass.

**If** A metadata HTTP error needs display, return only the status and operation. An owner can configure issuer and client
for a server with incomplete standards metadata.

### D4b. OAuth token storage and refresh — M, **STRONG**

**Files** Existing `crates/hermes-agent/src/turn_factory/mcp_oauth.rs`; new
`crates/hermes-agent/src/turn_factory/mcp_oauth/storage.rs`; existing `crates/hermes-tools/src/mcp_tools.rs`
and `crates/hermes-tools/src/mcp_tools/http.rs` (inject credentials). Tests in storage.rs.

**Read first** Python `tools/mcp/auth/storage.py:HermesTokenStorage`, `_get_token_dir`, `_safe_filename`,
`tools/mcp/auth/coordinator.py:_RefreshCompletedByPeer`; Rust `hermes_config::atomic_write_with_mode`,
`hermes_providers::oauth_pkce::AccessTokenSet`.

**Interface** In `hermes-tools` add an injected `McpHttpAuth: Send + Sync` trait with async
`bearer(&self, server_url: &str, after_401: bool) -> Result<Option<String>, String>`. In agent implement it using
the discovered issuer and profile-bound store. Wrap secret strings in redacting owner types where available.

**Tests first** `mcp_refresh_single_flight_preserves_rotated_token` uses two callers and an old refresh token.
`mcp_tokens_refuse_changed_origin_or_issuer` proves a changed config cannot receive the old bearer.
`mcp_storage_0600_and_symlink_refusal` tests permissions on Unix. There is currently no profile MCP token store.

**Do**

1. Persist bound tokens under `<profile>/mcp-tokens/`, owner-only directory and 0600 file. Use sanitized file stems
   with a stable collision-resistant suffix for Rust records. Use Python-compatible keys
   `access_token`, `refresh_token`, `token_type`, `expires_at`, `hermes_issuer`, plus exact
   resource and client binding. Accept Python legacy files only when safe binding can be established.
2. Serialize token refresh per profile/resource/issuer/client across callers and processes. Re-read under the lock.
   Use a 120-second freshness skew, form fields `grant_type=refresh_token`, `client_id`, `resource`,
   and refresh token. Replace tokens atomically only after full successful response validation.
   Preserve prior refresh token if the response omits one; treat invalid_grant as authorization required.
3. Inject bearer only to the validated MCP origin. With 401 before tool execution, invalidate/refresh once.
   Do not replay a sent tools/call. Keep tokens and auth failures out of debug, browser events and model errors.

**Accept** `cargo test -p hermes-agent mcp_tokens` and `cargo test -p hermes-agent mcp_refresh` pass.

**If** A loaded legacy record lacks resource or issuer provenance, leave its bytes and require one reauthorization.

### D5a. OAuth start/complete and agent authorization — M, **STRONG**

**Files** Existing `crates/hermes-agent/src/turn_factory/mcp_oauth.rs`,
`crates/hermes-agent/src/turn_factory/mcp_connections.rs`; new
`crates/hermes-agent/src/turn_factory/mcp_oauth/flow.rs` with inline tests.

**Read first** Python `tools/mcp/auth/flows.py:DashboardOAuthFlow`, `_make_callback_waiter`,
`tools/connectors/mcp.py:_start_oauth`, `_observe_oauth`; Rust
`hermes_providers::oauth_pkce::{begin_pkce,exchange_code,PkceFlowStore}`.

**Interface** `pub struct McpOAuthFlows`, with `async fn start(&self, profile: &Path, server: &str,
redirect_uri: &str) -> Result<Value, String>`; `status(profile, id)`, `cancel(profile, id)`,
and async `complete(server, state, code, issuer)` consume a single pending flow.
Share the profile-resolved service with C5 and the dashboard.

**Tests first** `mcp_oauth_authorizes_then_lists_tools` uses a fake IdP and checks PKCE resource, matching state
and successful tool discovery. `mcp_oauth_cancel_and_state_replay_never_store_tokens` exercises cancellation and
duplicate callback; profile B cannot see profile A's state. C5 currently has no native authorization backend.

**Do**

1. Start only from a registered profile server with `auth: oauth` or the upstream URL-based oauth eligibility.
   Discover D4a, use S256 and cryptographic state, preserve validated redirect configuration and issuer. Store a
   300-second pending authorization, max one in-flight per profile/server. Callback checks server, state, expiry,
   and issuer where present before it consumes the flow. Reject duplicate callbacks.
2. Exchange form `grant_type=authorization_code`, `code`, `code_verifier`, `client_id`, `redirect_uri`,
   and `resource` at verified token URL. Use the existing exchange client with an audience field if required.
   Atomically publish D4b tokens only if the flow still owns the pending claim. Cancellation cannot write afterward.
3. Reconnect only the affected profile/server after token storage. Expose newly discovered names to C5/B3.
   C5 authorize returns `connect_url` in detached mode. Interactive host opens a user consent card and owns URLs;
   model receives settled status. A timeout or decline may not re-open consent.

**Accept** `cargo test -p hermes-agent mcp_oauth_` passes.

**If** A flow times out after the remote grant but before store, return an expired state and require explicit new
authorization.

### D5b. MCP OAuth dashboard routes — S

**Files** Existing `crates/hermes-daemon/src/dashboard_api_ext.rs` (`auth_mcp_server`, `mcp_oauth_flow_status`,
`cancel_mcp_oauth_flow`, `mcp_oauth_callback`); use D5a service from the current DashboardState.

**Read first** Python `hermes_cli/web_routers/mcp.py:mcp_oauth_flow_status`, `cancel_mcp_oauth_flow`,
`mcp_oauth_callback`; `tools/mcp/auth/flows.py:DashboardOAuthFlow.snapshot`. Rust the existing routes.

**HTTP** POST `/api/mcp/servers/{name}/auth` with empty body, optional profile query. Returns the flow snapshot
with `flow_id`, `server_name`, `status`, `authorization_url`, `error`, and optional `discovery_error`.
GET `/api/mcp/oauth/flows/{flow_id}` adds `tools`. DELETE same returns `{"ok":true,"status":"expired"}`
for other profiles/absent flows, current status for own. GET `/api/mcp/oauth/callback/{server_name}` accepts
`code,state,error,iss` and returns static HTML with 200/400/404/409 as upstream.

**Tests first** `mcp_oauth_routes_scope_status_and_cancel` checks profile separation and 404 callback without state.
`mcp_oauth_routes_return_real_flow` expects authorization_required against a fake service. Today start always refuses.

**Do** Keep caller authentication and explicit profile resolution from the dashboard. Use D5a for all four handlers.
Build redirect URI from configured trusted dashboard origin, excluding arbitrary forwarded host. Never render code,
state, upstream messages or token text into HTML. Keep stdio and header-only auth validation. Cap live flows at eight per
`_MAX_PENDING_MCP_OAUTH_FLOWS`; overlap returns 409. Status polls never start a flow.

**Accept** `cargo test -p hermes-daemon mcp_oauth_routes_` passes.

**If** Local dashboard callback is unreachable from the browser, tell the user to use the CLI's loopback path or configure
the reachable trusted redirect before starting. Reject scheme downgrades.

### D5c. OAuth registration compatibility and device flow — M, **STRONG**

**Files** Existing `crates/hermes-agent/src/turn_factory/mcp_oauth/discovery.rs` and `flow.rs`; new
`crates/hermes-agent/src/turn_factory/mcp_oauth/device.rs` with inline tests.

**Read first** Python `tools/mcp/auth/flows.py:_maybe_use_cimd`, `_register`, `_device_metadata`,
`_authorize`, `login_device`; `tools/mcp/auth/coordinator.py:redirect_iss_for_issuer`. Rust D4/D5.

**Tests first** `cimd_refusal_falls_back_to_dcr_once`, `device_code_polls_pending_and_slow_down_then_succeeds`,
and `device_code_expiration_and_denial_stop_polling`. D5a only supports authorization-code flow so far.

**Do** Honor upstream CIMD client metadata and its registered redirect URI constraints. Use explicit client first,
then advertised CIMD, then DCR on eligible rejection. Keep the refusal cache issuer-scoped. For explicit device flow,
POST client_id, scope and resource to the discovered device endpoint, expose only user code and verification URL to the
consent surface, and keep device_code secret. Poll grant type `urn:ietf:params:oauth:grant-type:device_code` at the
provided interval, add five seconds on slow_down, and stop at expiry, denial or cancellation. Store through D4b.

**Accept** `cargo test -p hermes-agent device_code_` and `cargo test -p hermes-agent cimd_` pass.

**If** A provider's discovery lacks device authorization metadata, return its named unsupported message without polling.

### D6. MCP server pings and live catalogue notifications — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/mcp_tools.rs` (`Conn::exchange`, `McpClient::ensure_discovered_locked`,
`list_blocking_locked`, inline fake server tests), `crates/hermes-tools/src/registry.rs`
(`register_many_atomic`), and `crates/hermes-agent/src/agent.rs` (deferred catalogue refresh).

**Read first** Python `tools/mcp/connection.py:MCPServerTask._make_message_handler`,
`_schedule_tools_refresh`, `_register_discovered_tools_if_needed`; Rust `Conn::exchange`,
`ensure_discovered_locked`, `register_many_atomic`.

**Tests first** `mcp_server_ping_answers_matching_id` interleaves a server ping with a client request.
`mcp_list_changed_replaces_only_owned_tools` changes two schemas and removes one without removing other servers.
`mcp_collision_refresh_keeps_old_catalogue` checks atomic replacement. Today ping gets -32601 and changes are ignored.

**Do**

1. Route incoming notifications separately from requests. Server `ping` replies `{"jsonrpc":"2.0","id":id,"result":{}}`.
   Unknown methods retain -32601. Do not echo uncontrolled unknown parameter blobs. Keep numeric and string IDs exact.
2. On `notifications/tools/list_changed` set a per-connection dirty bit and coalesce duplicate notifications. Refresh
   at an RPC-safe boundary within the server deadline. Reuse cursor, byte and count limits. On successful list replace
   only entries owned by that connection, atomically under the registry lock. Keep unaffected entries and the proxy.
   Keep prior catalogue if refresh fails; drop entries on permanent removal. No network I/O under the registry lock.
3. Re-assemble B3's catalogue on the next tool round from the active scoped registry. Preserve the denial of cross-scope
   names. Treat prompts/resources list-change as upstream does and exclude raw logs from model-visible results.

**Accept** `cargo test -p hermes-tools mcp_server_ping`, `mcp_list_changed`, `mcp_collision_refresh` pass.

**If** A list-changed notification arrives during tools/list, keep it pending for one more bounded refresh.

### D7a. Scoped server-initiated elicitation — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/mcp_tools.rs` (`Conn::exchange`, handshake), new
`crates/hermes-tools/src/mcp_tools/server_requests.rs` with inline tests. Host bindings in D7c.

**Read first** Python `tools/mcp/connection.py:MCPServerTask._session_kwargs`,
`tools/mcp/elicitation.py:ElicitationHandler`, `parse_form`, `ask_form`. Rust `hermes_security::ApprovalPrompt`.

**Interface** `pub trait McpServerRequests: Send + Sync` with `fn elicit(&self, request: Value, deadline: Instant)
-> Result<Value,String>`. Inject through config outside the model argument surface and snapshot per call.

**Tests first** `mcp_elicitation_form_uses_only_current_turn` tests accepted typed values and stale callback.
`mcp_elicitation_url_declined`, `mcp_elicitation_headless_declined`, and `mcp_elicitation_deadline_cancels`
test no browser opening or model consumption. Today every elicitation is method-not-found.

**Do** Advertise `elicitation` only when enabled (`mcp_servers.<name>.elicitation.enabled: true`) and host is
available. Use `elicitation.timeout: 300` seconds capped by RPC time left. Accept form only; URL mode responds
`{"action":"decline"}`. Parse primitive fields and enums with upstream labels and `MAX_REASKS=2`, collect via
the current human form surface, validate required/default values, and send `{"action":"accept","content":{...}}`
only to that same connection. Decline when the surface lacks a form unless accepted defaults suffice per Python.
On timeout reply `{"action":"cancel"}`. No callbacks while holding a global registry lock.

**Accept** `cargo test -p hermes-tools mcp_elicitation_` passes.

**If** A concurrent approval outlives the tool call, cancel it and discard the late answer. Never persist raw form contents.

### D7b. Scoped server sampling — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/mcp_tools/server_requests.rs`, `crates/hermes-tools/src/mcp_tools.rs`
(handshake and inbound request handling). Inline tests in server_requests.rs.

**Read first** Python `tools/mcp/elicitation.py:SamplingHandler`, `_convert_sampling_message`;
Rust D7a's host interface and D6's ID routing.

**Interface** Add `fn sample(&self, request: Value, deadline: Instant) -> Result<Value,String>`
to `McpServerRequests`. Keys under `mcp_servers.<name>.sampling`: `enabled: true`, `max_rpm:10`,
`timeout:30`, `max_tokens_cap:4096`, `max_tool_rounds:5`, `expose_client_tools:false`,
optional `model` and `allowed_models`.

**Tests first** `mcp_sampling_bounds_tokens_rates_and_models`, `mcp_sampling_owns_only_server_messages`,
`mcp_sampling_stop_reason_uses_protocol_values`. D7a has no sampling support.

**Do** Advertise sampling only where the active request host is available and policy enables it. Use monotonically
timed rate limit, cap output tokens, validate model and reply role, and honor deadline. Pass only bounded
server-supplied sampling messages and allowed options. Never graft parent messages, credentials or implicit tools into
the request. Map stop, length and tool_calls to endTurn, maxTokens and toolUse. If explicit host-scoped tools
are enabled, bound rounds at five by default, exclude MCP and bridges to avoid re-entry, and preserve policy gates.
Treat unselected model, invalid request and quota exhaustion as named JSON-RPC errors.

**Accept** `cargo test -p hermes-tools mcp_sampling_` passes.

**If** Handshake does not negotiate sampling, answer any unsolicited sampling request with -32601.

### D7c. Bind human and model hosts to MCP requests — M, **STRONG**

**Files** Existing `crates/hermes-agent/src/turn_factory.rs` (core registry assembly), new
`crates/hermes-agent/src/turn_factory/mcp_requests.rs`; existing `crates/hermes-cli/src/approval.rs`
(the approval wrapper). Inline tests in mcp_requests.rs.

**Read first** Python `MCPServerTask._session_kwargs` and `tools/mcp/elicitation.py:ElicitationHandler._on_turn_thread`.
Rust `hermes_security::run_approval_gate_choice`, `DenyPromptRegistry`, `Agent::run_conversation_with_images`.

**Tests first** `mcp_hosts_isolate_concurrent_turn_context` gives two profiles/backends distinct response values.
`headless_mcp_form_gets_decline` confirms no unanswerable prompt. Test cancellation while awaiting completion.
The prior task supplies the protocol adapter and fake hosts.

**Do** Capture the active turn's prompt sender, allowed transport/model and cancellation before the RPC dispatch.
Inject D7a/b callbacks using the current turn boundary. Use a bounded async-to-blocking reply bridge with no registry
lock and a deadline enforced on both ends. Route form responses from trusted user input and use the same
approval surface as other tools. Run sampling with the selected Aux transport, in a request isolated from the
parent transcript. A missing human surface or model route declines without leaking an input.

**Accept** `cargo test -p hermes-agent mcp_hosts_` and CLI approval tests pass.

**If** The desktop supplies a separate callback, validate the session identity and carry its lifetime with the request.

### E1. Extract PDF bodies over the guarded web fetch — S

**Files** Existing `crates/hermes-tools/src/web_extract.rs` (`convert_body`, `fetch_one`, `web_extract_spec`,
`pdf_and_binary_return_named_unsupported_format`).

**Read first** Rust `fetch_one`, `truncate_with_footer`, and A1's `file_read::extract_pdf`.
Python `plugins/web/firecrawl/provider.py:_scrape_one` and `tools/read_extract.py:_pdf_coverage_note`.

**Interface** `async fn convert_body(resp: &hermes_media::HttpResponse, display_url: &str)
-> Result<(String,String),String>`. Keep request and result keys.

**Tests first** Split the existing test into `extract_pdf_by_mime_or_magic` and `binary_remains_unsupported`.
A small PDF with readable text must work under application/pdf and application/octet-stream when magic matches.
PNG remains refused. Fake redirect and oversize tests must still exercise rejection before extraction.

**Do** Detect canonical PDF MIME or leading `%PDF-` on already bounded bytes. Pass the scrubbed URL to A1's decoder,
keep an empty title, and return the decoded text through the existing truncate-and-store flow. Use the original 5 MiB
HTTP body cap, DNS pinning and redirect checks. Treat a malformed PDF as the per-URL extraction error.
On web coverage warnings, omit local shell commands referring to a URL; keep page counts and gaps.

**Accept** `cargo test -p hermes-tools extract_pdf_by_mime_or_magic` and
`cargo test -p hermes-tools --test web_vision` pass.

**If** The runner lacks Poppler, the decoder gives A1's explicit installation message. HTML and plain text require no
converter.

### E2a. Web provider selection and reusable search slot — M

**Files** Existing `crates/hermes-media/src/web_search.rs` (`WebSearchClient::search`, `default_backend`, tests),
`crates/hermes-agent/src/turn_factory.rs` (`config_web_search_backend_at`, core builder and `CAPTURED_ENV_KEYS`);
new `crates/hermes-media/src/web_search/providers.rs`.

**Read first** Python `tools/web_tools.py:_get_search_backend`, `_get_extract_backend`, `_autodetect_backend`.
Rust `WebSearchClient::with_tavily_api_key` and `with_exa_api_key`.

**Interface** `pub struct WebProviderEndpoint { pub base_url: String, pub api_key: Option<String> }` with no Debug.
`pub fn with_provider_endpoint(self, name: &str, endpoint: WebProviderEndpoint) -> Self`. Expose via the
`web_search` module or include `crates/hermes-media/src/lib.rs` if the module is private.

**Tests first** `core_web_search_reads_profile_tavily_and_exa` confirms both fake credentials are available on their own
profiles. `explicit_search_pin_beats_legacy_and_missing_key_does_not_fallback` tests strict selection.
Today the turn builder only injects Brave.

**Do** Carry separate `web.search_backend` and `web.extract_backend` pins, falling back to file-explicit
`web.backend`. Build a credential snapshot from `ProfileSecrets::get`. Wire Tavily/Exa keys and their
`TAVILY_BASE_URL`/`EXA_BASE_URL` via the existing endpoint constructor. Add typed provider slots, no HTTP probes
at config load. Adopt Python keyed precedence as each backend lands: Tavily, Perplexity, Exa, Parallel, Keenable,
Firecrawl, managed Firecrawl, SearXNG, Brave, DDGS. When none apply, retain the port's DDG search and direct extract.
Never borrow ambient credentials when the profile scope is authoritative.

**Accept** `cargo test -p hermes-media web_search` and `cargo test -p hermes-agent web_search_backend` pass.

**If** Adding capture keys changes the current length assertion (16), assert presence of required keys instead.

### E2b. SearXNG and Keenable search — M

**Files** Existing `crates/hermes-media/src/web_search.rs` (`search`, `default_backend`),
`crates/hermes-media/src/web_search/providers.rs`, and `crates/hermes-agent/src/turn_factory.rs` (E2a wiring).

**Read first** Python `plugins/web/searxng/provider.py:SearXNGWebSearchProvider.search` and
`plugins/web/keenable/provider.py:KeenableWebSearchProvider.search`, `_keenable_headers`;
Rust `WebSearchClient::search_brave` and `percent_encode`.

**Tests first** `searxng_sorts_score_and_encodes_query` serves three rows and expects descending score, stable ties.
`keenable_search_keyed_and_keyless_wire` checks headers, cap, order and snippet fallback.
Both pins previously returned unsupported backend.

**Do** SearXNG uses `SEARXNG_URL` (no default), GET `/search?q=...&format=json&pageno=1`, Accept JSON,
15-second timeout. Map `results[].{url,title,content,score}`, stable descending score, one-based positions.
Keenable uses optional `KEENABLE_API_KEY`, `https://api.keenable.ai/v1/search`, POST
`{"query":"...","max_results":5}` bounded by upstream `SEARCH_LIMIT_CAP`, 30 seconds,
`X-Keenable-Title: hermes-agent` and bearer only if keyed. Use snippet then description.
Use bounded JSON, sanitized errors, and strict pins. SearXNG may target an operator-configured localhost instance.

**Accept** `cargo test -p hermes-media searxng_` and `cargo test -p hermes-media keenable_` pass.

**If** A SearXNG instance refuses JSON, report its status and the missing JSON format support, with zero fallback requests.

### E2c. Firecrawl and Perplexity search — M

**Files** Existing `crates/hermes-media/src/web_search.rs`, `crates/hermes-media/src/web_search/providers.rs`,
`crates/hermes-agent/src/turn_factory.rs` (E2a wiring).

**Read first** Python `plugins/web/firecrawl/provider.py:_KeylessFirecrawlClient`, `_extract_web_search_results`,
`plugins/web/perplexity/provider.py:PerplexityWebSearchProvider.search`, `_perplexity_request`;
`tools/web_tools.py:_managed_web_search`, `_memoized_search`.

**Tests first** `firecrawl_v2_accepts_nested_web_rows` checks nested data/web and one-based positions.
`perplexity_direct_and_managed_search_payloads` checks limit 20, `search_type:"fast"` only on Nous and no bearer
on redirects. Both pins previously refused.

**Do** Firecrawl uses `FIRECRAWL_API_URL` or `https://api.firecrawl.dev`, optional `FIRECRAWL_API_KEY`,
POST `/v2/search` with query and limit, timeout 60. Port the wrapper shapes in `_extract_web_search_results`.
Perplexity uses `PERPLEXITY_BASE_URL` or `https://api.perplexity.ai`, `PERPLEXITY_API_KEY`,
POST `/search` with `query`, `max_results` clamped to 20, `search_context_size:"low"`; map snippet to
description. A granted `nous` chooses managed Perplexity fast with managed Firecrawl fallback as in
`_memoized_search`. Derive the managed origin using `build_vendor_gateway_url` and exact origin checks from C2.
No fallback for explicit direct selection or unknown credential failures.

**Accept** `cargo test -p hermes-media firecrawl_` and `cargo test -p hermes-media perplexity_` pass.

**If** A keyed request returns no web hits, preserve an empty success array. Do not reinterpret it as an unavailable backend.

### E2d. Parallel search and native Codex search — M

**Files** Existing `crates/hermes-media/src/web_search/providers.rs` and `web_search.rs`,
`crates/hermes-llm/src/codex.rs` (Responses tool conversion), `crates/hermes-agent/src/turn_factory.rs`.

**Read first** Python `plugins/web/parallel/provider.py:ParallelWebSearchProvider.search`, `_resolve_search_mode`,
`plugins/web/openai_native/provider.py:OpenAINativeWebSearchProvider`, `agent/transports/codex.py` native swap;
Rust `codex::OPENCODE_RESERVED` and the alias rewrite test.

**Tests first** `parallel_search_joins_excerpts` sends two snippets and expects a space-joined description.
`codex_native_web_search_only_replaces_the_client_function_when_pinned` preserves other tools and substitutes one
`{"type":"web_search"}` on openai-native pin. Both paths are absent currently.

**Do** Parallel uses optional `PARALLEL_API_KEY` and the SDK `beta.search` wire at the verified SDK search route.
Request `{"search_queries":["q"],"objective":"q","mode":"agentic","max_results":5}` with the upstream mode resolver
and cap. Map `results[].{url,title,excerpts}`. For `web.search_backend: openai-native`, set a transport-scoped
option on Codex Responses and replace only the web_search function with the native definition.
A different transport returns `_UNSUPPORTED_MSG` from the Python provider. Preserve native output
items and citations using the existing Codex normalized output handling.

**Accept** `cargo test -p hermes-media parallel_search_` and `cargo test -p hermes-llm codex_native_web_search` pass.

**If** The installed Parallel SDK route cannot be confirmed from local source, the coordinator must supply the
SDK wire fixture before dispatch. The upstream Hermes source verifies SDK method and arguments only.

### E2e. xAI web search backend — M

**Files** Existing `crates/hermes-media/src/web_search.rs`, `crates/hermes-agent/src/turn_factory.rs`;
new `crates/hermes-media/src/web_search/xai.rs` with inline tests.

**Read first** Python `plugins/web/xai/provider.py:XAIWebSearchProvider.search`, `_web_search_tool`,
`_post_responses`, `_extract_results`; Rust `WebSearchClient::search`, F2's credential selection.

**Tests first** `xai_web_search_citations_fallback_and_filtered_prompt` records an exact request and normalizes
annotation results. `xai_web_search_rejects_conflicting_filters` ensures no HTTP. The current xai pin is unsupported.

**Do** Use profile xAI OAuth/key, default `https://api.x.ai/v1`. Read `web.xai.model:grok-build-0.1`,
`web.xai.timeout:90`, allowed_domains and excluded_domains. Cap each list at five entries, and refuse both filters
with the exact upstream error. POST /responses with `model,input:[{role:"user",content:...}],
tools:[{type:"web_search",filters?:{...}}],include:["no_inline_citations"]`. Use upstream prompt and result
precedence: structured parsed rows, URL annotations, then citations. Dedup and clamp 1–100 with default 5.
Check error on HTTP 200. Retry only a 401 with a different refreshed OAuth bearer; API-key 401 never retries.
Treat returned page bodies and links as untrusted. web_extract uses its normal independent backend.

**Accept** `cargo test -p hermes-media xai_web_search_` passes.

**If** The result omits annotations and citations, a successfully parsed empty result remains empty.

### E3a. Provider extract dispatch and Tavily/Exa — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/web_extract.rs` (`web_extract_payload`, `fetch_one`),
`crates/hermes-agent/src/turn_factory.rs` (registration); new
`crates/hermes-tools/src/web_extract/providers.rs` with inline tests.

**Read first** Python `tools/web_tools_extract.py:_validate_extract_urls`, `_dispatch_extract`, `_gate_final_urls`,
`_merge_in_order`; `plugins/web/{tavily,exa}/provider.py` provider extract methods. Rust `web_extract::ExtractEntry`.

**Interface** `WebExtractConfig` adds optional provider pin and mapped profile endpoints. Private
`async fn provider_extract(config: &WebExtractConfig, urls: &[String], format: Option<&str>)
-> Vec<ExtractEntry>`. Preserve `{"urls":[],"format":"markdown","char_limit":...}` and `{"results":[...]}`.

**Tests first** `vendor_extract_checks_requested_and_final_hosts`, `tavily_reorders_results_and_failed_results`,
`exa_includes_status_errors_for_missing_pages`. Current direct fetch never calls either vendor.

**Do** Validate each input and returned final URL through the existing public HTTPS/secret guard before sending or
releasing text. Use no-redirect, bounded vendor HTTP. Preserve per-input order and duplicates. For omitted URLs
return `Extract backend returned no result for this URL`. Keep response truncation and error-body scrubbing.
Tavily POST `/extract` with `{"urls":[],"include_images":false}`, parse `results[].raw_content` and
`failed_results`. Honor keyed and explicitly selected keyless client headers. Exa POST `/contents` with
`{"urls":[],"text":true}` using `x-api-key`, parse `results[].text` and `statuses[status=error]`.
Use `web.extract_timeout:120` seconds for vendor extract, retaining the direct-fetch budget.
For explicit unconfigured/unsupported pins return the upstream strict-selection error.

**Accept** `cargo test -p hermes-tools web_extract::providers` passes.

**If** A provider supplies both requested and final URLs, use requested for correlation and final for the security gate.

### E3b. Firecrawl, Keenable, Parallel and Perplexity extraction — M

**Files** Existing `crates/hermes-tools/src/web_extract/providers.rs`, `crates/hermes-agent/src/turn_factory.rs`.
Inline tests in providers.rs.

**Read first** Python `plugins/web/firecrawl/provider.py:_scrape_one`, `_final_url`,
`plugins/web/{keenable,parallel,perplexity}/provider.py` extract methods; Rust E3a's guard.

**Tests first** `firecrawl_extract_checks_metadata_final_url`, `keenable_extract_keeps_origin_error`,
`parallel_extract_prefers_full_content` and `perplexity_extract_correlates_urls`.
These vendor pins have no extraction adapter yet.

**Do**

1. Firecrawl POST `/v2/scrape` with `url`, `formats`, `timeout:60000`. Default markdown/html with markdown
   preferred; parse `data.metadata.{title,url,statusCode,sourceURL}` and `markdown/html`. Use `metadata.url`
   as final URL and keep sourceURL for correlation. Apply `_with_scrape_status` to origin errors.
2. Keenable GET `/v1/fetch?url=...` with encoded URL and search headers, 30 seconds; parse url/title/content.
   Map its typed origin error before generic vendor error. Parallel `beta.extract` sends urls and
   `full_content:true`; use returned full_content or double-newline excerpts, plus typed error rows.
3. Perplexity POST `/sdk/content/snippets` with upstream `_query_for_urls`, urls, `max_tokens:16384` and
   `max_tokens_per_page:4096`; normalize each URL as in `_normalize_snippets`. Retain strict pins and direct PDF
   handling. Reuse the scoped vendor base URLs, keys and response cap from E2/E3a.

**Accept** `cargo test -p hermes-tools web_extract::providers` passes.

**If** An SDK hides its path/schema, use the local wire fixture prerequisite in E2d. Preserve per-URL error semantics.

### F1a. Media provider selection and Meta images — M

**Files** Existing `crates/hermes-tools/src/image_generate.rs` (`caps_for_provider`, `resolve_provider`,
`image_generate_payload`), `crates/hermes-agent/src/turn_factory.rs` (`image_gen_config`, `media_endpoint`);
new `crates/hermes-tools/src/image_generate/meta.rs` with inline tests.

**Read first** Python `plugins/image_gen/meta-ai/__init__.py:MetaImageGenProvider.generate`, `_resolve_api_key`,
`_resolve_model`; Rust `hermes_media::image_gen::OpenAiImageClient`, `ImageOutput`, `download_best_effort`.

**Interface** `async fn generate_meta(config: &ImageGenToolConfig, endpoint: &ProviderEndpoint,
request: &hermes_media::image_gen::ImageGenRequest) -> Result<ImageGenResult, MediaError>`.
Model-facing tool stays `image_generate` with text-only Meta capabilities.

**Tests first** `meta_base64_webp_and_auth_precedence` expects /images/generations, n=1 and a materialized WebP.
`meta_drops_no_input_file_for_text_only` verifies a supplied source cannot trigger local reads.
Today Meta is an unsupported provider.

**Do** Register `meta-ai`, with `meta` as alias for the user-facing shorthand. Key order
`MODEL_API_KEY` > `META_API_KEY` > `META_MODEL_API_KEY`. `META_BASE_URL` default `https://api.meta.ai/v1`.
`META_IMAGE_MODEL` or configured model via the verified Python precedence; default `muse-image-1.0`.
Send POST `/images/generations` `{model,prompt,size,n:1}`, using Python `size_for` values.
Parse first data `b64_json` or guarded URL and revised_prompt. Keep WebP magic and media extension.
Reuse bounded HTTP/result parser where wire-compatible. Resolve provider and validate capabilities before touching source
files. Meta's source arguments are ignored for text generation as its upstream provider does.

**Accept** `cargo test -p hermes-tools image_generate::meta` and image generation regressions pass.

**If** The processor receives empty data, report `Meta response contained no image data` with `empty_response`.

### F1b. Krea submits and polls — M

**Files** Existing `crates/hermes-tools/src/image_generate.rs`, `crates/hermes-agent/src/turn_factory.rs`
(`image_gen_config`); new `crates/hermes-tools/src/image_generate/krea.rs` with inline tests.

**Read first** Python `plugins/image_gen/krea/__init__.py:_MODELS`, `_headers`, `_submit_job`,
`_poll_krea_job`, `_extract_result_url`; Rust `hermes_media::image_gen::FalImageClient` poll implementation.

**Tests first** `krea_submits_once_then_polls_until_completed` checks POST, two reads, and guarded delivery.
`krea_terminal_failure_and_missing_job_id` checks errors. Krea currently refuses.

**Do** Use `KREA_API_KEY`, `https://api.krea.ai`, default `krea-2-medium`; copy the 4 model paths from
`_MODELS`. Use bearer and `Hermes-Agent/1.0 (krea-image-gen)`. Send text payload per Krea 2/3 builders,
aspect `square->1:1`, `landscape->16:9`, `portrait->9:16`. Submit 30 seconds; require `job_id`.
Poll GET `/jobs/{job_id}` with initial 2 seconds, factor 1.3, cap 5 seconds, deadline 180 seconds.
Retry only transient poll codes 408,409,425,429,500,502,503,504. Completed uses first result.urls then result.url.
Failed/cancelled returns a typed error. Materialize with the existing downloader, retaining safe URL fallback.

**Accept** `cargo test -p hermes-tools image_generate::krea` passes.

**If** Poll fails after a known job ID, never silently submit a second job. Use an absolute monotonic deadline.

### F1c. Krea style references, edit, and enhance — M

**Files** Existing `crates/hermes-tools/src/image_generate/krea.rs` and `image_generate.rs`
(`image_generate_spec_for`, source preparation). Inline tests in krea.rs.

**Read first** Python Krea plugin `_build_payload`, `_krea2_payload`, `_krea3_payload`, `_inline_local_images`,
`_enhance_image`, `_upscale_requested`. Rust `inline_local_sources` and `read_confined_source`.

**Tests first** `krea2_style_refs_use_objects_and_caps`, `krea3_edit_omits_aspect_ratio`,
`krea_upscale_failure_returns_native_image`. F1b can generate text only.

**Do**

1. Krea 2 defaults resolution `1K`, creativity raw/low/medium/high (default medium), style reference strength 0.6,
   max ten references, one moodboard, and 3 MiB per local reference before base64. Pass integer seed and supported
   -100..100 sliders `intensity`, `complexity`, `movement`. Refuse managed styles/moodboards with `unsupported_argument`
   before file IO.
2. Krea 3 deduplicates sources, caps at four references, adds `image_urls` and omits aspect for
   edit. Allow 1K/2K and `thinking_mode:"fast"|"high"`, per upstream. Advertise only the corresponding model knobs.
3. When upstream `_upscale_requested` says yes, submit `/generate/enhance/krea/enhance` with
`{"image_url":"...","image_scaling_factor":2,
   "prompt":"..."}`. If enhancement fails, retain original image and `upscaled:false`. Preserve result `job_id`,
   `resolution`, `krea_aspect_ratio` or thinking/creativity and `completed_at` when provided.

**Accept** `cargo test -p hermes-tools image_generate::krea` passes.

**If** Existing prepared sources erase raw length, enforce the Krea limit before encoding via a bounded read option.

### F2. xAI images and edits — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/image_generate.rs`, `crates/hermes-agent/src/turn_factory.rs`
(`image_gen_config`); new `crates/hermes-tools/src/image_generate/xai.rs` with tests.
Share storage helper with F7b after implementing F2.

**Read first** Python `plugins/image_gen/xai/__init__.py:XAIImageGenProvider.generate`, `_resolve_edit_model`,
`_check_source_images`, `_xai_image_field`; Rust `OpenAiImageClient::parse_response` and `inline_local_sources`.

**Tests first** `xai_image_text_resolution_and_edit_shape` covers single `image`, multiple `images`,
default quality edit model and a four-image preflight failure. `xai_image_ephemeral_url_is_cached` verifies
no auth header on the CDN request. xAI images currently refuse.

**Do** Use profile xai-oauth credentials first if resolved by the port's provider pool, else `XAI_API_KEY`;
default `https://api.x.ai/v1`. POST `/images/generations` with model, prompt, ratio and resolution.
Default `grok-imagine-image` and `1k`; allow `2k`. For edit use `/images/edits` with model, prompt, and
`image:{url,type:"image_url"}` or `images:[...]` for 2–3. Default edit model
`grok-imagine-image-quality` per `_resolve_edit_model`. No resolution/ratio edit fields. Validate max three
references before opening input files. Keep a 120-second request budget. Prefer validated `data[0].file_output.public_url`;
otherwise parse b64_json or cache the ephemeral `url`. Preserve usage and supported file_output metadata.

**Accept** `cargo test -p hermes-tools image_generate::xai` passes.

**If** xAI OAuth is supplied for only the inference host, verify its profile endpoint authorization before sending the token.

### F3a. OpenRouter chat images and edits — M

**Files** Existing `crates/hermes-tools/src/image_generate.rs`, `crates/hermes-agent/src/turn_factory.rs`;
new `crates/hermes-tools/src/image_generate/openrouter.rs` with inline tests.

**Read first** Python OpenRouter image plugin `_to_image_url_part`, `_extract_images`,
`OpenRouterCompatImageProvider._generate_via_chat`, `_resolve_model_chain`.
Rust `ImageGenToolConfig` and `download_best_effort`.

**Tests first** `openrouter_chat_images_include_guarded_refs` records POST with text and three image refs and parses
nested data URL output. `openrouter_explicit_model_never_falls_back` simulates access denial. Provider currently refuses.

**Do** Use `OPENROUTER_API_KEY`, `https://openrouter.ai/api/v1`, `OPENROUTER_IMAGE_MODEL`/slot model.
Default chain `openai/gpt-5.4-image-2`, `google/gemini-3-pro-image`; a pin is single model.
POST /chat/completions `{model,modalities:["image","text"],messages:[{role:"user",content:[...]}],
image_config:{aspect_ratio:"1:1"}}`. Include up to three `image_url` refs after text. Apply upstream attribution
headers and 300-second request timeout. Parse `choices[].message.images[].image_url.url`; cache bytes or guarded
URL and record usage if available. Match `_generate_via_chat` fallback classifications for the default chain only.

**Accept** `cargo test -p hermes-tools openrouter_chat_` passes.

**If** A success response has no image, return the upstream empty-result error and keep usage for the billed call.

### F3b. OpenRouter Images API controls — M

**Files** Existing `crates/hermes-tools/src/image_generate/openrouter.rs` and `image_generate.rs`;
new `crates/hermes-tools/src/image_generate/openrouter/image_api.rs` with inline tests.

**Read first** Python OpenRouter image plugin `_select_surface`, `_fetch_image_api_catalog`, `_IMAGE_API_MODELS`,
`_build_image_api_payload`, `_generate_via_image_api`; Rust F3a.

**Tests first** `openrouter_images_surface_route_and_knob_caps`, `openrouter_images_supports_reference_edit`,
`openrouter_images_model_catalog_cache_is_scoped`. F3a exposes only chat wire.

**Do** Resolve `image_gen.openrouter.surface` or `OPENROUTER_IMAGE_API_SURFACE` (images/chat). The two chat-only
models stay on the chat surface unless explicitly forced per Python. Known image models use images; unknown IDs qualify
through GET /images/models with 900-second base/credential-scoped cache. POST /images/generations with model, prompt,
supported `aspect_ratio,resolution,quality,background,output_format,output_compression,seed,n` and
`input_references:[{type:"image_url",image_url:{url}}]`. Port per-model enums and input/count limits from the
Python table and emit dropped/clamped notes. Keep the first delivered result plus the accepted extras.
Preserve API fallback statuses exactly for eligible unpinned calls; a configured model never silently changes.

**Accept** `cargo test -p hermes-tools openrouter_images_` passes.

**If** An operator pins an unverified Images API model, use `_UNKNOWN_IMAGE_API_MODEL` rather than inferring controls.

### F3c. Codex image generation and editing — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/image_generate.rs` and `crates/hermes-agent/src/turn_factory.rs`;
new `crates/hermes-tools/src/image_generate/codex.rs` with inline tests.

**Read first** Python `plugins/image_gen/openai-codex/__init__.py:_read_codex_credential`,
`_normalize_input_images`, `_build_image_request`, `_post_image_request`;
`plugins/image_gen/_common.py:GPT_IMAGE_2_TIERS`, `size_for`. Rust
`turn_factory::codex_oauth_key`, `image_generate::inline_local_sources`, `hermes_llm::codex::convert_tools`.

**Tests first** `codex_images_edit_uses_same_credential_and_endpoint` uses scoped fakes, two image inputs and
an injected hostile endpoint. `codex_image_virtual_quality_tier_maps_to_real_model` expects actual gpt-image-2.
Today openai-codex image routing is absent.

**Do** Resolve OAuth token and allowlisted base URL together from the active Codex provider, never from image tool
arguments. Auth failure uses `_NO_AUTH`. Model key `OPENAI_IMAGE_MODEL` or configured slot; default
`gpt-image-2-medium`; low/medium/high virtual tiers all send gpt-image-2. POST /images/generations or /images/edits,
JSON `{prompt,model:"gpt-image-2",n:1,quality,size,background:"opaque"}`, plus edits `images` per
`_normalize_input_images`. Cap at sixteen raster refs, MIME allowlist PNG/JPEG/GIF/WebP, and 25 MiB per image.
Use profile-bound Codex auth headers and unique x-codex-image-turn-id. No redirects with OAuth. Parse bounded
b64_json and cache with actual format; preserve imagegen_request_id for support.

**Accept** `cargo test -p hermes-tools codex_images_` and the quality-tier test pass.

**If** No active Codex grant exists, return the upstream authorization guidance without falling back to an API key.

### F4. Nous managed image routing — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/image_generate.rs`, `image_generate/openrouter.rs`,
`crates/hermes-agent/src/turn_factory.rs` (`image_gen_config`, `media_provider_selection`).

**Read first** Python `tools/image_generation_managed.py:managed_route`, `managed_backend_for_model`,
`tools/image_generation_tool.py:_resolve_managed_fal_gateway`, `_maybe_route_managed_model`,
`plugins/image_gen/openrouter/__init__.py:_build_providers`; Rust `FalImageClient` and C2's origin gate.

**Tests first** `nous_routes_fal_krea_and_portal_by_model`, `nous_portal_model_never_falls_back_to_personal_fal`,
`nous_bearer_cannot_cross_origin`. Explicit Nous currently refuses.

**Do** Route absent or FAL model ID to `fal-queue`, registered Krea IDs to `krea`, and all other explicitly
selected Nous models to Portal through the chat image adapter. Honor legacy `image_gen.use_gateway`,
`NOUS_IMAGE_MODEL`, and the stored model per Python. Managed FAL/Krea use scoped Nous token plus configured gateway
origins; Portal goes to the resolved Nous OpenAI-compatible runtime. Use C2's exact origin comparison, disable
automatic redirects for auth traffic, and keep the token out of output downloads. Respect Krea fallback only on its
upstream eligibility rules. An explicit Portal model or a managed entitlement failure gets a named refusal.

**Accept** `cargo test -p hermes-tools nous_` passes against fake managed routes.

**If** A direct key is available but selection is explicit Nous, retain managed billing choice. Python has no standalone
Nous video provider in the inspected registry, so F5–F7 use the actual video plugin IDs.

### F5. DeepInfra video — M

**Files** Existing `crates/hermes-tools/src/video_generate.rs` (`video_generate_payload`, registration),
`crates/hermes-agent/src/turn_factory.rs` (`video_gen_config`); new
`crates/hermes-tools/src/video_generate/deepinfra.rs` with inline tests.

**Read first** Python `plugins/video_gen/deepinfra/__init__.py:DeepInfraVideoGenProvider`,
`agent/video_gen_provider.py:OpenAICompatibleVideoGenProvider.generate`;
Rust `hermes_media::video::HttpVideoClient` and `video_generate::video_error`.

**Tests first** `deepinfra_video_create_poll_content` expects the provider's multipart fields and authorized content
download to a profile MP4. `deepinfra_video_missing_model_refuses_before_network` asserts no request.
Current video selection only supports fal.

**Do** Use `DEEPINFRA_API_KEY`, base `https://api.deepinfra.com/v1/openai`, and configured DeepInfra video
model then first ID from the scoped DeepInfra `video-gen` catalogue (no baked model).
Build POST /videos with model, prompt, optional seconds as string, size, aspect_ratio, image_url,
negative_prompt and seed as in `OpenAICompatibleVideoGenProvider.generate`. Inline confined local sources.
GET /videos/{id} every 5 seconds for at most 900 seconds. Accept completed or succeeded. Prefer `data[].url`
and use the guarded downloader without bearer. If absent, GET /videos/{id}/content with bearer at the configured
origin only. Validate and store through the existing media cache.
Advertise min/max duration 1/10, aspect 16:9/9:16/1:1, resolutions 480p/720p/1080p and model capabilities.

**Accept** `cargo test -p hermes-tools deepinfra_video_` passes.

**If** Both model config and the live catalogue are empty, return `no deepinfra video model available (live catalog empty?)`
with `no_model`.

### F6. OpenRouter video — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/video_generate.rs`, `crates/hermes-agent/src/turn_factory.rs`;
new `crates/hermes-tools/src/video_generate/openrouter.rs` with inline tests.

**Read first** Python `plugins/video_gen/openrouter/__init__.py:OpenRouterVideoGenProvider._catalog`, `_poll`,
`_save_completed_video`, `generate`, `_build_payload`; Rust `video_generate::video_generate_payload`,
`image_generate::guard_delivery_hop`.

**Tests first** `openrouter_video_clamps_live_capabilities_and_polls` checks nearest options and optional toggles.
`openrouter_video_content_redirect_drops_auth` checks origin and MIME. Today no OpenRouter video request runs.

**Do** Use `OPENROUTER_API_KEY`, `https://openrouter.ai/api/v1`, default `minimax/hailuo-3-max`.
GET /videos/models, filter generative rows, cache for 300 seconds with 10-second lookup, and use the shipped
snapshot on failure. Use `_nearest` to clamp ratio, resolution and duration. POST /videos with model,prompt,
optional `frame_images` with first_frame, up to three `input_references`, and only supported seed/audio.
Poll GET /videos/{id} every 10 seconds, with a 900-second deadline and max 60 seconds per request. Download authenticated
GET /videos/{id}/content from its configured origin. Do not follow vendor-supplied unsigned links with bearer.
On redirect, validate and pin every hop, dropping credentials on origin change. Preserve video result fields.

**Accept** `cargo test -p hermes-tools openrouter_video_` passes.

**If** The vendor's catalogue is unavailable, use the upstream snapshot to keep known capabilities deterministic.

### F7a. xAI video generation — M

**Files** Existing `crates/hermes-tools/src/video_generate.rs`, `crates/hermes-agent/src/turn_factory.rs`;
new `crates/hermes-tools/src/video_generate/xai.rs` with inline tests.

**Read first** Python xAI video plugin `_generate_xai_video_async`, `_clamp_duration`, `_resolve_model_for_modality`,
`_submit_xai_video_payload`. Rust F2 config selection and F6 polling.

**Tests first** `xai_video_modalities_select_model_and_limits`, `xai_video_polls_done_and_reports_usage`;
current path refuses provider xai.

**Do** Share F2 credentials. Default text model `grok-imagine-video`, image `grok-imagine-video-1.5`.
Use `POST /videos/generations` with model, prompt, duration, aspect_ratio, resolution and optional image or
reference_images. Cap references at seven, forbid combining image and references, select text model for references.
Clamp duration from Python, 1–15 seconds (references cap at 10), defaults 8 seconds, 16:9, 720p. POST once with an
idempotency key and 60-second timeout,
then poll GET /videos/{request_id} every 5 seconds for 240 seconds, per-poll max 30 seconds. Accept done only.
Return request_id, operation, effective model, resolution and reported duration, usage plus validated URL.
Keep provider metadata without logging the signed URL. No arbitrary re-submit after timeout.

**Accept** `cargo test -p hermes-tools xai_video_` passes.

**If** A provider returns a temporary URL and no public URL, preserve upstream chaining semantics only after validation.

### F7b. xAI video edits, extensions and optional storage — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/video_generate/xai.rs`, `video_generate.rs`,
`image_generate/xai.rs`, `crates/hermes-agent/src/turn_factory.rs`. Inline tests in video xai.rs.

**Read first** Python xAI video plugin `_xai_video_schema`, `_run_xai_video_tool`, `run_xai_video_edit`,
`run_xai_video_extend`, `_video_input_from_public_url`; xAI image plugin `storage.py:build_xai_storage_options`.

**Tests first** `xai_video_edit_extend_wire_and_duration` distinguishes both endpoints and exact nested video field.
`xai_video_rejects_private_or_local_input_before_submit` asserts no auth-target call for private URL or path.
`xai_storage_enabled_flags_and_safe_result_fields` verifies config opt-in. No edit or extend tool is registered now.

**Do**

1. Register `xai_video_edit` and `xai_video_extend` under the same availability and provider check as upstream register.
   Copy their schemas: prompt and video_url required, and duration optional on extend only.
   Use public HTTPS MP4 and the common URL guard. POST /videos/edits or /videos/extensions with
   `{model,prompt,video:{url:...}}`; extend adds duration clamped 1..10, default 6 seconds. Edit duration defaults 8.
   Reuse F7a submit/poll and the exact user-facing invalid URL error.
2. Port the shared xAI Imagine storage resolver using the config keys/defaults in `read_xai_imagine_storage_config`.
   Use `image_gen.xai.storage` and `video_gen.xai.storage`: `enabled:false` (Rust privacy default),
   `public_url:true`, `expires_after:null`. Cap TTL at 2,592,000 seconds and use 172,800 on invalid positive
   input per storage.py. Copy `storage_options` filename format, public_url and optional TTL after opt-in.
   Preserve the first-use notice per profile including public storage, billing, and the disable path.
   Preserve `public_url`, expiry and reason fields only as the upstream allowlist defines them. No raw provider store
   secrets in payload output or logs. Report temporary URL only when distinct, validated and safe to disclose.

**Accept** `cargo test -p hermes-tools xai_video_` and xAI image tests pass.

**If** A URL is a signed vendor result, validate it but never reflect its sensitive parameters into a tool error.

### G1a. Persistent, multiplexed browser CDP session — M, **STRONG**

**Files** Existing `crates/hermes-browser/src/cdp_client.rs` (`CdpClient::call_inner`, `attach_to_target`),
`crates/hermes-browser/src/lib.rs` (exports) and `crates/hermes-browser/Cargo.toml` (Tokio sync/time); new
`crates/hermes-browser/src/cdp_session.rs` with inline tests.

**Read first** Rust `CdpClient::connect`, `call_page`, `attach_page`. Python `browser/supervisor.py:CDPSupervisor`
(`evaluate_runtime`, `respond_to_dialog`, `snapshot`), `browser/session_cdp.py` supervisor activation.

**Interface** `#[derive(Clone)] pub struct CdpSession` with `pub async fn connect(url: &str) -> Result<Self,
CdpClientError>`, `pub async fn call(&self, session_id: Option<&str>, method: &str, params: Value,
deadline: tokio::time::Instant) -> Result<Value, CdpClientError>` and a bounded event receiver.
Events carry target/session ID, name and params. Closed session invalidates all outstanding handles.

**Tests first** `cdp_session_delivers_events_while_call_waits` emits opening event while first call stalls and
requires second command before it sends replies. `cdp_session_drops_timeout_and_isolates_targets` swaps reply
order and injects stale IDs. Current `call_inner` drops events and awaits one reply.

**Do** Enable the existing Tokio sync and time features for standalone CDP builds. Give one actor the WebSocket. Multiplex
command IDs and response oneshots independently of the event stream.
Use bounded channels and pending-request table, dispatch events by attached session, and keep the existing screenshot
budget while capping all other input. Remove timed-out requests, reject queue saturation, and close pending calls on
socket close. Never hold an exclusive request lock while waiting on a page operation. Attach targets in flatten
mode and enable Page/Runtime for observed sessions. Track target closure and top-level document generation for G2.

**Accept** `cargo test -p hermes-browser cdp_session_` passes.

**If** Events lag the consumer or the socket reconnects, invalidate the snapshot. Never auto-resume a credential operation.

### G1b. Native browser dialog queue and dispatch — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/browser_exec.rs` (`connected_page`, browser handlers and test),
`crates/hermes-agent/src/turn_factory.rs` (`browser_exec_config`, browser registration);
new `crates/hermes-tools/src/browser_exec/dialogs.rs` with inline tests.

**Read first** Python `tools/browser_dialog_tool.py:browser_dialog`, `browser/supervisor.py:respond_to_dialog`,
`browser/supervisor_dialogs.py:DialogSupervisionMixin._admit_dialog`, `_respond`, `_dialog_timeout_expired`.
Rust `run_browser_action`, `run_browser_cdp` and G1a.

**Interface** `browser.dialog_policy: "must_respond"|"auto_dismiss"|"auto_accept"` defaults must_respond;
`browser.dialog_timeout_s: 300`. `register_browser_dialog(&self, config: BrowserExecConfig) -> ContractsResult<()>`.
Request `{action:"accept"|"dismiss",prompt_text:"",dialog_id?:String}`. Success `{success:true,action,dialog}`;
failure `{success:false,error}`. Tool timeout 10 seconds.

**Tests first** `dialog_resolves_blocked_page_on_same_session`, `dialog_multiple_targets_require_candidate_id`,
`dialog_timeout_archives_and_unblocks`, `dialog_close_or_new_socket_invalidates_pending_handle`.
Replace the current not-implemented expectation for browser_dialog.

**Do**

1. Share one lazy actor among browser_exec/browser_cdp/dialog for the current scoped browser session. On
   Page.javascriptDialogOpening, create `d-{sequence}` with type/message/default_prompt/opened_at/frame_id and
   private session ID. Redact and cap message/prompt snapshots with `hermes-security`. Publish pending_dialogs and
   recent_dialogs in browser action results so an interrupted navigation can lead to a dialog call.
2. Use the exact validation errors in `respond_to_dialog`; preserve candidate order. If the supervisor was never
   attached, use browser_dialog's exact no-supervisor message. Include `promptText` only when accepting prompt.
   Send Page.handleJavaScriptDialog with captured CDP session. Claim each dialog exactly once and retire on
   response or close. Track recent 20; mark closed_by agent/auto_policy/remote/watchdog as upstream does.
3. For auto policies respond with default prompt text or dismiss immediately. For must_respond run a 300-second
   watchdog; dismiss expired dialogs. Cancel timers on detach/close. No open handler may outlive registry teardown.

**Accept** `cargo test -p hermes-tools dialog_` and browser/turn-factory tests pass.

**If** A page call is waiting on a dialog, return the pending-dialog snapshot within that call's timeout while keeping
the actor live. The next tool call must reach the same session.

### G1c. Browserbase dialog bridge — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/browser_exec/dialogs.rs`; new
`crates/hermes-tools/src/browser_exec/dialog_bridge.rs` with inline tests.

**Read first** Python `browser/supervisor_dialogs.py:_DIALOG_BRIDGE_SCRIPT`, `_install_dialog_bridge`,
`_on_fetch_paused`, `_respond` and G1b's native queue.

**Tests first** `dialog_bridge_only_intercepts_exact_synthetic_origin` feeds unrelated Fetch requests and expects
continueRequest, never fulfill. `dialog_bridge_prompt_and_timeout_use_fetch_response` expects the correct request ID
and JSON including accept and prompt_text. Native-only G1b misses Browserbase auto-dismissed prompts.

**Do** On admitted cloud sessions needing the bridge, install the constant upstream new-document script and apply
Fetch.enable only to the synthetic `http://hermes-dialog-bridge.invalid/*` URL pattern. Parse exact origin,
cap fields, and correlate requestId with session/frame and a local pending dialog. Continue unrelated requests.
Respond via Fetch.fulfillRequest with base64 JSON body and exact content type. Keep beforeunload native.
Use G1b policy, duplicate protection, deadlines and cleanup. Never treat a bridge request as approval for
an unrelated browser or vault action.

**Accept** `cargo test -p hermes-tools dialog_bridge_` passes.

**If** The cloud endpoint does not support the bridge, keep native capture and expose the capture failure in the session
snapshot.

### G2a. Vault records and profile binding — M, **STRONG**

**Files** Existing `crates/hermes-browser/src/lib.rs`, `crates/hermes-browser/Cargo.toml`, and `Cargo.lock`;
new `crates/hermes-browser/src/credential_vault.rs` with inline tests.

**Read first** Python `agent/vault_store.py:normalize_origin`, `VaultItemMeta`, `VaultStore._validated`,
`agent/vault_backends/base.py:LoginBackend`. Rust `hermes_browser::ProfileVault::assert_confined`,
`hermes_security::CredentialStore`.

**Interfaces**

```rust
pub enum VaultKind { Login, Payment, Address }
pub struct VaultItemMeta {
    pub handle: String,
    pub label: String,
    pub kind: VaultKind,
    pub origin: Option<String>,
    pub allowed_origins: Vec<String>,
    pub identifier: Option<String>,
    pub identifier_type: Option<String>,
    pub has_otp: bool,
}
pub fn normalize_origin(url: &str) -> Result<String, CredentialVaultError>;
pub trait CredentialVaultBackend: Send + Sync {
    fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError>;
    fn metadata(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError>;
    fn resolve(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError>;
    fn is_unlocked(&self) -> bool;
}
```

**Tests first** `vault_origin_exact_scheme_host_effective_port` checks normalized IPv6, IDNA, paths and non-HTTP.
`vault_metadata_has_no_payment_or_login_secrets` checks serialization. No Rust browser credential record exists today.

**Do** Introduce the trait and metadata structs in a module distinct from the existing path-only vault.
Use `CredentialVaultError` with typed Locked, NotFound, InvalidOrigin, Corrupt and Backend cases. Reuse direct
`url = "=2.5.9"`, add direct `secrecy = "0.10.3"`, and add the existing `hermes-security` path dependency. VaultSecret holds
an
allowlisted field map of SecretString and has no Serialize. Normalize exact origin, including default ports and
IPv6. Reject URL creds and opaque schemes. Port login identifier type, payment/address fields, required inputs and
origin rules from `_validated`. Metadata handles keep backend prefix, never encode the password or browser cookie.

**Accept** `cargo test -p hermes-browser vault_origin_` and metadata tests pass.

**If** A saved non-login item has no explicit site origin, show it unavailable and refuse fill. Never infer permissions by
domain.

### G2b. Durable local vault and native keychain seam — M, **STRONG**

**Files** Existing `crates/hermes-browser/src/credential_vault.rs` and `Cargo.toml`, `Cargo.lock`;
new `crates/hermes-browser/src/credential_vault/local.rs` with inline tests.

**Read first** Python `agent/vault_store.py:VaultStore._read_all`, `_write_all`, `add_item`, `_locked`,
`agent/vault_keychain.py:owns`; Rust `CredentialStore`, `ProfileVault::assert_confined`, `atomic_write_with_mode`.

**Interface** `pub struct LocalCredentialVault` with
`pub fn open(profile: &Path, keychain: Option<Arc<dyn CredentialStore>>, key_storage: &str)
-> Result<Self,CredentialVaultError>` and `pub fn add_login(&self, origin: &str, label: &str, identifier: &str,
password: SecretString) -> Result<VaultItemMeta,CredentialVaultError>`. Config `vault.key_storage: file|keychain`,
default file.

**Tests first** `vault_local_round_trip_with_generated_key`, `vault_keychain_does_not_fallback_to_plaintext`,
`vault_corrupt_file_is_never_overwritten` and `vault_concurrent_writers_keep_both_records`. Current port has no store.

**Do**

1. Write an explicitly versioned Rust vault under `<profile>/vault/vault-rs.json.enc`; keep the Python encrypted
   vault intact. Add existing `ring = "=0.17.14"` and `hermes-config` path dependency for locked atomic writes. Use
   AES-256-GCM, a random key and a unique random 96-bit nonce per write.
   Authenticate the format/version plus profile binding as AAD, store ciphertext only. Reject malformed/unknown
   version, oversized file, symlinks, and wrong key before writing. Return safe diagnostics with no raw records.
2. Keep key in a distinct 0600 Rust key file or the injected OS keychain using a profile-owned account ref. No
   plaintext fallback for an unavailable keychain. Cross-process lock covers load/decrypt/update/write; use same-dir
   atomic write, 0600 file, owner-only directory and directory fsync. Do not generate a new key over an existing
   encrypted file that cannot be opened.
3. Use `vault_` plus 12 random lowercase hex digits for locally added item. Preserve metadata and timestamps.
   Apply validated origin and item fields. Put all ciphertext and keys out of file/tool results.
   Keep Python vault import separate because the formats and keychain ownership differ.

**Accept** `cargo test -p hermes-browser vault_local_` and the keychain and concurrency tests pass.

**If** The host has no native keychain provider, require an injected one for keychain mode; file mode stays encrypted.

### G2c. Vault dispatch, metadata list and masked prompts — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/browser_exec.rs` (`browser_vault_spec`, `browser_vault_handler`),
`crates/hermes-agent/src/turn_factory.rs` (browser config/registration); new
`crates/hermes-tools/src/browser_exec/vault.rs` with inline tests.

**Read first** Python `tools/browser_vault_tool.py:_handle_vault`, `browser_vault_list`, `_prompt_unavailable`,
`browser_vault_save_login`, `browser_vault_unlock`; `agent/vault_backends/unlock.py`. Rust G1b/G2a.

**Interface** `pub fn register_browser_vault(&self, config: BrowserExecConfig) -> ContractsResult<()>`.
Inject a `VaultPrompt` with typed masked methods for save login, code, unlock and payment confirmation. No plain
text prompt path. Request `{action:"list"|"fill"|"save_login"|"enter_code"|"unlock",handle?,backend?,label?,target?}`
where target browser (default) or preview, backend onepassword or bitwarden.

**Tests first** `vault_list_returns_metadata_and_locked_backends`, `vault_save_headless_is_prompt_unavailable`,
`vault_target_preview_never_falls_back_to_browser`. Replace the current named-refusal expectation for list.

**Do** Match the Python schema and messages. Implement list with `success,items,locked,errors,hint`, each item
`handle,backend,label,kind,origin,available` and optional allowed_origins, two_factor and identifier metadata.
Dispatch save_login through an origin-pinned masked callback. If declined show `save_declined`, if unavailable
`prompt_unavailable`. Persist through G2b after origin recheck, then call the same fill path from G2e.
Preserve the Python's nested fill result and next message if the save succeeded but the page changed.
Unlock uses a masked request and real backend; absent manager or headless gives named guidance. For preview use its
own authenticated callback or return the Python preview unavailable result. Do not route a preview request to CDP.

**Accept** `cargo test -p hermes-tools vault_list_` and masked prompt/preview tests pass.

**If** The host channel returns a secret as general chat text, refuse and avoid storing or reading it. Provide a typed
private reply.

### G2d. 1Password and Bitwarden adapters — M, **STRONG**

**Files** Existing `crates/hermes-browser/src/credential_vault.rs`; new
`crates/hermes-browser/src/credential_vault/managers.rs` with inline tests. Bind config in
`crates/hermes-agent/src/turn_factory.rs` using `ProfileSecrets`.

**Read first** Python `agent/vault_backends/onepassword.py:OnePasswordLoginBackend`,
`agent/vault_backends/bitwarden.py:BitwardenLoginBackend`, `agent/vault_backends/unlock.py`,
`agent/vault_backends/base.py:run_with_stdin_secret`, `run_with_secret_env`. Rust G2a and bounded subprocess style A1.

**Tests first** `vault_manager_unlock_credentials_never_use_argv`, `vault_manager_locked_then_relocks`,
`vault_manager_normalizes_allowed_origins`. Test with injected local CLI fakes, no manager/account required.

**Do** Detect `op` and `bw` unless `vault.onepassword.enabled` or `vault.bitwarden.enabled` is false. Use binary_path or
lookup
`op` / `bw`; handle prefixes `op:` / `bw:`. Copy argv and response mappings from each backend's
`list_items`, `resolve_password`, `resolve_otp`. For op unlock use `signin --raw` and stdin, configured
account; read service account or Connect settings from profile secrets only. For bw use
`unlock --raw --nointeraction --passwordenv HERMES_BW_MASTER` with password only in child env. Keep session
tokens scoped to the profile and backend; expire after 30 minutes idle and honor generation invalidation. Use capped output,
deadline, scrubbed child env and sanitized errors. Restrict resolution to a handle returned by that profile's
metadata listing. Page-bound resolve occurs only through G2e.

**Accept** `cargo test -p hermes-browser vault_manager_` passes.

**If** The CLI returns locked/session-expired, invalidate the in-memory token. No implicit relaunch or password retry.

### G2e. Page-bound credential fill — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/browser_exec/vault.rs`,
`crates/hermes-browser/src/cdp_session.rs`; new
`crates/hermes-tools/src/browser_exec/vault_fields.rs` (inline tests).

**Read first** Python `tools/browser_vault_tool.py:_bound_page_origin`, `_pinned_page_session`,
`_fill_bound_page`, `_js_write`, `_read_back`; `agent/vault_login_classifier.py:build_inspection_js`,
`classify_login_control`, `select_password_fill`, `build_fill_js`, `build_fill_verify_js`. Rust G1a.

**Tests first** `vault_origin_mismatch_never_resolves_credential` uses an instrumented backend,
`vault_two_tabs_and_same_origin_navigation_reject_stale_binding`, `vault_fill_counts_without_values_or_submit`,
`vault_checkout_requires_fresh_payment_consent`. No current Rust fill handler.

**Do**

1. Select a page by the current authenticated session, inspect only visible, eligible controls, and bind
   target/session/main frame/document generation and normalized origin. Check origin against stored allowlist.
   No credential resolution if any binding check fails, user takeover lease exists, or payment consent is absent.
   Payment always needs fresh human approval on checked origin before resolve. Address obeys the same origin bind.
2. Stamp only classified target controls with a random per-operation nonce. After approval, recheck the page
   and metadata snapshot, then resolve and fill only approved fields through a private, no-log CDP channel. Use
   native setters and events from the existing classifier scripts. Recheck frame, origin and nonce in the same
   document during write. For login identifier use the pinned input path when needed for reactive frameworks.
   Never use a simulated focus keystroke to deliver passwords, card numbers, CVC or codes.
3. Verify retained values as booleans only. Return success, filled_fields, origin and upstream next guidance.
   Scrub all exception paths, bound result lengths, and remove only the operation's own stamps. If the site keeps
   no fields, return `fill_not_written`; if navigation invalidates the binding, `origin_changed` or
   `session_changed`. Never click submit and never re-run a fill after a page change.

**Accept** `cargo test -p hermes-tools vault_fill_` plus origin and payment tests pass.

**If** A headless or preview surface cannot establish the same bind and takeover fence, refuse before resolving a secret.

### G2f. Browser vault one-time codes — M, **STRONG**

**Files** Existing `crates/hermes-tools/src/browser_exec/vault.rs`, `vault_fields.rs`,
`crates/hermes-browser/src/credential_vault/local.rs`. Inline tests in vault_fields.rs.

**Read first** Python `tools/browser_vault_tool.py:browser_vault_enter_code`, `_enter_code_on_page`,
`agent/vault_store.py:normalize_otp_secret`, `totp_now`; `agent/vault_login_classifier.py:classify_otp_controls`,
`build_otp_fills`. Rust G2e.

**Tests first** `vault_code_multi_box_reply_is_count_only`, `vault_code_never_mints_on_wrong_origin`,
`vault_code_prompt_decline_and_headless_are_distinct`. Use a published TOTP test vector and fake page.
G2e handles login/payment/address forms only.

**Do** Reuse G2e exact-origin document pin and rendered-control probe. Select a single OTP input or the segmented set
per Python. If none, return `no_code_field` with Python's device/passkey instructions. Resolve an associated
authenticator seed only after binding and use the vetted ring HMAC-SHA1 legacy TOTP algorithm (six digits, 30 seconds).
For manager OTP, use G2d backend. For missing seed, request masked code, trim spaces/hyphens, distinguish unavailable
from `code_declined`. Pin again before writing and return only success, filled_fields, origin, source and next
guidance. Keep secret-derived values out of logs and exceptions.

**Accept** `cargo test -p hermes-tools vault_code_` passes.

**If** The form auto-submits on the last digit, report the accepted fill without sending any additional submit action.

### G2g. Connect vault prompts to interactive surfaces — M, **STRONG**

**Files** Existing `crates/hermes-cli/src/approval.rs` (prompt channel), `crates/hermes-cli/src/tui.rs`
(prompt rendering), `crates/hermes-agent/src/turn_factory.rs` (typed host injection).
Use the `browser_vault_preview.py` contract when wiring the companion desktop callback.

**Read first** Python `tools/browser_vault_preview.py:run_preview_vault`, `agent/vault_backends/unlock.py`,
`tui_gateway/contracts/server_requests.py:VaultSaveLoginRequestParams`, `VaultUnlockRequestParams`,
`VaultCodeRequestParams`; Rust `approval::channel_clarify_prompt_delivers_scripted_answer`,
`browser_approval_preview`, and `hermes_tui_gateway::AppState::enqueue_srq`.

**Tests first** `vault_prompt_does_not_use_echo_or_tool_transcript` delivers a scripted secret via private oneshot and
asserts no text event or history. `vault_decline_cancels_on_turn_end` verifies dismissal and zero secret writes.
G2c's default handler has no interactive prompt bound.

**Do** Use a typed private request/reply channel. Pass only prompt metadata to
the renderer. Mask input and clear it on submit/cancel. Desktop server requests:
`vault.unlock_prompt` takes `{backend,display_name}` (120s); `vault.save_login` takes `{origin,site}` (180s);
`vault.code` takes `{site,hint}` (180s). Private `ValueResult` carries the response. For save use its
`{identifier,password}` JSON value. Keep these requests out of public replay and history. Bind each reply to active
profile/session/turn and
operation ID. Return privacy-preserving decline/unavailable status on close. Adopt the desktop preview callback
only when it verifies an unchanged document; keep the managed browser origin check and human lease in force.

**Accept** `cargo test -p hermes-cli vault_prompt_` and TUI prompt tests pass.

**If** Desktop preview callbacks are absent in the companion plan, expose `prompt_unavailable` and verify managed
browser separately. Never redirect private input to ordinary messages.

### G2h. Desktop vault metadata and user-entered records — M, **STRONG**

**Files** Existing `crates/hermes-tui-gateway/src/dispatch.rs` (`dispatch_method`),
`crates/hermes-tui-gateway/src/state.rs` (`AppState`); new
`crates/hermes-tui-gateway/src/state/vault.rs`. Extend `crates/hermes-browser/src/credential_vault/local.rs`
(`LocalCredentialVault::add_login` / typed item record methods).

**Read first** Python `tui_gateway/methods_vault.py` add, list, update, remove, unlock and preview handlers,
`tui_gateway/contracts/profiles_vault_complete_foreign_subagents.py` vault request/result classes,
`agent/vault_store.py:VaultStore.add_item`, `update_item`, `remove_item`. Rust `AppState::resolve_srq`.

**Tests first** `vault_rpc_metadata_and_mutation_are_profile_scoped` uses two temp profiles, checks typed created
payment/address metadata and rejects a foreign handle. `vault_rpc_secret_fields_never_enter_replay` checks
event/history storage. G2c supports save_login only and the TUI gateway's vault methods are inventory entries.

**Do** Bind existing Desktop Settings requests to the profile owned by the authenticated client. Support metadata
`vault.list`, `vault.sources`, and typed user-originated `vault.add`, `vault.update`, `vault.remove` using
the exact upstream VaultAddParams, VaultUpdateParams and results. Use locked G2b writes for all three item kinds.
Retain creation timestamp across update. Require the existing UI confirmation for removal and expose no removal
action to the agent. Unlock and preview delegate only through G2g's private surface and G2e's origin guard.
Do not persist raw request params or private prompt replies. Report per-backend availability and locked state.

**Accept** `cargo test -p hermes-tui-gateway vault_rpc_` passes against injected vault/preview callbacks.

**If** The Rust keychain feature is unavailable, allow encrypted file mode and show a named keychain error.

**Out of scope**

- No changes to upstream Python or to another Muse plan. No application implementation in this planning lane.
- Local PDF layout uses the Poppler text layer and includes upstream-style scan coverage. Hosted OCR is not included.
- Non-Office document extraction, SQLite inspection and pruned archive pagination belong to their own read_file work.
- Direct tool catalogues from third-party plugin discovery need the corresponding plugin loader. Only registered,
  dispatchable tools may be deferred or shown in dashboard toolsets.
- Guest identity issuance and the full entitled Nous portal resolver are owned by profile auth. This plan admits
  a profile-scoped explicit gateway grant until those owners provide the shared resolver.
- Vault stores use a separate Rust format. Python vault import and browser password database import are outside this
  plan. Use the existing user-facing vault entry flow to populate new items. No vault secrets are imported by a model.
- MCP custom TLS certificates, insecure TLS verification, and arbitrary third-party OAuth issuer exceptions need
  separate trust configuration. The default transport validates TLS.

**Order and parallel work**

The table gives dependencies. Start A1, B1, C1, D1, E2a, F1a, F5, G1a or G2a when their files are free.
Pin shared files for the entire task, especially turn_factory.rs, agent.rs, browser_exec.rs, Cargo.lock and
dashboard_api_ext.rs. E1 can run alongside A2/A3. D4a can run alongside C5 once D3 lands. G1c can run
alongside G2a/G2b. Run one owner at a time for shared files and any task that changes the Rust lockfile.
Desktop adapters follow plan 10's authenticated hooks. Use the task accept checks before releasing dependents.

**Final check**

Run this on the completed branch with Poppler and the test fixtures installed. The named tests use fake origins and
injected credentials. The CLI portion needs a disposable Rust profile and deliberately supplied test account.
Set `MUSE_SMOKE_BIN` to the built binary and `MUSE_SMOKE_HOME` to that disposable profile, not a daily profile.
Place `fixture.pdf`, `fixture.ipynb`, `fixture.docx`, `fixture.xlsx` and `fixture.pptx` in the smoke
working directory. Install Poppler and the pinned anydoc helper for that CLI leg. Give the smoke profile an MCP
server `smoke` whose `ping_text` tool echoes `MUSE_MCP_OK`. Configure the test model to call the tools in order.
Keep paid provider smoke calls explicit.

```sh
set -euo pipefail
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
run_suite() {
  while awk '{exit !($1 > 25)}' /proc/loadavg; do sleep 30; done
  cargo test --offline -p "$1" --no-fail-fast
}
for crate in hermes-tools hermes-media hermes-browser hermes-agent hermes-llm \
  hermes-daemon hermes-tui-gateway hermes-cli; do
  run_suite "$crate"
done
if [ -n "${MUSE_SMOKE_BIN:-}" ] && [ -n "${MUSE_SMOKE_HOME:-}" ]; then
  for file in fixture.pdf fixture.ipynb fixture.docx fixture.xlsx fixture.pptx; do test -f "$file"; done
  doc_prompt='Call read_file once per fixture.pdf, fixture.ipynb, fixture.docx, fixture.xlsx and fixture.pptx.'
  mcp_prompt='Find the smoke MCP proxy with tool_search, describe it, and invoke it without arguments via tool_call.'
  echo_prompt='Find and call mcp__smoke__ping_text via tool_call with the argument needed to echo MUSE_MCP_OK.'
  HERMES_HOME="$MUSE_SMOKE_HOME" "$MUSE_SMOKE_BIN" chat --format stream-json \
    -q "$doc_prompt $mcp_prompt $echo_prompt" |
    jq -s -e '([.[] | select(.type=="tool_result" and .name=="read_file"
      and .is_error==false and (.output | contains("extracted_document")))] | length)==5
      and any(.[]; .type=="tool_result" and .name=="tool_search" and .is_error==false)
      and any(.[]; .type=="tool_result" and .name=="tool_call" and .is_error==false
        and (.output | contains("MUSE_MCP_OK")))'
fi
printf '%s\n' 'tools-and-mcp smoke passed'
```

Expected tests: ordered result envelopes, correct page offsets, denied private/cross-profile/replayed actions,
no raw secret in output, and no repeated mutating provider POST. The CLI leg prints `true` then the final pass line.
If the model skips a call, the CLI leg fails. Inspect the JSONL to distinguish prompt behavior from tool failure.

For the live pass, use a test MCP server to perform initialize, discovery, echo and form elicitation over Streamable
HTTP and legacy SSE. Complete OAuth in the user browser and observe `approved` then reconnect; the fake IdP tests
cover issuer/state failures without an account. Use a public PDF URL and one configured backend per web/media
provider to confirm vendor wire and result delivery. Live OAuth, managed connectors, paid search/image/video
providers and password managers need their respective authorized test accounts. Confirm Chromium dialog, test-origin
login and masked 2FA on a local HTML fixture. Browserbase bridge behavior needs a Browserbase test session.
