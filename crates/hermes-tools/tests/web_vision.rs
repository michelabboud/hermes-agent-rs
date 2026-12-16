//! `web_search` + `vision_analyze` dispatch tests.
//!
//! Every call goes through the real registry pipeline. HTTP is faked
//! two ways: an in-test recording `HttpTransport` (provider-shape
//! assertions) and a real loopback server on `127.0.0.1:0` served by
//! the live reqwest transport (fetch assertions). The LLM side uses
//! `hermes-llm`'s scripted `FakeTransport`, which records every
//! normalized request. No test touches the public network: DNS is
//! injected, and the only socket bound is loopback port 0.

use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_llm::{FakeTransport as LlmFakeTransport, NormalizedResponse};
use hermes_media::transport::{HttpRequest, HttpResponse, HttpTransport};
use hermes_media::{MediaError, Result as MediaResult, WebSearchClient};
use hermes_tools::{HermesToolRegistry, VisionToolConfig, resolve_vision_model};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const LITE_HTML: &str = r#"<html><body><table>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fcats&amp;rut=abc" class='result-link'>Cats</a></td></tr>
<tr><td class='result-snippet'>All about cats.</td></tr>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdogs&amp;rut=def" class='result-link'>Dogs</a></td></tr>
<tr><td class='result-snippet'>All about dogs.</td></tr>
</table></body></html>"#;

/// Recording HTTP fake transport with queued responses.
struct FakeHttp {
    requests: Arc<Mutex<Vec<HttpRequest>>>,
    responses: Mutex<std::collections::VecDeque<HttpResponse>>,
}

impl FakeHttp {
    fn new(responses: Vec<HttpResponse>) -> Self {
        Self {
            requests: Arc::new(Mutex::new(Vec::new())),
            responses: Mutex::new(responses.into()),
        }
    }
    fn captured(&self) -> Vec<HttpRequest> {
        self.requests.lock().unwrap().clone()
    }
    fn arc(self) -> Arc<Self> {
        Arc::new(self)
    }
}

#[async_trait::async_trait]
impl HttpTransport for FakeHttp {
    async fn execute_pinned(
        &self,
        req: &HttpRequest,
        _resolutions: hermes_media::transport::PinnedResolutions,
    ) -> MediaResult<HttpResponse> {
        self.execute(req).await
    }

    async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
        self.requests.lock().unwrap().push(req.clone());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| MediaError::Transport {
                provider: "fake-http".into(),
                detail: "no queued response".into(),
            })
    }
}

fn http_response(status: u16, body: Vec<u8>) -> HttpResponse {
    HttpResponse {
        status,
        headers: vec![],
        body,
    }
}

async fn dispatch(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
    registry
        .dispatch(ToolCall {
            name: name.to_string(),
            arguments: args,
        })
        .await
        .unwrap()
}

fn png_bytes(w: u32, h: u32) -> Vec<u8> {
    let img = image::RgbaImage::from_pixel(w, h, image::Rgba([10, 20, 30, 255]));
    let mut buf = Vec::new();
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .unwrap();
    buf
}

fn search_registry(client: Arc<WebSearchClient>, backend: Option<&str>) -> HermesToolRegistry {
    let registry = HermesToolRegistry::new();
    registry
        .register_web_search(client, backend.map(str::to_string))
        .unwrap();
    registry
}

#[tokio::test]
async fn web_search_ddg_payload_and_limit_clamp() {
    let fake = FakeHttp::new(vec![
        http_response(200, LITE_HTML.as_bytes().to_vec()),
        http_response(200, LITE_HTML.as_bytes().to_vec()),
    ])
    .arc();
    let registry = search_registry(
        Arc::new(WebSearchClient::new(fake.clone(), None).unwrap()),
        None,
    );

    let out = dispatch(
        &registry,
        "web_search",
        json!({"query": "cats and dogs", "limit": 5}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert_eq!(out["content"]["success"], json!(true));
    let web = &out["content"]["data"]["web"];
    assert_eq!(web.as_array().unwrap().len(), 2);
    assert_eq!(web[0]["title"], json!("Cats"));
    assert_eq!(web[0]["url"], json!("https://example.com/cats"));
    assert_eq!(web[0]["description"], json!("All about cats."));
    assert_eq!(web[0]["position"], json!(1));
    assert_eq!(web[1]["position"], json!(2));

    // limit 0 clamps to 1 (upstream clamp), so exactly one hit returns.
    let out = dispatch(
        &registry,
        "web_search",
        json!({"query": "cats", "limit": 0}),
    )
    .await;
    assert_eq!(out["content"]["data"]["web"].as_array().unwrap().len(), 1);
    assert_eq!(fake.captured().len(), 2);
}

#[tokio::test]
async fn web_search_empty_query_and_unknown_backend_are_honest_errors() {
    let fake = FakeHttp::new(vec![]).arc();
    let registry = search_registry(
        Arc::new(WebSearchClient::new(fake.clone(), None).unwrap()),
        None,
    );
    let out = dispatch(&registry, "web_search", json!({"query": "  "})).await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert_eq!(
        out["error"],
        json!("web_search needs a non-empty 'query' string.")
    );
    assert!(fake.captured().is_empty(), "empty query must not fetch");

    // Exa is implemented now: an unkeyed pin is upstream's
    // missing-key error, still without touching the transport.
    let exa_registry = search_registry(
        Arc::new(WebSearchClient::new(fake.clone(), None).unwrap()),
        Some("exa"),
    );
    let out = dispatch(&exa_registry, "web_search", json!({"query": "cats"})).await;
    assert_eq!(out["success"], json!(false), "{out}");
    let error = out["error"].as_str().unwrap();
    assert!(
        error.contains("EXA_API_KEY environment variable not set"),
        "{error}"
    );
    assert!(
        fake.captured().is_empty(),
        "missing-key backend must not fetch"
    );

    // Unknown backend names name the implemented subset. (The
    // pin was "firecrawl" until firecrawl landed in E2d; an
    // implemented backend fetches instead of refusing.)
    let unknown_registry = search_registry(
        Arc::new(WebSearchClient::new(fake.clone(), None).unwrap()),
        Some("bogus-backend"),
    );
    let out = dispatch(&unknown_registry, "web_search", json!({"query": "cats"})).await;
    assert_eq!(out["success"], json!(false), "{out}");
    let error = out["error"].as_str().unwrap();
    assert!(
        error.contains("unsupported web search backend \"bogus-backend\""),
        "{error}"
    );
    assert!(error.contains("ddgs"), "{error}");
    assert!(error.contains("tavily"), "{error}");
    assert!(error.contains("exa"), "{error}");
    assert!(
        fake.captured().is_empty(),
        "unsupported backend must not fetch"
    );
}

#[tokio::test]
async fn web_search_brave_without_key_is_honest_error() {
    let fake = FakeHttp::new(vec![]).arc();
    let registry = search_registry(
        Arc::new(WebSearchClient::new(fake.clone(), None).unwrap()),
        Some("brave-free"),
    );
    let out = dispatch(&registry, "web_search", json!({"query": "cats"})).await;
    assert_eq!(out["success"], json!(false), "{out}");
    assert_eq!(
        out["error"],
        json!("invalid argument: BRAVE_SEARCH_API_KEY is not set")
    );
    assert!(fake.captured().is_empty());
}

/// Serve one canned HTTP response per accepted connection on
/// `127.0.0.1:0`; returns the bound base URL and the request lines seen.
async fn serve_canned(
    body: Vec<u8>,
) -> (String, Arc<Mutex<Vec<String>>>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_task = seen.clone();
    let handle = tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let seen_conn = seen_task.clone();
            let body = body.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = socket.read(&mut buf).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).into_owned();
                if let Some(line) = request.lines().next() {
                    seen_conn.lock().unwrap().push(line.to_string());
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.write_all(&body).await;
                let _ = socket.flush().await;
            });
        }
    });
    (format!("http://127.0.0.1:{port}"), seen, handle)
}

#[tokio::test]
async fn web_search_fetches_ddg_lite_over_real_loopback_socket() {
    let (base, seen, _server) = serve_canned(LITE_HTML.as_bytes().to_vec()).await;
    let client = WebSearchClient::with_endpoints(
        Arc::new(hermes_media::ReqwestTransport::new()),
        &base,
        "https://api.search.brave.com/res/v1/web/search",
        None,
    )
    .unwrap();
    let registry = search_registry(Arc::new(client), None);
    let out = dispatch(&registry, "web_search", json!({"query": "cats and dogs"})).await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert_eq!(out["content"]["data"]["web"][1]["title"], json!("Dogs"));
    let lines = seen.lock().unwrap().clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(
        lines[0].contains("/lite?q=cats%20and%20dogs"),
        "request line was: {}",
        lines[0]
    );
}

fn vision_registry(
    llm: &LlmFakeTransport,
    model: &str,
    roots: Vec<std::path::PathBuf>,
    download: Arc<FakeHttp>,
) -> HermesToolRegistry {
    let registry = HermesToolRegistry::new();
    let mut config =
        VisionToolConfig::new(Arc::new(llm.clone()), model.to_string(), roots, download);
    config.dns_resolver = Some(Arc::new(|_host: String| {
        Box::pin(async move { Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()]) })
    }));
    registry.register_vision_analyze(config).unwrap();
    registry
}

/// Error payloads are hoisted by the registry envelope: `error`
/// sits at the top level next to `content` (which duplicates it).
fn content_failure(out: &Value) -> &str {
    out["error"].as_str().expect("error string")
}

#[tokio::test]
async fn vision_analyze_local_file_happy_path() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("cat.png"), png_bytes(8, 8)).unwrap();
    let llm = LlmFakeTransport::from_responses(vec![NormalizedResponse::text("a cat")]);
    let download = FakeHttp::new(vec![]).arc();
    let registry = vision_registry(
        &llm,
        "vision-model",
        vec![dir.path().to_path_buf()],
        download,
    );

    let out = dispatch(
        &registry,
        "vision_analyze",
        json!({"image_url": "cat.png", "question": "what animal is this?"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert_eq!(out["content"]["success"], json!(true));
    assert_eq!(out["content"]["analysis"], json!("a cat"));

    let requests = llm.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].model, "vision-model");
    assert_eq!(requests[0].temperature, Some(0.0));
    let content = &requests[0].messages[0]["content"];
    assert!(
        content[0]["text"]
            .as_str()
            .unwrap()
            .contains("what animal is this?"),
        "{content}"
    );
    assert_eq!(content[1]["type"], json!("image_url"));
    assert!(
        content[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"),
        "{content}"
    );
}

#[tokio::test]
async fn vision_analyze_downscale_reports_scale_note() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("wide.png"), png_bytes(3136, 8)).unwrap();
    let llm = LlmFakeTransport::from_responses(vec![NormalizedResponse::text("a strip")]);
    let download = FakeHttp::new(vec![]).arc();
    let registry = vision_registry(
        &llm,
        "vision-model",
        vec![dir.path().to_path_buf()],
        download,
    );

    let out = dispatch(
        &registry,
        "vision_analyze",
        json!({"image_url": "wide.png", "question": "describe"}),
    )
    .await;
    assert_eq!(out["content"]["success"], json!(true), "{out}");
    assert_eq!(
        out["content"]["scale_note"],
        json!("Image downscaled from 3136x8 to 1568x4 for vision.")
    );
    assert!(
        out["content"]["analysis"]
            .as_str()
            .unwrap()
            .starts_with("[Image downscaled from 3136x8 to 1568x4"),
        "{out}"
    );
}

#[tokio::test]
async fn vision_analyze_refuses_traversal_symlink_escape_and_missing() {
    let outer = TempDir::new().unwrap();
    // The traversal case must reach an existing file outside the allowed root.
    let inner = outer.path().join("workspace");
    std::fs::create_dir(&inner).unwrap();
    std::fs::write(outer.path().join("outside.png"), png_bytes(4, 4)).unwrap();
    std::fs::write(inner.join("inside.png"), png_bytes(4, 4)).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(outer.path().join("outside.png"), inner.join("link.png")).unwrap();

    let llm = LlmFakeTransport::new();
    let download = FakeHttp::new(vec![]).arc();
    let registry = vision_registry(&llm, "vision-model", vec![inner.clone()], download);

    let outside_abs = outer
        .path()
        .join("outside.png")
        .to_string_lossy()
        .into_owned();
    for (input, needle) in [
        ("../outside.png", "outside the allowed"),
        (outside_abs.as_str(), "outside the allowed"),
        ("missing.png", "not found"),
    ] {
        let out = dispatch(
            &registry,
            "vision_analyze",
            json!({"image_url": input, "question": "q"}),
        )
        .await;
        assert_eq!(out["success"], json!(false), "{input}: {out}");
        assert!(
            content_failure(&out).contains(needle),
            "{input}: {out} should mention {needle}"
        );
    }
    #[cfg(unix)]
    {
        let out = dispatch(
            &registry,
            "vision_analyze",
            json!({"image_url": "link.png", "question": "q"}),
        )
        .await;
        assert_eq!(out["success"], json!(false), "{out}");
        assert!(
            content_failure(&out).contains("outside the allowed"),
            "{out}"
        );
    }
    // Undecodable bytes are refused before any model call.
    std::fs::write(inner.join("junk.png"), b"not an image").unwrap();
    let out = dispatch(
        &registry,
        "vision_analyze",
        json!({"image_url": "junk.png", "question": "q"}),
    )
    .await;
    assert_eq!(out["success"], json!(false), "{out}");
    assert_eq!(llm.request_count(), 0, "refusals must not reach the model");
}

#[tokio::test]
async fn vision_analyze_url_fetch_happy_path() {
    let llm = LlmFakeTransport::from_responses(vec![NormalizedResponse::text("a dog")]);
    let download = FakeHttp::new(vec![http_response(200, png_bytes(6, 6))]).arc();
    // Empty roots: URL path must not consult the filesystem at all.
    let registry = vision_registry(&llm, "vision-model", vec![], download.clone());

    let out = dispatch(
        &registry,
        "vision_analyze",
        json!({"image_url": "https://images.example.test/dog.png", "question": "what?"}),
    )
    .await;
    assert_eq!(out["content"]["success"], json!(true), "{out}");
    assert_eq!(out["content"]["analysis"], json!("a dog"));
    let captured = download.captured();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].method, "GET");
    assert_eq!(captured[0].url, "https://images.example.test/dog.png");
    let requests = llm.requests();
    assert!(
        requests[0].messages[0]["content"][1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,")
    );
}

#[tokio::test]
async fn vision_analyze_url_ssrf_refusals_never_fetch_or_call_model() {
    let llm = LlmFakeTransport::new();
    let download = FakeHttp::new(vec![]).arc();
    let registry = vision_registry(&llm, "vision-model", vec![], download.clone());

    for (url, needle) in [
        ("https://127.0.0.1/cat.png", "IP literal"),
        ("https://10.0.0.5/cat.png", "IP literal"),
        ("https://[::1]/cat.png", "IP literal"),
        ("http://images.example.test/cat.png", "https"),
        ("https://localhost/cat.png", "loopback"),
    ] {
        let out = dispatch(
            &registry,
            "vision_analyze",
            json!({"image_url": url, "question": "q"}),
        )
        .await;
        assert_eq!(out["success"], json!(false), "{url}: {out}");
        assert!(
            content_failure(&out).contains(needle),
            "{url}: {out} should mention {needle}"
        );
    }
    assert!(
        download.captured().is_empty(),
        "refused URLs must not fetch"
    );
    assert_eq!(llm.request_count(), 0);

    // A public name resolving to a private address is refused too:
    // swap in a resolver that answers RFC1918.
    let llm2 = LlmFakeTransport::new();
    let download2 = FakeHttp::new(vec![]).arc();
    let mut config = VisionToolConfig::new(
        Arc::new(llm2.clone()),
        "vision-model".to_string(),
        vec![],
        download2.clone(),
    );
    config.dns_resolver = Some(Arc::new(|_host: String| {
        Box::pin(async move { Ok(vec!["192.168.1.9".parse::<IpAddr>().unwrap()]) })
    }));
    let registry2 = HermesToolRegistry::new();
    registry2.register_vision_analyze(config).unwrap();
    let out = dispatch(
        &registry2,
        "vision_analyze",
        json!({"image_url": "https://sneaky.example.test/cat.png", "question": "q"}),
    )
    .await;
    assert_eq!(out["success"], json!(false), "{out}");
    assert!(content_failure(&out).contains("non-public"), "{out}");
    assert!(download2.captured().is_empty());
    assert_eq!(llm2.request_count(), 0);
}

#[tokio::test]
async fn vision_analyze_without_model_is_honest_config_error() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("cat.png"), png_bytes(4, 4)).unwrap();
    let llm = LlmFakeTransport::new();
    let download = FakeHttp::new(vec![]).arc();
    let registry = vision_registry(&llm, "", vec![dir.path().to_path_buf()], download);

    let out = dispatch(
        &registry,
        "vision_analyze",
        json!({"image_url": "cat.png", "question": "q"}),
    )
    .await;
    assert_eq!(out["success"], json!(false), "{out}");
    assert!(
        content_failure(&out).contains("auxiliary.vision.model"),
        "{out}"
    );
    assert_eq!(llm.request_count(), 0);
}

#[test]
fn vision_model_resolution_mirrors_upstream_rungs() {
    let config = json!({"auxiliary": {"vision": {"model": "  aux-model  "}}});
    assert_eq!(
        resolve_vision_model(Some(&config), Some("env-model")).as_deref(),
        Some("aux-model")
    );
    // Blank configured value falls through to the env rung.
    let blank = json!({"auxiliary": {"vision": {"model": "   "}}});
    assert_eq!(
        resolve_vision_model(Some(&blank), Some("env-model")).as_deref(),
        Some("env-model")
    );
    assert_eq!(resolve_vision_model(Some(&json!({})), Some("  ")), None);
    assert_eq!(resolve_vision_model(None, None), None);
}

#[test]
fn schemas_declare_only_implemented_parameters() {
    let search = hermes_tools::web_search_spec();
    assert_eq!(search.name, "web_search");
    let props = search.parameters["properties"].as_object().unwrap();
    assert!(props.contains_key("query") && props.contains_key("limit"));
    assert_eq!(props.len(), 2);

    let vision = hermes_tools::vision_analyze_spec();
    assert_eq!(vision.name, "vision_analyze");
    let props = vision.parameters["properties"].as_object().unwrap();
    assert!(props.contains_key("image_url") && props.contains_key("question"));
    assert!(!props.contains_key("region"), "region is not implemented");
    assert_eq!(props.len(), 2);
}
