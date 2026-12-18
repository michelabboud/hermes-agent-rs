//! Fetch verified native release bundles from the published GitHub Release.
//!
//! The trust root is the authenticated GitHub Release of
//! `michelabboud/hermes-agent-rs` and the `SHA256SUMS` asset published with
//! it. [`latest_release`] reads the `releases/latest` endpoint (which GitHub
//! limits to published, non-draft, non-prerelease releases), and selects the
//! exact bundle for one target plus `SHA256SUMS`. [`fetch_bundle`] downloads
//! both and returns the archive bytes only after their SHA-256 matches the
//! single published line for that asset. The returned digest is the expected
//! hash for [`crate::managed::ManagedInstall::stage`].
//!
//! Hardening, all enforced here rather than delegated to reqwest defaults:
//! - Redirects are followed by hand (reqwest's own policy is off), at most
//!   [`MAX_REDIRECTS`] hops, HTTPS only, to [`TRUSTED_HOSTS`] only, refusing
//!   userinfo, explicit ports and fragments. No credentials, tokens or
//!   cookies are ever sent (reqwest's `cookies` feature is not compiled in).
//! - Bodies are capped twice: the advertised `Content-Length` is refused
//!   before reading, and streamed chunks are counted before being copied.
//!   A body shorter than its advertised length is refused as partial.
//! - Errors carry only the host that was being asked, the HTTP status and a
//!   fixed category: never a response body, query string or redirect target.
//!
//! There is deliberately no fallback to source tags or git refs: a missing
//! release reports [`NO_NATIVE_RELEASE`].
//!
//! The HTTP layer is the crate-private [`ReleaseHttp`] seam so the whole
//! flow is tested offline against scripted replies.

use crate::error::{InstallerError, InstallerResult};
use crate::manifest::is_sha256_hex;
use crate::native_bundle::valid_release_version;
use crate::transport::sha256_hex;
use reqwest::Url;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Native targets with published bundles, in release order.
pub const SUPPORTED_TARGETS: [&str; 4] = [
    "x86_64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
];

/// The one metadata endpoint consulted. Never source tags or git refs.
pub(crate) const RELEASE_API_URL: &str =
    "https://api.github.com/repos/michelabboud/hermes-agent-rs/releases/latest";
/// Repository path that every asset download must start at on `github.com`.
const RELEASE_DOWNLOAD_PREFIX: &str = "/michelabboud/hermes-agent-rs/releases/download/";
/// Release tags are `checkpoint/<MAJOR.MINOR.PATCH>`.
const TAG_PREFIX: &str = "checkpoint/";
/// Exact checksum asset name.
const SUMS_ASSET: &str = "SHA256SUMS";
/// Exact `User-Agent` sent on every request (GitHub's API requires one).
const USER_AGENT: &str = "hermes-agent-rs";
/// Media type GitHub documents for its REST API.
const GITHUB_API_ACCEPT: &str = "application/vnd.github+json";
const API_HOST: &str = "api.github.com";

/// The only hosts a request or redirect may reach.
pub(crate) const TRUSTED_HOSTS: [&str; 4] = [
    "github.com",
    "api.github.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
];
/// Redirect hops followed per object before refusing.
pub(crate) const MAX_REDIRECTS: usize = 5;
/// Release metadata JSON cap: 1 MiB.
pub(crate) const METADATA_CAP: u64 = 1024 * 1024;
/// `SHA256SUMS` cap: 64 KiB.
pub(crate) const SUMS_CAP: u64 = 64 * 1024;
/// Native bundle archive cap: 512 MiB.
pub(crate) const ARCHIVE_CAP: u64 = 512 * 1024 * 1024;
/// TCP + TLS connect timeout.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Wall-clock budget for one object, every redirect hop and the whole body included.
const TOTAL_TIMEOUT: Duration = Duration::from_secs(180);

/// Exact error reason when GitHub has no usable published native release.
pub const NO_NATIVE_RELEASE: &str = "no published native release";

/// The release selected for one target: what to download and verify.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseOffer {
    /// Release version, `MAJOR.MINOR.PATCH`, from tag `checkpoint/<version>`.
    pub version: String,
    /// Exact asset name `hermes-agent-rs-<version>-<target>.zip`.
    pub asset_name: String,
    /// Fixed GitHub release download route for the bundle.
    pub bundle_url: Url,
    /// Fixed GitHub release download route for `SHA256SUMS`.
    pub sums_url: Url,
}

/// The supported target triple this binary was built for.
pub fn native_target() -> InstallerResult<&'static str> {
    classify_target(
        std::env::consts::OS,
        std::env::consts::ARCH,
        build_target_env(),
    )
}

/// The `target_env` this binary was compiled with (`""` where none applies).
const fn build_target_env() -> &'static str {
    if cfg!(target_env = "gnu") {
        "gnu"
    } else if cfg!(target_env = "msvc") {
        "msvc"
    } else if cfg!(target_env = "musl") {
        "musl"
    } else {
        ""
    }
}

/// Map target OS, arch and environment to a supported triple.
pub(crate) fn classify_target(os: &str, arch: &str, env: &str) -> InstallerResult<&'static str> {
    match (os, arch, env) {
        ("linux", "x86_64", "gnu") => Ok(SUPPORTED_TARGETS[0]),
        ("macos", "aarch64", _) => Ok(SUPPORTED_TARGETS[1]),
        ("macos", "x86_64", _) => Ok(SUPPORTED_TARGETS[2]),
        ("windows", "x86_64", "msvc") => Ok(SUPPORTED_TARGETS[3]),
        _ => {
            let described = if env.is_empty() {
                format!("{arch}-{os}")
            } else {
                format!("{arch}-{os}-{env}")
            };
            Err(unsupported_target(&described))
        }
    }
}

fn unsupported_target(target: &str) -> InstallerError {
    InstallerError::InvalidPlan(format!(
        "unsupported native target {target}; supported targets: {}",
        SUPPORTED_TARGETS.join(", ")
    ))
}

fn bundle_asset_name(version: &str, target: &str) -> String {
    format!("hermes-agent-rs-{version}-{target}.zip")
}

/// Find the latest published release and select `target`'s bundle.
pub async fn latest_release(target: &str) -> InstallerResult<ReleaseOffer> {
    latest_release_with(&ReqwestHttp::new()?, target).await
}

/// Download `offer`'s bundle, verified against its published `SHA256SUMS`.
/// Returns the archive bytes and their lowercase hex SHA-256.
pub async fn fetch_bundle(offer: &ReleaseOffer) -> InstallerResult<(Vec<u8>, String)> {
    fetch_bundle_with(&ReqwestHttp::new()?, offer).await
}

// ---------------------------------------------------------------------------
// Transport seam.

/// Why one request or body read failed, as a fixed category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailureKind {
    Connect,
    Timeout,
    Body,
    InvalidRedirect,
    Request,
}

impl FailureKind {
    fn category(self) -> &'static str {
        match self {
            Self::Connect => "connect failed",
            Self::Timeout => "timed out",
            Self::Body => "body read failed",
            Self::InvalidRedirect => "invalid redirect location",
            Self::Request => "request failed",
        }
    }
}

/// One HTTP response: status, advertised length, raw `Location`, body.
pub(crate) struct ReleaseReply<B> {
    pub(crate) status: u16,
    pub(crate) content_length: Option<u64>,
    pub(crate) location: Option<String>,
    pub(crate) body: B,
}

/// A streamed response body.
pub(crate) trait ReleaseBody {
    /// Lend the next chunk to `take`, or `None` at the end of the body.
    /// Borrowing keeps the production adapter at a single copy per chunk.
    async fn next_chunk<R>(
        &mut self,
        take: impl FnOnce(&[u8]) -> R,
    ) -> Result<Option<R>, FailureKind>;
}

/// One unauthenticated GET without following redirects.
pub(crate) trait ReleaseHttp {
    type Body: ReleaseBody;
    /// GET `url`, finishing headers and body within `remaining`.
    async fn get(
        &self,
        url: &Url,
        remaining: Duration,
    ) -> Result<ReleaseReply<Self::Body>, FailureKind>;
}

/// Production seam: reqwest with redirects, cookies and referers off.
struct ReqwestHttp {
    client: reqwest::Client,
}

impl ReqwestHttp {
    fn new() -> InstallerResult<Self> {
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .redirect(reqwest::redirect::Policy::none())
            .referer(false)
            .https_only(true)
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(TOTAL_TIMEOUT)
            .build()
            .map_err(|_| refused(API_HOST, None, "http client setup failed"))?;
        Ok(Self { client })
    }
}

fn failure_kind(err: &reqwest::Error) -> FailureKind {
    if err.is_timeout() {
        FailureKind::Timeout
    } else if err.is_connect() {
        FailureKind::Connect
    } else if err.is_body() || err.is_decode() {
        FailureKind::Body
    } else {
        FailureKind::Request
    }
}

struct ReqwestBody(reqwest::Response);

impl ReleaseBody for ReqwestBody {
    async fn next_chunk<R>(
        &mut self,
        take: impl FnOnce(&[u8]) -> R,
    ) -> Result<Option<R>, FailureKind> {
        let chunk = self.0.chunk().await.map_err(|e| failure_kind(&e))?;
        Ok(chunk.map(|bytes| take(&bytes)))
    }
}

impl ReleaseHttp for ReqwestHttp {
    type Body = ReqwestBody;
    async fn get(
        &self,
        url: &Url,
        remaining: Duration,
    ) -> Result<ReleaseReply<ReqwestBody>, FailureKind> {
        let mut request = self.client.get(url.clone()).timeout(remaining);
        if url.host_str() == Some(API_HOST) {
            request = request.header(reqwest::header::ACCEPT, GITHUB_API_ACCEPT);
        }
        let response = request.send().await.map_err(|e| failure_kind(&e))?;
        let location = match response.headers().get(reqwest::header::LOCATION) {
            Some(value) => Some(
                value
                    .to_str()
                    .map_err(|_| FailureKind::InvalidRedirect)?
                    .to_owned(),
            ),
            None => None,
        };
        Ok(ReleaseReply {
            status: response.status().as_u16(),
            content_length: response.content_length(),
            location,
            body: ReqwestBody(response),
        })
    }
}

// ---------------------------------------------------------------------------
// Sanitized failures.

/// A sanitized failure: the host asked, the status if one came back, and a
/// fixed category. Nothing else from the exchange is ever included.
fn refused(host: &str, status: Option<u16>, category: &str) -> InstallerError {
    let reason = match status {
        Some(code) => format!("HTTP {code}: {category}"),
        None => category.to_owned(),
    };
    InstallerError::Transport {
        url: host.to_owned(),
        reason,
    }
}

/// Internal fetch failure, kept structured so callers can special-case 404.
struct FetchFailure {
    host: String,
    status: Option<u16>,
    category: &'static str,
}

impl From<FetchFailure> for InstallerError {
    fn from(f: FetchFailure) -> Self {
        refused(&f.host, f.status, f.category)
    }
}

fn host_of(url: &Url) -> String {
    url.host_str().unwrap_or("unknown host").to_owned()
}

// ---------------------------------------------------------------------------
// URL policy.

/// HTTPS on an allowlisted host, with no userinfo, explicit port or fragment.
fn is_trusted_url(url: &Url) -> bool {
    url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.port().is_none()
        && url.fragment().is_none()
        && url
            .host_str()
            .is_some_and(|host| TRUSTED_HOSTS.contains(&host))
}

/// The fixed release download route for `asset_name` of `version`: HTTPS
/// `github.com`, this repository, tag `checkpoint/<version>` (raw or with
/// its slash percent-encoded), the exact filename, no query.
fn is_release_asset_url(url: &Url, version: &str, asset_name: &str) -> bool {
    if !is_trusted_url(url) || url.host_str() != Some("github.com") || url.query().is_some() {
        return false;
    }
    let Some(rest) = url.path().strip_prefix(RELEASE_DOWNLOAD_PREFIX) else {
        return false;
    };
    let raw_tag = format!("checkpoint/{version}/{asset_name}");
    let encoded_tag = format!("checkpoint%2F{version}/{asset_name}");
    rest == raw_tag || rest == encoded_tag
}

// ---------------------------------------------------------------------------
// Capped, redirect-checked fetch.

fn is_redirect(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

/// GET `start`, following trusted redirects, and read at most `cap` bytes.
async fn fetch_capped<H: ReleaseHttp>(
    http: &H,
    start: Url,
    cap: u64,
) -> Result<Vec<u8>, FetchFailure> {
    let mut url = start;
    if !is_trusted_url(&url) {
        return Err(FetchFailure {
            host: host_of(&url),
            status: None,
            category: "untrusted url",
        });
    }
    let deadline = Instant::now() + TOTAL_TIMEOUT;
    let mut hops = 0usize;
    loop {
        let host = host_of(&url);
        let fail = |status: Option<u16>, category: &'static str| FetchFailure {
            host: host.clone(),
            status,
            category,
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(fail(None, FailureKind::Timeout.category()));
        }
        let mut reply = http
            .get(&url, remaining)
            .await
            .map_err(|kind| fail(None, kind.category()))?;
        let status = reply.status;

        if is_redirect(status) {
            hops += 1;
            if hops > MAX_REDIRECTS {
                return Err(fail(Some(status), "too many redirects"));
            }
            let location = reply
                .location
                .take()
                .ok_or_else(|| fail(Some(status), "redirect without location"))?;
            let next = url
                .join(&location)
                .map_err(|_| fail(Some(status), "invalid redirect location"))?;
            if !is_trusted_url(&next) {
                return Err(fail(Some(status), "untrusted redirect"));
            }
            url = next;
            continue;
        }
        if !(200..300).contains(&status) {
            return Err(fail(Some(status), "unsuccessful status"));
        }
        if reply.content_length.is_some_and(|len| len > cap) {
            return Err(fail(Some(status), "advertised length exceeds size cap"));
        }

        let initial = reply.content_length.unwrap_or(0).min(cap);
        let mut body = Vec::with_capacity(usize::try_from(initial).unwrap_or(0));
        loop {
            // Count each chunk against the cap before copying any of it.
            let appended = reply
                .body
                .next_chunk(|chunk| {
                    if body.len() as u64 + chunk.len() as u64 > cap {
                        return false;
                    }
                    body.extend_from_slice(chunk);
                    true
                })
                .await
                .map_err(|kind| fail(Some(status), kind.category()))?;
            match appended {
                Some(true) => {}
                Some(false) => return Err(fail(Some(status), "streamed body exceeds size cap")),
                None => break,
            }
        }
        if reply
            .content_length
            .is_some_and(|len| len != body.len() as u64)
        {
            return Err(fail(Some(status), "partial body"));
        }
        return Ok(body);
    }
}

// ---------------------------------------------------------------------------
// Release selection.

#[derive(serde::Deserialize)]
struct ReleaseJson {
    tag_name: String,
    draft: bool,
    prerelease: bool,
    assets: Vec<AssetJson>,
}

#[derive(serde::Deserialize)]
struct AssetJson {
    name: String,
    browser_download_url: String,
}

fn metadata_refused(category: &str) -> InstallerError {
    refused(
        API_HOST,
        None,
        &format!("release metadata refused: {category}"),
    )
}

fn no_native_release() -> InstallerError {
    refused(API_HOST, None, NO_NATIVE_RELEASE)
}

pub(crate) async fn latest_release_with<H: ReleaseHttp>(
    http: &H,
    target: &str,
) -> InstallerResult<ReleaseOffer> {
    if !SUPPORTED_TARGETS.contains(&target) {
        return Err(unsupported_target(target));
    }
    let endpoint = Url::parse(RELEASE_API_URL)
        .map_err(|_| refused(API_HOST, None, "invalid release endpoint"))?;
    let body = match fetch_capped(http, endpoint, METADATA_CAP).await {
        Ok(body) => body,
        // GitHub answers 404 when no published stable release exists.
        Err(FetchFailure {
            status: Some(404), ..
        }) => return Err(no_native_release()),
        Err(other) => return Err(other.into()),
    };
    let release: ReleaseJson =
        serde_json::from_slice(&body).map_err(|_| metadata_refused("malformed JSON"))?;
    select_offer(&release, target)
}

fn select_offer(release: &ReleaseJson, target: &str) -> InstallerResult<ReleaseOffer> {
    if release.draft {
        return Err(metadata_refused("draft release"));
    }
    if release.prerelease {
        return Err(metadata_refused("prerelease"));
    }
    let version = release
        .tag_name
        .strip_prefix(TAG_PREFIX)
        .filter(|v| valid_release_version(v))
        .ok_or_else(|| metadata_refused("tag is not checkpoint/<MAJOR.MINOR.PATCH>"))?;

    let mut seen = HashSet::new();
    if !release.assets.iter().all(|a| seen.insert(a.name.as_str())) {
        return Err(metadata_refused("duplicate asset name"));
    }
    let asset_name = bundle_asset_name(version, target);
    let find = |name: &str| release.assets.iter().find(|a| a.name == name);
    let (Some(bundle), Some(sums)) = (find(&asset_name), find(SUMS_ASSET)) else {
        return Err(no_native_release());
    };
    let checked = |asset: &AssetJson| {
        Url::parse(&asset.browser_download_url)
            .ok()
            .filter(|url| is_release_asset_url(url, version, &asset.name))
            .ok_or_else(|| metadata_refused("untrusted asset url"))
    };
    Ok(ReleaseOffer {
        version: version.to_owned(),
        bundle_url: checked(bundle)?,
        sums_url: checked(sums)?,
        asset_name,
    })
}

// ---------------------------------------------------------------------------
// Verified download.

fn offer_refused(category: &str) -> InstallerError {
    InstallerError::InvalidPlan(format!("release offer refused: {category}"))
}

/// Re-validate a caller-supplied offer: its fields are public.
fn validate_offer(offer: &ReleaseOffer) -> InstallerResult<()> {
    if !valid_release_version(&offer.version) {
        return Err(offer_refused("version is not MAJOR.MINOR.PATCH"));
    }
    if !SUPPORTED_TARGETS
        .iter()
        .any(|t| bundle_asset_name(&offer.version, t) == offer.asset_name)
    {
        return Err(offer_refused("asset is not a supported native bundle"));
    }
    if !is_release_asset_url(&offer.bundle_url, &offer.version, &offer.asset_name) {
        return Err(offer_refused(
            "bundle url is not the release download route",
        ));
    }
    if !is_release_asset_url(&offer.sums_url, &offer.version, SUMS_ASSET) {
        return Err(offer_refused(
            "SHA256SUMS url is not the release download route",
        ));
    }
    Ok(())
}

/// The single `<64 hex>  <asset_name>` line's digest, lowercased.
fn published_digest(sums: &[u8], asset_name: &str, host: &str) -> InstallerResult<String> {
    let text =
        std::str::from_utf8(sums).map_err(|_| refused(host, None, "SHA256SUMS is not UTF-8"))?;
    let mut mentions = 0usize;
    let mut digest = None;
    for line in text.lines() {
        // A line names the asset when the filename is its whole last field,
        // whatever the separator; only the two-space form is accepted.
        let Some(head) = line.strip_suffix(asset_name) else {
            continue;
        };
        if !(head.is_empty() || head.ends_with([' ', '\t', '*'])) {
            continue;
        }
        mentions += 1;
        digest = head
            .strip_suffix("  ")
            .filter(|hex| is_sha256_hex(hex))
            .map(str::to_ascii_lowercase);
    }
    match (mentions, digest) {
        (1, Some(digest)) => Ok(digest),
        (0, _) => Err(refused(host, None, "SHA256SUMS has no line for the asset")),
        (1, None) => Err(refused(
            host,
            None,
            "SHA256SUMS line for the asset is malformed",
        )),
        _ => Err(refused(
            host,
            None,
            "SHA256SUMS has more than one line for the asset",
        )),
    }
}

pub(crate) async fn fetch_bundle_with<H: ReleaseHttp>(
    http: &H,
    offer: &ReleaseOffer,
) -> InstallerResult<(Vec<u8>, String)> {
    validate_offer(offer)?;
    // Checksums first: a bad SHA256SUMS fails before the large download.
    let sums = fetch_capped(http, offer.sums_url.clone(), SUMS_CAP).await?;
    let expected = published_digest(&sums, &offer.asset_name, &host_of(&offer.sums_url))?;
    let archive = fetch_capped(http, offer.bundle_url.clone(), ARCHIVE_CAP).await?;
    let actual = sha256_hex(&archive);
    if actual != expected {
        return Err(InstallerError::HashMismatch { expected, actual });
    }
    Ok((archive, actual))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::InstallerError;
    use crate::transport::sha256_hex;
    use std::cell::RefCell;
    use std::collections::{HashMap, VecDeque};
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    /// The fakes never pend, so one poll with a no-op waker completes.
    fn block_on<F: Future>(future: F) -> F::Output {
        let mut future = pin!(future);
        let mut cx = Context::from_waker(Waker::noop());
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("fake HTTP futures never pend"),
        }
    }

    #[derive(Clone)]
    struct FakeReply {
        status: u16,
        content_length: Option<u64>,
        location: Option<String>,
        chunks: Vec<Vec<u8>>,
        chunk_failure: Option<FailureKind>,
    }

    impl FakeReply {
        fn ok(body: &[u8]) -> Self {
            Self {
                status: 200,
                content_length: Some(body.len() as u64),
                location: None,
                chunks: vec![body.to_vec()],
                chunk_failure: None,
            }
        }
        fn status(status: u16) -> Self {
            Self {
                status,
                content_length: Some(0),
                location: None,
                chunks: Vec::new(),
                chunk_failure: None,
            }
        }
        fn redirect(location: &str) -> Self {
            Self {
                location: Some(location.to_owned()),
                ..Self::status(302)
            }
        }
    }

    struct FakeBody {
        chunks: VecDeque<Vec<u8>>,
        failure: Option<FailureKind>,
    }

    impl ReleaseBody for FakeBody {
        async fn next_chunk<R>(
            &mut self,
            take: impl FnOnce(&[u8]) -> R,
        ) -> Result<Option<R>, FailureKind> {
            match self.chunks.pop_front() {
                Some(chunk) => Ok(Some(take(&chunk))),
                None => match self.failure.take() {
                    Some(kind) => Err(kind),
                    None => Ok(None),
                },
            }
        }
    }

    #[derive(Default)]
    struct FakeHttp {
        routes: RefCell<HashMap<String, VecDeque<FakeReply>>>,
        requested: RefCell<Vec<String>>,
    }

    impl FakeHttp {
        fn route(self, url: &str, reply: FakeReply) -> Self {
            self.routes
                .borrow_mut()
                .entry(url.to_owned())
                .or_default()
                .push_back(reply);
            self
        }
    }

    impl ReleaseHttp for FakeHttp {
        type Body = FakeBody;
        async fn get(
            &self,
            url: &reqwest::Url,
            remaining: Duration,
        ) -> Result<ReleaseReply<FakeBody>, FailureKind> {
            assert!(remaining > Duration::ZERO);
            self.requested.borrow_mut().push(url.to_string());
            let reply = self
                .routes
                .borrow_mut()
                .get_mut(url.as_str())
                .and_then(VecDeque::pop_front)
                .ok_or(FailureKind::Connect)?;
            Ok(ReleaseReply {
                status: reply.status,
                content_length: reply.content_length,
                location: reply.location,
                body: FakeBody {
                    chunks: reply.chunks.into(),
                    failure: reply.chunk_failure,
                },
            })
        }
    }

    const VERSION: &str = "1.4.2";
    const TARGET: &str = "x86_64-unknown-linux-gnu";
    const DL: &str =
        "https://github.com/michelabboud/hermes-agent-rs/releases/download/checkpoint/1.4.2";

    fn bundle_name(target: &str) -> String {
        format!("hermes-agent-rs-{VERSION}-{target}.zip")
    }

    fn asset(name: &str) -> serde_json::Value {
        serde_json::json!({ "name": name, "browser_download_url": format!("{DL}/{name}") })
    }

    fn release_json(
        tag: &str,
        draft: bool,
        prerelease: bool,
        assets: Vec<serde_json::Value>,
    ) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "tag_name": tag,
            "draft": draft,
            "prerelease": prerelease,
            "assets": assets,
        }))
        .expect("encode release json")
    }

    fn full_assets() -> Vec<serde_json::Value> {
        let mut assets: Vec<_> = SUPPORTED_TARGETS
            .iter()
            .map(|t| asset(&bundle_name(t)))
            .collect();
        assets.push(asset("SHA256SUMS"));
        assets.push(asset("hermes-agent-rs-source.tar.gz"));
        assets
    }

    fn offer() -> ReleaseOffer {
        let name = bundle_name(TARGET);
        ReleaseOffer {
            version: VERSION.to_owned(),
            asset_name: name.clone(),
            bundle_url: reqwest::Url::parse(&format!("{DL}/{name}")).expect("bundle url"),
            sums_url: reqwest::Url::parse(&format!("{DL}/SHA256SUMS")).expect("sums url"),
        }
    }

    fn transport_reason(err: InstallerError) -> (String, String) {
        match err {
            InstallerError::Transport { url, reason } => (url, reason),
            other => panic!("expected sanitized transport error, got {other:?}"),
        }
    }

    fn latest(http: &FakeHttp) -> InstallerResult<ReleaseOffer> {
        block_on(latest_release_with(http, TARGET))
    }

    #[test]
    fn release_selects_exact_target_and_checksum() {
        // Target classification covers every supported triple and lists them on refusal.
        assert_eq!(
            classify_target("linux", "x86_64", "gnu").expect("linux"),
            SUPPORTED_TARGETS[0]
        );
        assert_eq!(
            classify_target("macos", "aarch64", "").expect("arm mac"),
            SUPPORTED_TARGETS[1]
        );
        assert_eq!(
            classify_target("macos", "x86_64", "").expect("intel mac"),
            SUPPORTED_TARGETS[2]
        );
        assert_eq!(
            classify_target("windows", "x86_64", "msvc").expect("windows"),
            SUPPORTED_TARGETS[3]
        );
        for (os, arch, env) in [
            ("linux", "x86_64", "musl"),
            ("linux", "aarch64", "gnu"),
            ("windows", "x86_64", "gnu"),
        ] {
            let msg = classify_target(os, arch, env)
                .expect_err("unsupported")
                .to_string();
            for target in SUPPORTED_TARGETS {
                assert!(msg.contains(target), "{msg} lists {target}");
            }
        }
        // The host classification is the pure classifier applied to this build.
        match native_target() {
            Ok(target) => assert!(SUPPORTED_TARGETS.contains(&target)),
            Err(err) => assert!(err.to_string().contains(SUPPORTED_TARGETS[0]), "{err}"),
        }
        assert_eq!(
            native_target().ok(),
            classify_target(
                std::env::consts::OS,
                std::env::consts::ARCH,
                build_target_env()
            )
            .ok()
        );
        // The production futures must be Send for a multi-threaded runtime.
        fn assert_send<F: Future + Send>(_: &F) {}
        let pending = latest_release(TARGET);
        assert_send(&pending);
        drop(pending);
        let o = offer();
        let pending = fetch_bundle(&o);
        assert_send(&pending);
        drop(pending);

        // A valid release selects exactly this target's bundle plus SHA256SUMS.
        let http = FakeHttp::default().route(
            RELEASE_API_URL,
            FakeReply::ok(&release_json(
                "checkpoint/1.4.2",
                false,
                false,
                full_assets(),
            )),
        );
        let got = latest(&http).expect("offer");
        assert_eq!(got, offer());
        assert_eq!(
            got.asset_name,
            "hermes-agent-rs-1.4.2-x86_64-unknown-linux-gnu.zip"
        );
        assert_eq!(*http.requested.borrow(), vec![RELEASE_API_URL.to_owned()]);

        // Each supported target resolves to its own asset; an unsupported one is refused.
        for target in SUPPORTED_TARGETS {
            let http = FakeHttp::default().route(
                RELEASE_API_URL,
                FakeReply::ok(&release_json(
                    "checkpoint/1.4.2",
                    false,
                    false,
                    full_assets(),
                )),
            );
            let got = block_on(latest_release_with(&http, target)).expect("per-target offer");
            assert_eq!(got.asset_name, bundle_name(target));
            assert!(got.bundle_url.as_str().ends_with(&bundle_name(target)));
        }
        let http = FakeHttp::default();
        let err = block_on(latest_release_with(&http, "riscv64gc-unknown-linux-gnu"))
            .expect_err("unsupported");
        assert!(err.to_string().contains("x86_64-pc-windows-msvc"));
        assert!(
            http.requested.borrow().is_empty(),
            "unsupported target never hits the network"
        );

        // A near-miss name (prefix match / other version) is not the asset.
        let assets = vec![
            asset("hermes-agent-rs-1.4.2-x86_64-unknown-linux-gnu.zip.sig"),
            asset("hermes-agent-rs-1.4.1-x86_64-unknown-linux-gnu.zip"),
            asset("SHA256SUMS"),
        ];
        let http = FakeHttp::default().route(
            RELEASE_API_URL,
            FakeReply::ok(&release_json("checkpoint/1.4.2", false, false, assets)),
        );
        let (host, reason) = transport_reason(latest(&http).expect_err("no exact asset"));
        assert_eq!(host, "api.github.com");
        assert_eq!(reason, NO_NATIVE_RELEASE);

        // GitHub 404 on /releases/latest: exactly the no-release message, no fallback queries.
        let http = FakeHttp::default().route(RELEASE_API_URL, FakeReply::status(404));
        let (_, reason) = transport_reason(latest(&http).expect_err("404"));
        assert_eq!(reason, NO_NATIVE_RELEASE);
        assert_eq!(
            http.requested.borrow().len(),
            1,
            "never queries tags as a fallback"
        );

        // The checksum line for the exact asset is selected among others.
        let archive = b"PK\x03\x04 pretend bundle bytes".to_vec();
        let digest = sha256_hex(&archive);
        let sums = format!(
            "{}  {}\n{digest}  {}\n{}  SHA256SUMS.sig\n",
            "a".repeat(64),
            bundle_name("aarch64-apple-darwin"),
            bundle_name(TARGET),
            "b".repeat(64),
        );
        let o = offer();
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::ok(&archive));
        let (bytes, got_digest) = block_on(fetch_bundle_with(&http, &o)).expect("verified bundle");
        assert_eq!(bytes, archive);
        assert_eq!(got_digest, digest);
        assert_eq!(
            *http.requested.borrow(),
            vec![o.sums_url.to_string(), o.bundle_url.to_string()],
            "sums are fetched before the archive"
        );
    }

    #[test]
    fn release_rejects_duplicate_asset_and_untrusted_url() {
        let refused = |body: Vec<u8>| {
            let http = FakeHttp::default().route(RELEASE_API_URL, FakeReply::ok(&body));
            transport_reason(latest(&http).expect_err("refused")).1
        };

        // Duplicate asset names, including duplicates of the checksum file.
        let mut assets = full_assets();
        assets.push(asset(&bundle_name(TARGET)));
        assert!(
            refused(release_json("checkpoint/1.4.2", false, false, assets))
                .contains("duplicate asset")
        );
        let mut assets = full_assets();
        assets.push(asset("SHA256SUMS"));
        assert!(
            refused(release_json("checkpoint/1.4.2", false, false, assets))
                .contains("duplicate asset")
        );

        // Draft, prerelease and tag mismatch.
        assert!(
            refused(release_json("checkpoint/1.4.2", true, false, full_assets())).contains("draft")
        );
        assert!(
            refused(release_json("checkpoint/1.4.2", false, true, full_assets()))
                .contains("prerelease")
        );
        for tag in [
            "v1.4.2",
            "checkpoint/1.4",
            "checkpoint/01.4.2",
            "checkpoint/1.4.2-rc1",
            "1.4.2",
        ] {
            assert!(
                refused(release_json(tag, false, false, full_assets())).contains("tag"),
                "{tag}"
            );
        }
        // Tag names a version, but the assets carry another one.
        assert_eq!(
            refused(release_json(
                "checkpoint/1.4.3",
                false,
                false,
                full_assets()
            )),
            NO_NATIVE_RELEASE
        );
        // Missing SHA256SUMS.
        let assets: Vec<_> = SUPPORTED_TARGETS
            .iter()
            .map(|t| asset(&bundle_name(t)))
            .collect();
        assert_eq!(
            refused(release_json("checkpoint/1.4.2", false, false, assets)),
            NO_NATIVE_RELEASE
        );
        // Malformed JSON never echoes content.
        let reason = refused(b"{\"tag_name\": \"secret-ish\"".to_vec());
        assert!(
            reason.contains("malformed") && !reason.contains("secret-ish"),
            "{reason}"
        );

        // Asset URLs must be the fixed GitHub release route with the exact filename.
        let name = bundle_name(TARGET);
        for url in [
            format!(
                "http://github.com/michelabboud/hermes-agent-rs/releases/download/checkpoint/1.4.2/{name}"
            ),
            format!(
                "https://evil.example/michelabboud/hermes-agent-rs/releases/download/checkpoint/1.4.2/{name}"
            ),
            format!(
                "https://github.com/someone/hermes-agent-rs/releases/download/checkpoint/1.4.2/{name}"
            ),
            format!("{DL}/other.zip"),
            format!("{DL}/{name}?x=1"),
            format!("{DL}/{name}#frag"),
            format!(
                "https://user@github.com/michelabboud/hermes-agent-rs/releases/download/checkpoint/1.4.2/{name}"
            ),
            format!(
                "https://github.com:8443/michelabboud/hermes-agent-rs/releases/download/checkpoint/1.4.2/{name}"
            ),
        ] {
            let mut assets = full_assets();
            for a in assets.iter_mut() {
                if a["name"] == name.as_str() {
                    a["browser_download_url"] = serde_json::Value::String(url.clone());
                }
            }
            let reason = refused(release_json("checkpoint/1.4.2", false, false, assets));
            assert!(reason.contains("untrusted asset url"), "{url}: {reason}");
            assert!(
                !reason.contains("evil") && !reason.contains("x=1"),
                "sanitized: {reason}"
            );
        }

        // Redirect chains: trusted hosts are followed, everything else refused.
        let o = offer();
        let archive = b"bundle".to_vec();
        let sums = format!("{}  {}\n", sha256_hex(&archive), o.asset_name);
        let cdn = "https://release-assets.githubusercontent.com/github-production-release-asset/1?sig=SECRET";
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::redirect(cdn))
            .route(cdn, FakeReply::ok(&archive));
        let (bytes, _) = block_on(fetch_bundle_with(&http, &o)).expect("trusted redirect followed");
        assert_eq!(bytes, archive);

        for (target, why) in [
            ("http://objects.githubusercontent.com/a", "plain http"),
            ("https://evil.example/a?token=SECRET", "untrusted host"),
            (
                "https://user:pw@objects.githubusercontent.com/a",
                "userinfo",
            ),
            (
                "https://objects.githubusercontent.com:8443/a",
                "explicit port",
            ),
            ("https://objects.githubusercontent.com/a#frag", "fragment"),
            (
                "https://objects.githubusercontent.com.evil.example/a",
                "suffix host",
            ),
            ("https://127.0.0.1/a", "ip host"),
        ] {
            let http = FakeHttp::default()
                .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
                .route(o.bundle_url.as_str(), FakeReply::redirect(target));
            let (host, reason) =
                transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err(why));
            assert_eq!(host, "github.com", "{why}: error names the source host");
            assert!(reason.contains("untrusted redirect"), "{why}: {reason}");
            assert!(reason.contains("302"), "{why}: status reported");
            for leak in ["evil", "SECRET", "pw", "8443", "frag", "127.0.0.1", "/a"] {
                assert!(
                    !reason.contains(leak),
                    "{why}: redirect target leaked: {reason}"
                );
            }
            assert_eq!(
                http.requested.borrow().len(),
                2,
                "{why}: untrusted target never requested"
            );
        }

        // Relative redirects resolve on the same trusted host; at most five hops.
        let hop = |n: usize| format!("https://objects.githubusercontent.com/hop{n}");
        let mut http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::redirect(&hop(1)));
        for n in 1..=5 {
            http = http.route(&hop(n), FakeReply::redirect(&format!("/hop{}", n + 1)));
        }
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("six hops"));
        assert!(reason.contains("too many redirects"), "{reason}");
        let mut http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::redirect(&hop(1)));
        for n in 1..=4 {
            http = http.route(&hop(n), FakeReply::redirect(&format!("/hop{}", n + 1)));
        }
        http = http.route(&hop(5), FakeReply::ok(&archive));
        block_on(fetch_bundle_with(&http, &o)).expect("five hops allowed");

        // A redirect without a Location is refused.
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::status(302));
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("no location"));
        assert!(reason.contains("redirect"), "{reason}");

        // A caller-built offer pointing off the release route is refused before any request.
        let mut bad = offer();
        bad.bundle_url =
            reqwest::Url::parse("https://objects.githubusercontent.com/x.zip").expect("url");
        let http = FakeHttp::default();
        assert!(block_on(fetch_bundle_with(&http, &bad)).is_err());
        assert!(http.requested.borrow().is_empty());
        let mut bad = offer();
        bad.asset_name = "hermes-agent-rs-1.4.2-riscv64gc-unknown-linux-gnu.zip".to_owned();
        assert!(block_on(fetch_bundle_with(&FakeHttp::default(), &bad)).is_err());
    }

    #[test]
    fn release_rejects_oversized_and_partial_body() {
        let o = offer();
        let archive = b"archive-bytes".to_vec();
        let good_sums = format!("{}  {}\n", sha256_hex(&archive), o.asset_name);

        // Metadata > 1 MiB, by advertised length and by streamed chunks.
        let mut big = FakeReply::status(200);
        big.content_length = Some(METADATA_CAP + 1);
        let http = FakeHttp::default().route(RELEASE_API_URL, big);
        let (_, reason) = transport_reason(latest(&http).expect_err("advertised"));
        assert!(reason.contains("exceeds size cap"), "{reason}");
        let mut big = FakeReply::status(200);
        big.content_length = None;
        big.chunks = vec![
            vec![b' '; (METADATA_CAP / 2) as usize],
            vec![b' '; (METADATA_CAP / 2) as usize + 1],
        ];
        let http = FakeHttp::default().route(RELEASE_API_URL, big);
        let (_, reason) = transport_reason(latest(&http).expect_err("streamed"));
        assert!(reason.contains("exceeds size cap"), "{reason}");

        // SHA256SUMS > 64 KiB, both ways.
        let mut big = FakeReply::status(200);
        big.content_length = Some(SUMS_CAP + 1);
        let http = FakeHttp::default().route(o.sums_url.as_str(), big);
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("sums advertised"));
        assert!(reason.contains("exceeds size cap"), "{reason}");
        let mut big = FakeReply::status(200);
        big.content_length = None;
        big.chunks = vec![vec![b'\n'; SUMS_CAP as usize], vec![b'\n']];
        let http = FakeHttp::default().route(o.sums_url.as_str(), big);
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("sums streamed"));
        assert!(reason.contains("exceeds size cap"), "{reason}");

        // Archive > 512 MiB: advertised length refused without reading; streamed chunk
        // refused before it is copied (zeroed allocation, pages never touched).
        let mut big = FakeReply::status(200);
        big.content_length = Some(ARCHIVE_CAP + 1);
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(good_sums.as_bytes()))
            .route(o.bundle_url.as_str(), big);
        let (host, reason) = transport_reason(
            block_on(fetch_bundle_with(&http, &o)).expect_err("archive advertised"),
        );
        assert_eq!(host, "github.com");
        assert!(reason.contains("exceeds size cap"), "{reason}");
        let mut big = FakeReply::status(200);
        big.content_length = None;
        big.chunks = vec![vec![0u8; 1], vec![0u8; ARCHIVE_CAP as usize]];
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(good_sums.as_bytes()))
            .route(o.bundle_url.as_str(), big);
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("archive streamed"));
        assert!(reason.contains("exceeds size cap"), "{reason}");

        // Short body against the advertised length, and a mid-stream body failure.
        let mut short = FakeReply::ok(&archive);
        short.content_length = Some(archive.len() as u64 + 10);
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(good_sums.as_bytes()))
            .route(o.bundle_url.as_str(), short);
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("short"));
        assert!(reason.contains("partial body"), "{reason}");
        let mut broken = FakeReply::ok(&archive[..4]);
        broken.content_length = None;
        broken.chunk_failure = Some(FailureKind::Body);
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(good_sums.as_bytes()))
            .route(o.bundle_url.as_str(), broken);
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("body failure"));
        assert!(reason.contains("body read failed"), "{reason}");

        // Unsuccessful statuses are refused with host + status, never the body.
        let mut denied = FakeReply::ok(b"rate limited: token=SECRET");
        denied.status = 403;
        let http = FakeHttp::default().route(RELEASE_API_URL, denied);
        let (host, reason) = transport_reason(latest(&http).expect_err("403"));
        assert_eq!(host, "api.github.com");
        assert!(
            reason.contains("403") && !reason.contains("SECRET"),
            "{reason}"
        );
        let http = FakeHttp::default().route(o.sums_url.as_str(), FakeReply::status(500));
        let (_, reason) =
            transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err("500"));
        assert!(reason.contains("500"), "{reason}");

        // SHA256SUMS must carry exactly one well-formed line for the asset.
        let digest = sha256_hex(&archive);
        for (sums, why) in [
            (String::new(), "empty"),
            (format!("{}  other.zip\n", digest), "no matching line"),
            (
                format!("{digest}  {0}\n{digest}  {0}\n", o.asset_name),
                "two matching lines",
            ),
            (format!("{digest} {}\n", o.asset_name), "one space"),
            (format!("{digest} *{}\n", o.asset_name), "binary marker"),
            (
                format!("{}  {}\n", &digest[..63], o.asset_name),
                "short digest",
            ),
            (
                format!("{}g  {}\n", &digest[..63], o.asset_name),
                "non-hex digest",
            ),
        ] {
            let http = FakeHttp::default()
                .route(o.sums_url.as_str(), FakeReply::ok(sums.as_bytes()))
                .route(o.bundle_url.as_str(), FakeReply::ok(&archive));
            let (_, reason) =
                transport_reason(block_on(fetch_bundle_with(&http, &o)).expect_err(why));
            assert!(reason.contains("SHA256SUMS"), "{why}: {reason}");
            assert_eq!(
                http.requested.borrow().len(),
                1,
                "{why}: archive not downloaded"
            );
        }

        // Checksum mismatch.
        let wrong = format!("{}  {}\n", "0".repeat(64), o.asset_name);
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(wrong.as_bytes()))
            .route(o.bundle_url.as_str(), FakeReply::ok(&archive));
        match block_on(fetch_bundle_with(&http, &o)).expect_err("mismatch") {
            InstallerError::HashMismatch { expected, actual } => {
                assert_eq!(expected, "0".repeat(64));
                assert_eq!(actual, digest);
            }
            other => panic!("expected hash mismatch, got {other:?}"),
        }

        // Success: bytes hash to the SHA256SUMS line (uppercase hex and CRLF accepted).
        let upper = format!("{}  {}\r\n", digest.to_uppercase(), o.asset_name);
        let mut chunked = FakeReply::ok(&archive);
        chunked.chunks = archive.chunks(3).map(<[u8]>::to_vec).collect();
        let http = FakeHttp::default()
            .route(o.sums_url.as_str(), FakeReply::ok(upper.as_bytes()))
            .route(o.bundle_url.as_str(), chunked);
        let (bytes, got) = block_on(fetch_bundle_with(&http, &o)).expect("verified");
        assert_eq!(sha256_hex(&bytes), digest);
        assert_eq!(got, digest);
        assert_eq!(bytes, archive);
    }
}
