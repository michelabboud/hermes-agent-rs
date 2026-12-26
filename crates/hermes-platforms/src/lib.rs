//! Hermes Wave 3 remaining platform adapters (W3-E2).
//!
//! Seventeen adapters implementing the frozen F3a
//! [`hermes_gateway::PlatformAdapter`] contract exactly — Signal,
//! email, SMS (Twilio), Teams, LINE, Mattermost, IRC, Buzz,
//! BlueBubbles ("blue"), Photon, SimpleX, ntfy, Raft, A2A,
//! WhatsApp Cloud (Meta Graph API), Google Chat, and the WhatsApp
//! Baileys bridge client. Every
//! adapter works over an injected transport seam (HTTP via
//! [`transport::HttpTransport`], SMTP via [`email::SmtpTransport`],
//! IRC lines via [`irc::IrcLineTransport`], the buzz CLI via
//! [`buzz::BuzzCliTransport`], the SimpleX daemon via
//! [`simplex::SimplexTransport`]); tests inject fakes and never touch
//! the network. Request builders and inbound parsers mirror the
//! Python sidecar/provider contracts (see
//! `~/projects/hermes-agent/plugins/platforms/*` upstream and
//! `docs/slices/09`, `28` in this repo).
//!
//! Hard constraints honoured here: no database file is opened by this
//! crate at all (persistence belongs to `hermes-contracts` owners),
//! and no port number is hardcoded — listen/connect ports arrive via
//! config/environment (`PORT_*` are reserved for the daemon bins;
//! sidecar base URLs come from per-platform env vars such as
//! `SIGNAL_SIDECAR_URL`, `PHOTON_SIDECAR_URL`, `MATTERMOST_URL`).
//!
//! External processes stay external with their HTTP/CLI contracts
//! unchanged: signal-cli REST, the spectrum-ts Photon sidecar, the
//! SimpleX daemon, the `buzz` CLI binary, and WhatsApp's Baileys JS
//! bridge (operator-run; [`whatsapp`] is its HTTP client only).

pub mod a2a;
pub mod bluebubbles;
pub mod buzz;
pub mod common;
pub mod email;
pub mod google_chat;
pub mod irc;
pub mod line;
pub mod mattermost;
pub mod ntfy;
pub mod photon;
pub mod raft;
pub mod signal;
pub mod simplex;
pub mod sms;
pub mod teams;
pub mod transport;
pub mod whatsapp;
pub mod whatsapp_cloud;

/// Registration descriptor for one Wave 11.3 platform. The daemon
/// boot wiring is owned by the integration stage: it constructs the
/// adapter from the named constructor with a production
/// [`transport::ReqwestTransport`] and a config resolved from profile
/// secrets, then registers it in the gateway `AdapterRegistry`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatformRegistration {
    /// Stable platform id accepted by the gateway registry.
    pub platform: &'static str,
    /// Config fields the integration stage must supply (secrets
    /// included) before the adapter can operate.
    pub required_config_fields: &'static [&'static str],
    /// Named refusal still in force for part of the upstream surface,
    /// if any. `None` means fully real once configured.
    pub named_refusal: Option<&'static str>,
}

/// The three Wave 11.3 (B6-5) platforms, for integration-stage wiring:
/// `WhatsAppCloudAdapter::new(transport, WhatsAppCloudConfig{…})`,
/// `GoogleChatAdapter::new(transport, GoogleChatConfig{…})`, and
/// `WhatsAppAdapter::new(transport, WhatsAppConfig{…})`.
pub fn pending_platform_registrations() -> [PlatformRegistration; 3] {
    [
        PlatformRegistration {
            platform: whatsapp_cloud::PLATFORM,
            required_config_fields: &["phone_number_id", "access_token"],
            named_refusal: Some(
                "interactive button taps surface as text (no F3a resolver seam); \
                 inbound media binaries are not downloaded to cache",
            ),
        },
        PlatformRegistration {
            platform: google_chat::PLATFORM,
            required_config_fields: &["access_token"],
            named_refusal: Some(google_chat::SA_TOKEN_REFUSAL),
        },
        PlatformRegistration {
            platform: whatsapp::PLATFORM,
            required_config_fields: &["bridge_url or bridge_port", "bridge_token"],
            named_refusal: Some(whatsapp::BRIDGE_PROVISIONING_REFUSAL),
        },
    ]
}

pub use hermes_gateway::{
    AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Every adapter is object-safe and reports its stable platform id.
    #[test]
    fn all_adapters_implement_frozen_contract() {
        use std::sync::Arc;
        let http: Arc<dyn transport::HttpTransport> =
            Arc::new(transport::FakeTransport::with_handler(|_| {
                transport::HttpResponse::text(200, "{}")
            }));
        let adapters: Vec<Box<dyn PlatformAdapter>> = vec![
            Box::new(signal::SignalAdapter::new(
                http.clone(),
                signal::SignalConfig {
                    base_url: Some("http://sidecar.test".to_owned()),
                    account: Some("+15550001111".to_owned()),
                },
            )),
            Box::new(sms::SmsAdapter::new(
                http.clone(),
                sms::SmsConfig {
                    account_sid: Some("AC".to_owned()),
                    auth_token: Some("tok".to_owned()),
                    from_number: Some("+15550001111".to_owned()),
                    api_base: None,
                    webhook_url: None,
                },
            )),
            Box::new(teams::TeamsAdapter::new(
                http.clone(),
                teams::TeamsConfig::default(),
            )),
            Box::new(line::LineAdapter::new(
                http.clone(),
                line::LineConfig {
                    channel_access_token: Some("tok".to_owned()),
                    channel_secret: None,
                    api_base: Some("http://line.test".to_owned()),
                    bot_user_id: None,
                },
            )),
            Box::new(mattermost::MattermostAdapter::new(
                http.clone(),
                mattermost::MattermostConfig {
                    base_url: Some("https://mm.test".to_owned()),
                    token: Some("tok".to_owned()),
                    thread_mode: false,
                },
            )),
            Box::new(bluebubbles::BlueBubblesAdapter::new(
                http.clone(),
                bluebubbles::BlueBubblesConfig {
                    server_url: Some("http://bb.test".to_owned()),
                    password: Some("pw".to_owned()),
                    private_api_enabled: false,
                },
            )),
            Box::new(photon::PhotonAdapter::new(
                http.clone(),
                photon::PhotonConfig {
                    sidecar_url: Some("http://sidecar.test".to_owned()),
                    sidecar_token: Some("tok".to_owned()),
                    markdown: true,
                },
            )),
            Box::new(ntfy::NtfyAdapter::new(
                http.clone(),
                ntfy::NtfyConfig {
                    server: Some("https://ntfy.test".to_owned()),
                    topic: Some("topic".to_owned()),
                    publish_topic: None,
                    token: None,
                    markdown: false,
                },
            )),
            Box::new(email::EmailAdapter::new(
                Arc::new(email::FakeSmtpTransport::new()),
                email::EmailConfig {
                    address: Some("hermes@example.test".to_owned()),
                    smtp_host: None,
                    smtp_port: None,
                    default_subject: None,
                },
            )),
            Box::new(irc::IrcAdapter::new(
                Arc::new(irc::FakeIrcTransport::new(vec![])),
                irc::IrcConfig::default(),
            )),
            Box::new(buzz::BuzzAdapter::new(
                Arc::new(buzz::FakeBuzzTransport::new(buzz::CliOutput {
                    code: 0,
                    stdout: r#"{"accepted":true,"event_id":"e1"}"#.to_owned(),
                    stderr: String::new(),
                })),
                buzz::BuzzConfig::default(),
            )),
            Box::new(simplex::SimplexAdapter::new(
                Arc::new(simplex::FakeSimplexTransport::new(serde_json::Value::Null)),
                simplex::SimplexConfig::default(),
            )),
            Box::new(raft::RaftAdapter::new(raft::RaftConfig::default())),
            Box::new(a2a::A2aAdapter::new(a2a::A2aConfig::default())),
            Box::new(whatsapp_cloud::WhatsAppCloudAdapter::new(
                http.clone(),
                whatsapp_cloud::WhatsAppCloudConfig {
                    phone_number_id: Some("1234567890".to_owned()),
                    access_token: Some("tok".to_owned()),
                    app_id: None,
                    app_secret: Some("secret".to_owned()),
                    waba_id: None,
                    verify_token: None,
                    api_base: None,
                    api_version: None,
                },
            )),
            Box::new(google_chat::GoogleChatAdapter::new(
                http.clone(),
                google_chat::GoogleChatConfig {
                    access_token: Some("tok".to_owned()),
                    ..Default::default()
                },
            )),
            Box::new(whatsapp::WhatsAppAdapter::new(
                http.clone(),
                whatsapp::WhatsAppConfig {
                    bridge_url: Some("http://127.0.0.1:3000".to_owned()),
                    bridge_port: None,
                    bridge_token: Some("tok".to_owned()),
                },
            )),
        ];
        let ids: Vec<&str> = adapters.iter().map(|a| a.platform()).collect();
        assert_eq!(
            ids,
            vec![
                "signal",
                "sms",
                "teams",
                "line",
                "mattermost",
                "bluebubbles",
                "photon",
                "ntfy",
                "email",
                "irc",
                "buzz",
                "simplex",
                "raft",
                "a2a",
                "whatsapp_cloud",
                "google_chat",
                "whatsapp"
            ]
        );
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "platform ids must be unique");
    }
}
