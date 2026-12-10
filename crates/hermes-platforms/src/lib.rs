//! Hermes Wave 3 remaining platform adapters (W3-E2).
//!
//! Fourteen adapters implementing the frozen F3a
//! [`hermes_gateway::PlatformAdapter`] contract exactly — Signal,
//! email, SMS (Twilio), Teams, LINE, Mattermost, IRC, Buzz,
//! BlueBubbles ("blue"), Photon, SimpleX, ntfy, Raft, and A2A. Every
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
//! SimpleX daemon, and the `buzz` CLI binary. WhatsApp's Baileys JS
//! sidecar belongs to the messaging wave, not this crate.

pub mod a2a;
pub mod bluebubbles;
pub mod buzz;
pub mod common;
pub mod email;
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
                "a2a"
            ]
        );
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "platform ids must be unique");
    }
}
