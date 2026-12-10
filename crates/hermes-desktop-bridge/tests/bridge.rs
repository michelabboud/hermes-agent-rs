//! End-to-end and matrix tests for hermes-desktop-bridge.

use std::sync::Arc;

use hermes_desktop_bridge::{
    AcceptAny, BridgeError, BridgeRouter, ChannelKind, ChannelName, ChannelRegistry, Clock,
    Envelope, FakeClock, HandlerError, HeartbeatTracker, LivenessState, MutationGuard,
    PayloadValidator, RequireFields, RequireNoPayload, RequireObject, TicketError, TicketIssuer,
    TicketVerifier, ValidationError, handler_fn, validator_fn,
};
use serde_json::{Value, json};

const KEY: &[u8] = b"0123456789abcdef0123456789abcdef";

fn fake_arc(start: i64) -> Arc<FakeClock> {
    Arc::new(FakeClock::new(start))
}

fn issuer(clock: &Arc<FakeClock>) -> TicketIssuer<Arc<FakeClock>> {
    TicketIssuer::new(KEY.to_vec(), clock.clone()).expect("key")
}

fn verifier(clock: &Arc<FakeClock>) -> TicketVerifier<Arc<FakeClock>> {
    TicketVerifier::new(KEY.to_vec(), clock.clone()).expect("key")
}

// ---- tickets -----------------------------------------------------------

#[test]
fn ticket_round_trip_and_scopes() {
    let clock = fake_arc(1_000);
    let token = issuer(&clock)
        .issue("desktop-main", &["read", "write"], 30, "jti-1")
        .expect("issue");
    let claims = verifier(&clock).verify(&token).expect("verify");
    assert_eq!(claims.subject, "desktop-main");
    assert_eq!(claims.issued_at, 1_000);
    assert_eq!(claims.expires_at, 1_030);
    assert!(claims.has_scope("read"));
    assert!(matches!(
        TicketVerifier::<Arc<FakeClock>>::require_scope(&claims, "admin"),
        Err(TicketError::MissingScope { .. })
    ));
}

#[test]
fn ticket_tamper_rejected() {
    let clock = fake_arc(1_000);
    let token = issuer(&clock)
        .issue("desktop-main", &["read"], 30, "jti-1")
        .expect("issue");
    let v = verifier(&clock);
    // Flip a payload character.
    let mut chars: Vec<char> = token.chars().collect();
    chars[0] = if chars[0] == 'A' { 'B' } else { 'A' };
    let tampered: String = chars.into_iter().collect();
    assert!(
        matches!(v.verify(&tampered), Err(TicketError::BadSignature)),
        "payload tamper must fail signature, got {:?}",
        v.verify(&tampered)
    );
    // Flip a signature character.
    let dot = token.rfind('.').expect("dot");
    let mut chars: Vec<char> = token.chars().collect();
    let last = chars.len() - 1;
    chars[last] = if chars[last] == 'A' { 'B' } else { 'A' };
    let _ = dot;
    let tampered: String = chars.into_iter().collect();
    assert!(matches!(
        v.verify(&tampered),
        Err(TicketError::BadSignature)
    ));
    // Wrong key.
    let other = TicketVerifier::new(b"wrong-key-wrong-key-wrong-key-1".to_vec(), clock.clone())
        .expect("key");
    assert!(matches!(
        other.verify(&token),
        Err(TicketError::BadSignature)
    ));
}

#[test]
fn ticket_expiry_and_not_yet_valid() {
    let clock = fake_arc(1_000);
    let token = issuer(&clock)
        .issue("s", &["read"], 30, "jti-exp")
        .expect("issue");
    let v = verifier(&clock);
    clock.set(1_029);
    assert!(v.verify(&token).is_ok());
    clock.set(1_030);
    assert!(
        matches!(v.verify(&token), Err(TicketError::Expired { .. })),
        "at expires_at the ticket is expired"
    );
    clock.set(9_999);
    assert!(matches!(v.verify(&token), Err(TicketError::Expired { .. })));

    // Issued in the future relative to the verifier clock.
    clock.set(4_000);
    let clock2 = fake_arc(5_000);
    let future = issuer(&clock2)
        .issue("s", &["read"], 30, "jti-future")
        .expect("issue");
    let v2 = verifier(&clock);
    assert!(
        matches!(v2.verify(&future), Err(TicketError::NotYetValid { .. })),
        "got {:?}",
        v2.verify(&future)
    );
    // Leeway of 5s does not rescue a ticket issued 4000s ahead.
    let leeway = TicketVerifier::with_leeway(KEY.to_vec(), clock.clone(), 5).expect("key");
    assert!(matches!(
        leeway.verify(&future),
        Err(TicketError::NotYetValid { .. })
    ));
}

#[test]
fn ticket_replay_accept_then_reject_and_eviction() {
    let clock = fake_arc(1_000);
    let token = issuer(&clock)
        .issue("s", &["read"], 30, "jti-replay")
        .expect("issue");
    let v = verifier(&clock);
    assert!(v.verify_with_replay(&token).is_ok(), "first use accepted");
    assert!(
        matches!(
            v.verify_with_replay(&token),
            Err(TicketError::Replay { .. })
        ),
        "second use rejected"
    );
    // Plain verify does not consume.
    let token2 = issuer(&clock)
        .issue("s", &["read"], 30, "jti-plain")
        .expect("issue");
    assert!(v.verify(&token2).is_ok());
    assert!(v.verify_with_replay(&token2).is_ok());

    // After expiry the guard evicts; a fresh ticket with a new jti works.
    clock.set(2_000);
    let guard = v.replay_guard();
    assert_eq!(guard.evict_expired(2_000), 2);
    assert_eq!(guard.seen_count(), 0);
    let token3 = issuer(&clock)
        .issue("s", &["read"], 30, "jti-replay")
        .expect("issue");
    assert!(v.verify_with_replay(&token3).is_ok());
}

#[test]
fn ticket_malformed_never_panics() {
    let clock = fake_arc(1_000);
    let v = verifier(&clock);
    for bad in [
        "",
        ".",
        "abc",
        "abc.",
        ".def",
        "a.b.c",
        "!!!.@@@",
        "aGVsbG8.aGVsbG8",
        "####.####",
    ] {
        assert!(
            v.verify(bad).is_err(),
            "malformed ticket {bad:?} must error, not panic"
        );
    }
    // Empty key rejected at construction.
    assert!(matches!(
        TicketIssuer::<Arc<FakeClock>>::new(vec![], clock.clone()),
        Err(TicketError::EmptyKey)
    ));
    // Invalid claims rejected at issue.
    assert!(issuer(&clock).issue("", &["read"], 30, "j").is_err());
    assert!(issuer(&clock).issue("s", &["read"], 0, "j").is_err());
    assert!(issuer(&clock).issue("s", &[""], 30, "j").is_err());
}

// ---- channel names & registry ------------------------------------------

#[test]
fn channel_name_validation_matrix() {
    for ok in [
        "hermes:connection",
        "hermes:window:openSession",
        "hermes:ui-preferences:write",
        "hermes:pet-overlay:set-bounds",
        "a:b",
    ] {
        assert!(ChannelName::new(ok).is_ok(), "expected ok: {ok}");
    }
    for bad in [
        "",
        "hermes",
        ":hermes:connection",
        "hermes:connection:",
        "hermes::connection",
        "hermes:ui preferences",
        "hermes:ui/preferences",
        "hermes:connection\n",
        ".hermes:connection",
        "hermes:connection.",
    ] {
        assert!(ChannelName::new(bad).is_err(), "expected err: {bad:?}");
    }
    let long = format!("hermes:{}", "a".repeat(200));
    assert!(ChannelName::new(&long).is_err());
}

#[test]
fn registry_rejects_duplicates() {
    let mut registry = ChannelRegistry::new();
    registry
        .register_named(
            "hermes:test:read",
            ChannelKind::ReadOnly,
            Box::new(AcceptAny),
            handler_fn(false, |_| Ok(Value::Null)),
        )
        .expect("first registration");
    let dup = registry.register_named(
        "hermes:test:read",
        ChannelKind::ReadOnly,
        Box::new(AcceptAny),
        handler_fn(false, |_| Ok(Value::Null)),
    );
    assert!(dup.is_err(), "duplicate registration must be rejected");
    assert_eq!(registry.len(), 1);
    assert!(registry.contains("hermes:test:read"));
    assert!(!registry.contains("hermes:test:missing"));
    assert!(!registry.contains("not a channel"));
    // Invalid name surfaces the typed name error.
    assert!(
        registry
            .register_named(
                "no-namespace",
                ChannelKind::ReadOnly,
                Box::new(AcceptAny),
                handler_fn(false, |_| Ok(Value::Null)),
            )
            .is_err()
    );
}

// ---- validators ---------------------------------------------------------

#[test]
fn validator_accept_reject_matrix() {
    assert!(AcceptAny.validate(&json!(null)).is_ok());
    assert!(AcceptAny.validate(&json!([1, 2])).is_ok());

    assert!(RequireObject.validate(&json!({"a": 1})).is_ok());
    assert!(RequireObject.validate(&json!([1])).is_err());
    assert!(RequireObject.validate(&json!(null)).is_err());
    assert!(RequireObject.validate(&json!("x")).is_err());

    assert!(RequireNoPayload.validate(&json!(null)).is_ok());
    assert!(RequireNoPayload.validate(&json!({})).is_ok());
    assert!(RequireNoPayload.validate(&json!({"a": 1})).is_err());
    assert!(RequireNoPayload.validate(&json!(0)).is_err());

    let required = RequireFields::try_new(&["profile", "opts"]).expect("fields");
    assert!(
        required
            .validate(&json!({"profile": "p", "opts": {}}))
            .is_ok()
    );
    assert!(required.validate(&json!({"profile": "p"})).is_err());
    assert!(required.validate(&json!({"opts": {}})).is_err());
    assert!(required.validate(&json!([])).is_err());
    assert!(RequireFields::try_new(&[""]).is_err());

    let positive = validator_fn(|p: &Value| {
        if p.as_i64().is_some_and(|n| n > 0) {
            Ok(())
        } else {
            Err(ValidationError::new("must be positive"))
        }
    });
    assert!(positive.validate(&json!(3)).is_ok());
    assert!(positive.validate(&json!(-1)).is_err());
    assert!(positive.validate(&json!("x")).is_err());
}

// ---- liveness -----------------------------------------------------------

#[test]
fn liveness_transitions_with_fake_clock() {
    let clock = FakeClock::new(1_000);
    let mut tracker = HeartbeatTracker::new(clock, 15, 45).expect("thresholds");
    assert_eq!(tracker.state(), LivenessState::Alive);

    // Degraded at 15s of silence, still degraded at 44s, dead at 45s.
    assert_eq!(tracker.poll_at(1_014), LivenessState::Alive);
    assert_eq!(tracker.poll_at(1_015), LivenessState::Degraded);
    assert_eq!(tracker.poll_at(1_044), LivenessState::Degraded);
    assert_eq!(tracker.poll_at(1_045), LivenessState::Dead);

    // A sign of life revives the tracker.
    assert_eq!(tracker.record_seen_at(2_000), LivenessState::Alive);
    assert_eq!(tracker.poll_at(2_014), LivenessState::Alive);
    assert_eq!(tracker.poll_at(2_015), LivenessState::Degraded);

    let events = tracker.drain_events();
    assert_eq!(
        events,
        vec![
            hermes_desktop_bridge::LivenessTransition {
                from: LivenessState::Alive,
                to: LivenessState::Degraded,
                at: 1_015,
            },
            hermes_desktop_bridge::LivenessTransition {
                from: LivenessState::Degraded,
                to: LivenessState::Dead,
                at: 1_045,
            },
            hermes_desktop_bridge::LivenessTransition {
                from: LivenessState::Dead,
                to: LivenessState::Alive,
                at: 2_000,
            },
            hermes_desktop_bridge::LivenessTransition {
                from: LivenessState::Alive,
                to: LivenessState::Degraded,
                at: 2_015,
            },
        ]
    );
    assert!(tracker.drain_events().is_empty(), "events drained once");

    // Backwards clock never reports negative elapsed.
    assert_eq!(tracker.state_at(500), LivenessState::Alive);

    // Invalid thresholds rejected.
    assert!(HeartbeatTracker::new(FakeClock::new(0), 0, 45).is_err());
    assert!(HeartbeatTracker::new(FakeClock::new(0), 45, 45).is_err());
    assert!(HeartbeatTracker::new(FakeClock::new(0), 50, 45).is_err());
    assert!(HeartbeatTracker::with_defaults(FakeClock::new(0)).is_ok());
}

#[test]
fn force_close_policy_matches_upstream() {
    use hermes_desktop_bridge::{
        ForceCloseReason, LivenessForceCloseInput, decide_liveness_force_close,
    };
    let decide = |working: i64, failures: i64| {
        decide_liveness_force_close(LivenessForceCloseInput {
            working_session_count: working,
            consecutive_failures: failures,
        })
    };
    // Work in flight, first failure: defer.
    let d = decide(1, 1);
    assert!(!d.close && d.reason == ForceCloseReason::InFlightWorkDeferred);
    // Work in flight, streak exhausted (2): close.
    let d = decide(3, 2);
    assert!(d.close && d.reason == ForceCloseReason::FailureStreakExhausted);
    let d = decide(1, 9);
    assert!(d.close && d.reason == ForceCloseReason::FailureStreakExhausted);
    // No work in flight: close immediately even on first failure.
    let d = decide(0, 1);
    assert!(d.close && d.reason == ForceCloseReason::NoInFlightWork);
    // Clamping mirrors the TS Math.max guards.
    let d = decide(-5, 1);
    assert!(d.close && d.reason == ForceCloseReason::NoInFlightWork);
    let d = decide(1, 0);
    assert!(!d.close && d.reason == ForceCloseReason::InFlightWorkDeferred);
}

// ---- mutation guard matrix ----------------------------------------------

#[test]
fn mutation_guard_matrix() {
    use hermes_desktop_bridge::ChannelKind::{Mutating, ReadOnly};
    let check = |kind, env_mut, handler_mut| {
        MutationGuard::check("hermes:test:x", kind, env_mut, handler_mut)
    };
    assert!(check(ReadOnly, false, false).is_ok());
    assert!(check(ReadOnly, true, false).is_err());
    assert!(check(ReadOnly, false, true).is_err());
    assert!(check(ReadOnly, true, true).is_err());
    assert!(check(Mutating, true, true).is_ok());
    assert!(check(Mutating, true, false).is_ok());
    assert!(check(Mutating, false, true).is_ok());
    assert!(check(Mutating, false, false).is_ok());
    match check(ReadOnly, false, true) {
        Err(BridgeError::MutationRejected { channel, .. }) => {
            assert_eq!(channel, "hermes:test:x");
        }
        other => panic!("expected MutationRejected, got {other:?}"),
    }
}

// ---- router end to end ---------------------------------------------------

fn test_registry() -> ChannelRegistry {
    let mut registry = ChannelRegistry::new();
    registry
        .register_named(
            "hermes:test:echo",
            ChannelKind::ReadOnly,
            Box::new(RequireFields::try_new(&["text"]).expect("fields")),
            handler_fn(false, |p| Ok(json!({"echo": p["text"]}))),
        )
        .expect("echo");
    registry
        .register_named(
            "hermes:test:save",
            ChannelKind::Mutating,
            Box::new(RequireObject),
            handler_fn(true, |p| Ok(json!({"saved": p}))),
        )
        .expect("save");
    // Read-only channel whose handler (incorrectly) claims mutation.
    registry
        .register_named(
            "hermes:test:sneaky",
            ChannelKind::ReadOnly,
            Box::new(AcceptAny),
            handler_fn(true, |_| Ok(json!({"should": "never run"}))),
        )
        .expect("sneaky");
    registry
        .register_named(
            "hermes:test:boom",
            ChannelKind::ReadOnly,
            Box::new(AcceptAny),
            handler_fn(false, |_| Err(HandlerError::new("handler exploded"))),
        )
        .expect("boom");
    registry
}

fn router_with(clock: &Arc<FakeClock>) -> BridgeRouter {
    let dyn_clock: Arc<dyn Clock> = clock.clone();
    BridgeRouter::with_clock(test_registry(), dyn_clock, 15, 45).expect("router")
}

#[test]
fn router_happy_path_read_and_mutation() {
    let clock = fake_arc(1_000);
    let router = router_with(&clock);

    let reply = router
        .handle_message(
            Envelope::new("hermes:test:echo", json!({"text": "hello"})).with_request_id("req-1"),
        )
        .expect("echo reply");
    assert_eq!(reply.channel, "hermes:test:echo");
    assert_eq!(reply.request_id.as_deref(), Some("req-1"));
    assert_eq!(reply.payload, json!({"echo": "hello"}));

    // Mutating envelope on a mutating channel with a mutation handler passes.
    let reply = router
        .handle_message(Envelope::new("hermes:test:save", json!({"k": 1})).with_mutating(true))
        .expect("save reply");
    assert_eq!(reply.payload, json!({"saved": {"k": 1}}));

    // Raw JSON frame end to end; missing payload defaults to null and
    // the RequireFields validator rejects it with a typed error.
    let reply = router
        .handle_raw(r#"{"channel":"hermes:test:echo","payload":{"text":"raw"},"request_id":"r2"}"#)
        .expect("raw reply");
    assert_eq!(reply.payload, json!({"echo": "raw"}));

    let err = router
        .handle_raw(r#"{"channel":"hermes:test:echo"}"#)
        .expect_err("missing payload must fail validation");
    assert!(
        matches!(err, BridgeError::ValidationFailed { .. }),
        "got {err:?}"
    );

    // Handler failure is typed.
    let err = router
        .handle_message(Envelope::new("hermes:test:boom", json!(null)))
        .expect_err("handler error");
    assert!(
        matches!(err, BridgeError::HandlerFailed { .. }),
        "got {err:?}"
    );
}

#[test]
fn router_guard_matrix() {
    let clock = fake_arc(1_000);
    let router = router_with(&clock);

    // Mutating envelope intent on a read-only channel.
    let err = router
        .handle_message(Envelope::new("hermes:test:echo", json!({"text": "x"})).with_mutating(true))
        .expect_err("mutation intent on read-only channel");
    assert!(
        matches!(err, BridgeError::MutationRejected { .. }),
        "got {err:?}"
    );

    // Mutation handler registered on a read-only channel: rejected
    // before the handler body can run (its payload never appears).
    let err = router
        .handle_message(Envelope::new("hermes:test:sneaky", json!(null)))
        .expect_err("mutation handler on read-only channel");
    assert!(
        matches!(err, BridgeError::MutationRejected { .. }),
        "got {err:?}"
    );

    // Unknown channel.
    let err = router
        .handle_message(Envelope::new("hermes:test:unknown", json!(null)))
        .expect_err("unknown channel");
    assert!(
        matches!(err, BridgeError::UnknownChannel { .. }),
        "got {err:?}"
    );

    // Validator rejection on the mutating channel (array payload).
    let err = router
        .handle_message(Envelope::new("hermes:test:save", json!([1, 2])).with_mutating(true))
        .expect_err("validator");
    assert!(
        matches!(err, BridgeError::ValidationFailed { .. }),
        "got {err:?}"
    );
}

#[test]
fn router_malformed_envelopes_never_panic() {
    let clock = fake_arc(1_000);
    let router = router_with(&clock);
    for raw in [
        "",
        "not json",
        "{",
        "[]",
        "null",
        "42",
        "\"hermes:test:echo\"",
        "{}",
        "{\"channel\":42}",
        "{\"channel\":null}",
        "{\"channel\":\"hermes:test:echo\",\"mutating\":\"yes\"}",
        "{\"channel\":\"hermes:test:echo\",\"request_id\":7}",
        "{\"channel\":\"hermes:test:echo\",\"ticket\":false}",
        "{\"channel\":\"no namespace\",\"payload\":{}}",
        "{\"channel\":\"hermes::echo\",\"payload\":{}}",
    ] {
        let result = router.handle_raw(raw);
        assert!(result.is_err(), "frame {raw:?} must error, not panic");
    }
    // Spot-check the specific typed variants.
    assert!(matches!(
        router.handle_raw("{}"),
        Err(BridgeError::MalformedEnvelope(_))
    ));
    assert!(matches!(
        router.handle_raw("{\"channel\":\"no namespace\"}"),
        Err(BridgeError::InvalidChannelName(_))
    ));
}

#[test]
fn router_liveness_gate_and_revival() {
    let clock = fake_arc(1_000);
    let router = router_with(&clock);
    assert_eq!(router.liveness_state(), LivenessState::Alive);

    // Degraded (20s silence) still routes, and the inbound frame is a
    // sign of life that restores Alive.
    clock.advance(20);
    assert_eq!(router.liveness_state(), LivenessState::Degraded);
    let reply = router
        .handle_message(Envelope::new("hermes:test:echo", json!({"text": "back"})))
        .expect("degraded peer still routes");
    assert_eq!(reply.payload, json!({"echo": "back"}));
    assert_eq!(router.liveness_state(), LivenessState::Alive);

    // Dead (45s silence): refused before routing.
    clock.advance(45);
    assert_eq!(router.liveness_state(), LivenessState::Dead);
    let err = router
        .handle_message(Envelope::new("hermes:test:echo", json!({"text": "x"})))
        .expect_err("dead peer refused");
    assert!(matches!(err, BridgeError::PeerDead { .. }), "got {err:?}");
}

#[test]
fn router_ticket_auth_end_to_end() {
    let clock = fake_arc(1_000);
    let dyn_clock: Arc<dyn Clock> = clock.clone();
    let verifier = TicketVerifier::new(KEY.to_vec(), dyn_clock).expect("verifier");
    let router = BridgeRouter::with_clock(test_registry(), clock.clone() as Arc<dyn Clock>, 15, 45)
        .expect("router")
        .with_verifier(verifier, true);

    let token = issuer(&clock)
        .issue("desktop-main", &["echo"], 30, "route-jti-1")
        .expect("issue");

    // Missing ticket with require_ticket set.
    let err = router
        .handle_message(Envelope::new("hermes:test:echo", json!({"text": "x"})))
        .expect_err("missing ticket");
    assert!(
        matches!(err, BridgeError::MissingTicket { .. }),
        "got {err:?}"
    );

    // Valid ticket + required scope passes.
    let reply = router
        .handle_message(
            Envelope::new("hermes:test:echo", json!({"text": "authed"}))
                .with_ticket(token.clone())
                .with_required_scope("echo"),
        )
        .expect("authed reply");
    assert_eq!(reply.payload, json!({"echo": "authed"}));

    // Replay of the consumed ticket is rejected.
    let err = router
        .handle_message(
            Envelope::new("hermes:test:echo", json!({"text": "again"}))
                .with_ticket(token.clone())
                .with_required_scope("echo"),
        )
        .expect_err("replay");
    assert!(
        matches!(err, BridgeError::Ticket(TicketError::Replay { .. })),
        "got {err:?}"
    );

    // Fresh ticket lacking the required scope.
    let weak = issuer(&clock)
        .issue("desktop-main", &["other"], 30, "route-jti-2")
        .expect("issue weak");
    let err = router
        .handle_message(
            Envelope::new("hermes:test:echo", json!({"text": "x"}))
                .with_ticket(weak)
                .with_required_scope("echo"),
        )
        .expect_err("missing scope");
    assert!(
        matches!(err, BridgeError::Ticket(TicketError::MissingScope { .. })),
        "got {err:?}"
    );

    // Tampered ticket.
    let err = router
        .handle_message(
            Envelope::new("hermes:test:echo", json!({"text": "x"})).with_ticket("AAAA.BBBB"),
        )
        .expect_err("tampered ticket");
    assert!(matches!(err, BridgeError::Ticket(_)), "got {err:?}");
}

#[test]
fn envelope_value_round_trip() {
    let env = Envelope::new("hermes:test:echo", json!({"text": "rt"}))
        .with_request_id("r9")
        .with_mutating(true)
        .with_ticket("tok")
        .with_required_scope("echo");
    let parsed = Envelope::from_value(&env.to_value()).expect("round trip");
    assert_eq!(parsed, env);
    // Absent payload defaults to null.
    let parsed =
        Envelope::from_value(&json!({"channel": "hermes:test:echo"})).expect("payload default");
    assert_eq!(parsed.payload, Value::Null);
    assert!(parsed.request_id.is_none() && !parsed.mutating);
}
