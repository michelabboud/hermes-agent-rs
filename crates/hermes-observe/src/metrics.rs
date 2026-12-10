//! Owned `metrics.db`: per-turn token/cost accounting.
//!
//! `hermes-observe` is the sole owner of its `metrics.db` file
//! (injected path; tests use `TempDir`). Pricing itself is owned by
//! `hermes-providers` (Wave 2-A2): this crate only consumes the
//! injected [`PricingOracle`] trait and stores the computed
//! micro-USD as an exact integer.
//!
//! Python parity: `agent/turn_usage.py` + `agent/usage_pricing.py`
//! compute costs with `Decimal` per-million rates and queue usage
//! rows for persistence. Unknown pricing in Python yields a
//! `CostResult` with status `unknown` and no cost delta; here an
//! oracle returning `None` stores `cost_microusd = 0` and reports
//! `cost_microusd: None` in the outcome so callers can distinguish
//! "free" from "unpriced".

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{Connection, params};
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde::{Deserialize, Serialize};

use crate::error::{ObserveError, ObserveResult};

/// Pricing seam owned by `hermes-providers` at integration.
/// Returns the exact cost in micro-USD, or `None` when the model
/// has no known pricing.
pub trait PricingOracle: Send + Sync {
    fn cost_microusd(
        &self,
        model: &str,
        in_tok: u64,
        out_tok: u64,
        cache_read: u64,
        cache_write: u64,
    ) -> Option<i64>;
}

/// Convert stored micro-USD to a dollar [`Decimal`]
/// (`microusd / 1_000_000`, exact).
pub fn microusd_to_decimal(microusd: i64) -> Decimal {
    Decimal::new(microusd, 6)
}

/// Convert a dollar [`Decimal`] to micro-USD, rounding half-to-even
/// (the `rust_decimal` default midpoint mode). Saturates at `i64`
/// bounds rather than wrapping.
pub fn decimal_to_microusd(amount: Decimal) -> i64 {
    let micro = amount * Decimal::from(1_000_000);
    micro
        .round()
        .to_i64()
        .unwrap_or(if micro.is_sign_negative() {
            i64::MIN
        } else {
            i64::MAX
        })
}

/// One usage observation to record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageInput {
    pub session_id: String,
    pub model: String,
    pub provider: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    /// Unix seconds.
    pub ts: i64,
}

/// Outcome of [`MetricsStore::record_usage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordOutcome {
    /// Row id assigned by SQLite.
    pub row_id: i64,
    /// Exact cost charged, or `None` when the oracle has no pricing
    /// for the model (stored as 0).
    pub cost_microusd: Option<i64>,
}

/// Aggregated totals for one `(model, provider)` pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTotals {
    pub model: String,
    pub provider: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub cost_microusd: i64,
    pub event_count: i64,
}

impl ModelTotals {
    /// Total prompt tokens (input + cache read + cache write),
    /// mirroring Python `CanonicalUsage::prompt_tokens`.
    pub fn prompt_tokens(&self) -> i64 {
        self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
    }

    /// Total tokens (prompt + output), mirroring Python
    /// `CanonicalUsage::total_tokens`.
    pub fn total_tokens(&self) -> i64 {
        self.prompt_tokens() + self.output_tokens
    }

    /// Exact dollar cost as a [`Decimal`].
    pub fn cost_decimal(&self) -> Decimal {
        microusd_to_decimal(self.cost_microusd)
    }
}

/// Aggregated totals for one session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTotals {
    pub session_id: String,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub cost_microusd: i64,
    pub event_count: i64,
}

impl SessionTotals {
    pub fn total_tokens(&self) -> i64 {
        self.input_tokens + self.cache_read_tokens + self.cache_write_tokens + self.output_tokens
    }

    pub fn cost_decimal(&self) -> Decimal {
        microusd_to_decimal(self.cost_microusd)
    }
}

const SCHEMA_SQL: &str = "\
CREATE TABLE IF NOT EXISTS usage_events (\
    id INTEGER PRIMARY KEY AUTOINCREMENT, \
    session_id TEXT NOT NULL, \
    model TEXT NOT NULL, \
    provider TEXT NOT NULL, \
    input_tokens INTEGER NOT NULL DEFAULT 0, \
    output_tokens INTEGER NOT NULL DEFAULT 0, \
    cache_read_tokens INTEGER NOT NULL DEFAULT 0, \
    cache_write_tokens INTEGER NOT NULL DEFAULT 0, \
    cost_microusd INTEGER NOT NULL DEFAULT 0, \
    ts INTEGER NOT NULL\
); \
CREATE INDEX IF NOT EXISTS idx_usage_events_model ON usage_events(model); \
CREATE INDEX IF NOT EXISTS idx_usage_events_session ON usage_events(session_id); \
CREATE INDEX IF NOT EXISTS idx_usage_events_ts ON usage_events(ts);";

/// Owned metrics database (`metrics.db`). One connection behind a
/// mutex; the path is injected (production: `<profile>/metrics.db`,
/// tests: a `TempDir`).
pub struct MetricsStore {
    path: PathBuf,
    conn: Mutex<Connection>,
}

impl MetricsStore {
    /// Open (creating if needed) the metrics DB at `path` and ensure
    /// the schema exists.
    pub fn open(path: impl AsRef<Path>) -> ObserveResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(&path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SCHEMA_SQL)?;
        Ok(Self {
            path,
            conn: Mutex::new(conn),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn lock(&self) -> ObserveResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn.lock().map_err(|_| ObserveError::LockPoisoned {
            what: "metrics db".into(),
        })
    }

    /// Price one usage observation through `oracle` and insert the
    /// row. When the oracle returns `None`, the row is stored with
    /// `cost_microusd = 0` and the outcome reports `None`.
    pub fn record_usage(
        &self,
        oracle: &dyn PricingOracle,
        usage: &UsageInput,
    ) -> ObserveResult<RecordOutcome> {
        let cost = oracle.cost_microusd(
            &usage.model,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_tokens,
            usage.cache_write_tokens,
        );
        let stored = cost.unwrap_or(0);
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO usage_events \
             (session_id, model, provider, input_tokens, output_tokens, \
              cache_read_tokens, cache_write_tokens, cost_microusd, ts) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                usage.session_id,
                usage.model,
                usage.provider,
                usage.input_tokens as i64,
                usage.output_tokens as i64,
                usage.cache_read_tokens as i64,
                usage.cache_write_tokens as i64,
                stored,
                usage.ts,
            ],
        )?;
        Ok(RecordOutcome {
            row_id: conn.last_insert_rowid(),
            cost_microusd: cost,
        })
    }

    /// Insert a pre-priced row (cost already computed by the caller).
    pub fn insert_priced(&self, usage: &UsageInput, cost_microusd: i64) -> ObserveResult<i64> {
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO usage_events \
             (session_id, model, provider, input_tokens, output_tokens, \
              cache_read_tokens, cache_write_tokens, cost_microusd, ts) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                usage.session_id,
                usage.model,
                usage.provider,
                usage.input_tokens as i64,
                usage.output_tokens as i64,
                usage.cache_read_tokens as i64,
                usage.cache_write_tokens as i64,
                cost_microusd,
                usage.ts,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Per-(model, provider) totals, ordered by model then provider.
    pub fn totals_by_model(&self) -> ObserveResult<Vec<ModelTotals>> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT model, provider, \
                    COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
                    COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(cache_write_tokens),0), \
                    COALESCE(SUM(cost_microusd),0), COUNT(*) \
             FROM usage_events GROUP BY model, provider ORDER BY model, provider",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(ModelTotals {
                model: row.get(0)?,
                provider: row.get(1)?,
                input_tokens: row.get(2)?,
                output_tokens: row.get(3)?,
                cache_read_tokens: row.get(4)?,
                cache_write_tokens: row.get(5)?,
                cost_microusd: row.get(6)?,
                event_count: row.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Totals for one session. A session with no rows yields zeroed
    /// totals (not an error).
    pub fn totals_by_session(&self, session_id: &str) -> ObserveResult<SessionTotals> {
        let conn = self.lock()?;
        let row = conn.query_row(
            "SELECT COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), \
                    COALESCE(SUM(cache_read_tokens),0), COALESCE(SUM(cache_write_tokens),0), \
                    COALESCE(SUM(cost_microusd),0), COUNT(*) \
             FROM usage_events WHERE session_id = ?1",
            params![session_id],
            |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            },
        )?;
        Ok(SessionTotals {
            session_id: session_id.to_owned(),
            input_tokens: row.0,
            output_tokens: row.1,
            cache_read_tokens: row.2,
            cache_write_tokens: row.3,
            cost_microusd: row.4,
            event_count: row.5,
        })
    }

    /// Total number of usage rows.
    pub fn event_count(&self) -> ObserveResult<i64> {
        let conn = self.lock()?;
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM usage_events", [], |r| r.get(0))?;
        Ok(n)
    }
}
