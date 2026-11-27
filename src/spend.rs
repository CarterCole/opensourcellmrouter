//! What each API key has spent, in total and per UTC day, kept in
//! `[server] key_spend_file` so a key's `budget_usd` and `daily_budget_usd`
//! hold across restarts. See `docs/security.md`.
//!
//! The file looks like
//! `{"keys": {"lt": 0.75}, "days": {"2026-11-27": {"lt": 0.25}}}`.
//! `days` came later: a file without it loads with nothing spent today, and
//! an older router reading a file with it ignores it.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use serde::{Deserialize, Serialize};

/// How many UTC days of per-day spend the file keeps, today included. Only
/// today's counts against a budget; the rest is there to look at.
const KEEP_DAYS: u64 = 31;

const SECS_PER_DAY: u64 = 86_400;

/// A calendar day in UTC, midnight to midnight, counted from 1970-01-01.
/// Daily budgets reset at 00:00 UTC whatever the host's time zone, the same
/// day the provider `rate_limit` daily budgets use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UtcDay(u64);

impl UtcDay {
    pub fn today() -> Self {
        Self::at(SystemTime::now())
    }

    /// The UTC day `time` falls on.
    pub fn at(time: SystemTime) -> Self {
        UtcDay(time.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() / SECS_PER_DAY)
    }

    /// 00:00 UTC on the day after this one, when its daily budgets reset.
    pub fn end(self) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs((self.0 + 1) * SECS_PER_DAY)
    }

    /// Whole seconds from `now` until [`Self::end`], rounded up so a client
    /// that waits that long is past midnight; at least 1.
    pub fn secs_until_end(self, now: SystemTime) -> u64 {
        let left = self.end().duration_since(now).unwrap_or_default();
        (left.as_secs() + u64::from(left.subsec_nanos() > 0)).max(1)
    }

    /// The day as `YYYY-MM-DD`, as the spend file keys it.
    pub fn date(self) -> String {
        let (year, month, day) = civil_from_days(self.0);
        format!("{year:04}-{month:02}-{day:02}")
    }

    /// When this day ends, as RFC 3339, e.g. `2026-11-28T00:00:00Z`.
    pub fn end_rfc3339(self) -> String {
        format!("{}T00:00:00Z", UtcDay(self.0 + 1).date())
    }
}

/// Year, month and day of the date `days` after 1970-01-01, in the
/// proleptic Gregorian calendar (Howard Hinnant's `civil_from_days`).
fn civil_from_days(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097; // day of era, 0..=146_096
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // year of era, 0..=399
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year from March 1st, 0..=365
    let mp = (5 * doy + 2) / 153; // month from March, 0..=11
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

#[derive(Default, Serialize, Deserialize)]
struct SpendFile {
    /// Dollars spent per key name, all time.
    keys: BTreeMap<String, f64>,
    /// Dollars spent per UTC day (`YYYY-MM-DD`), then per key name, for the
    /// last [`KEEP_DAYS`] days. A request counts on the day it finished.
    #[serde(default)]
    days: BTreeMap<String, BTreeMap<String, f64>>,
}

pub struct KeySpend {
    path: Option<PathBuf>,
    spend: Mutex<SpendFile>,
}

impl KeySpend {
    /// Reads the spend kept at `path`, or starts from nothing if there's no
    /// file yet. A file that's there but unreadable stops startup: carrying
    /// on from zero would hand every key its whole budget again.
    pub fn load(path: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let path = path.into();
        let spend = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<SpendFile>(&text)
                .with_context(|| format!("reading key spend from {}", path.display()))?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => SpendFile::default(),
            Err(err) => return Err(err).with_context(|| format!("reading key spend from {}", path.display())),
        };
        Ok(KeySpend { path: Some(path), spend: Mutex::new(spend) })
    }

    /// Spend kept in memory only, for tests.
    #[cfg(test)]
    pub fn in_memory() -> Self {
        KeySpend { path: None, spend: Mutex::new(SpendFile::default()) }
    }

    /// Dollars `key` has spent, all time.
    pub fn spent(&self, key: &str) -> f64 {
        self.spend.lock().unwrap().keys.get(key).copied().unwrap_or(0.0)
    }

    /// Dollars `key` spent on `day`.
    pub fn spent_on(&self, key: &str, day: UtcDay) -> f64 {
        let spend = self.spend.lock().unwrap();
        spend.days.get(&day.date()).and_then(|keys| keys.get(key)).copied().unwrap_or(0.0)
    }

    /// Adds `usd` to `key`'s spend, all time and today, and writes the file.
    pub fn add(&self, key: &str, usd: f64) {
        self.add_on(key, usd, UtcDay::today());
    }

    /// Adds `usd` to `key`'s spend, all time and on `day`; drops days more
    /// than [`KEEP_DAYS`] before it; and writes the file, replacing it in one
    /// step so a crash mid-write can't leave it half written.
    pub fn add_on(&self, key: &str, usd: f64, day: UtcDay) {
        if !(usd.is_finite() && usd > 0.0) {
            return;
        }
        let mut spend = self.spend.lock().unwrap();
        *spend.keys.entry(key.to_string()).or_insert(0.0) += usd;
        *spend.days.entry(day.date()).or_default().entry(key.to_string()).or_insert(0.0) += usd;
        // `YYYY-MM-DD` sorts by date, so older days compare less.
        let oldest_kept = UtcDay(day.0.saturating_sub(KEEP_DAYS - 1)).date();
        spend.days.retain(|date, _| *date >= oldest_kept);

        let Some(path) = &self.path else { return };
        let tmp = path.with_extension("json.tmp");
        let written = serde_json::to_vec_pretty(&*spend)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| std::fs::write(&tmp, bytes).map_err(anyhow::Error::from))
            .and_then(|()| std::fs::rename(&tmp, path).map_err(anyhow::Error::from));
        if let Err(err) = written {
            tracing::warn!("couldn't save key spend to {}: {err:#}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory for one test's spend file.
    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("osr-spend-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn spend_adds_up_and_survives_a_restart() {
        let dir = temp_dir("restart");
        let path = dir.join("key-spend.json");

        let spend = KeySpend::load(&path).unwrap();
        assert_eq!(spend.spent("lt"), 0.0);
        spend.add("lt", 0.25);
        spend.add("lt", 0.5);
        spend.add("other", 1.0);
        spend.add("lt", -3.0); // ignored
        assert!(close(spend.spent("lt"), 0.75));
        assert!(close(spend.spent_on("lt", UtcDay::today()), 0.75));

        let reloaded = KeySpend::load(&path).unwrap();
        assert!(close(reloaded.spent("lt"), 0.75));
        assert!(close(reloaded.spent("other"), 1.0));
        assert!(close(reloaded.spent_on("lt", UtcDay::today()), 0.75));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_corrupt_file_stops_startup() {
        let dir = temp_dir("bad");
        let path = dir.join("key-spend.json");
        std::fs::write(&path, "not json").unwrap();
        assert!(KeySpend::load(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_from_before_daily_spend_loads_unchanged() {
        // What routers before `daily_budget_usd` wrote: totals only.
        let dir = temp_dir("old");
        let path = dir.join("key-spend.json");
        std::fs::write(&path, r#"{"keys": {"default": 1.5, "livetranslate": 0.0041}}"#).unwrap();

        let spend = KeySpend::load(&path).unwrap();
        assert!(close(spend.spent("default"), 1.5));
        assert!(close(spend.spent("livetranslate"), 0.0041));
        // Nothing is known about today, so today starts from zero.
        assert_eq!(spend.spent_on("livetranslate", UtcDay::today()), 0.0);

        // The next request adds a day without losing the totals.
        let today = UtcDay(20_784);
        spend.add_on("livetranslate", 0.01, today);
        let written: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(close(written["keys"]["default"].as_f64().unwrap(), 1.5));
        assert!(close(written["keys"]["livetranslate"].as_f64().unwrap(), 0.0141));
        assert!(close(written["days"]["2026-11-27"]["livetranslate"].as_f64().unwrap(), 0.01));
        assert!(written["days"]["2026-11-27"].get("default").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn each_day_starts_from_zero_and_old_days_are_dropped() {
        let spend = KeySpend::in_memory();
        let day = UtcDay(20_784);
        spend.add_on("lt", 0.6, day);
        spend.add_on("lt", 0.5, day);
        assert!(close(spend.spent_on("lt", day), 1.1));
        // The next day nothing's spent yet; the total carries on.
        let next = UtcDay(day.0 + 1);
        assert_eq!(spend.spent_on("lt", next), 0.0);
        spend.add_on("lt", 0.2, next);
        assert!(close(spend.spent_on("lt", next), 0.2));
        assert!(close(spend.spent_on("lt", day), 1.1));
        assert!(close(spend.spent("lt"), 1.3));

        // Days older than KEEP_DAYS go the next time spend is added.
        spend.add_on("lt", 0.1, UtcDay(day.0 + KEEP_DAYS - 1));
        assert!(close(spend.spent_on("lt", day), 1.1), "still within KEEP_DAYS");
        spend.add_on("lt", 0.1, UtcDay(day.0 + KEEP_DAYS));
        assert_eq!(spend.spent_on("lt", day), 0.0);
        assert!(close(spend.spent_on("lt", next), 0.2));
        assert_eq!(spend.spend.lock().unwrap().days.len(), 3);
        assert!(close(spend.spent("lt"), 1.5));
    }

    #[test]
    fn utc_days_have_dates_and_end_at_midnight_utc() {
        for (days, date) in [
            (0, "1970-01-01"),
            (1_095, "1972-12-31"),
            (11_016, "2000-02-29"),
            (20_784, "2026-11-27"),
            (47_541, "2100-03-01"),
        ] {
            assert_eq!(UtcDay(days).date(), date);
        }

        // 2026-11-27T23:59:59Z is still the 27th, with a second to go.
        let late = UNIX_EPOCH + Duration::from_secs(1_795_823_999);
        let day = UtcDay::at(late);
        assert_eq!(day.date(), "2026-11-27");
        assert_eq!(day.secs_until_end(late), 1);
        assert_eq!(day.secs_until_end(late + Duration::from_millis(500)), 1);
        assert_eq!(day.secs_until_end(late - Duration::from_millis(1_500)), 3, "rounded up");
        assert_eq!(day.end_rfc3339(), "2026-11-28T00:00:00Z");
        // A second later it's the 28th, with a whole day ahead.
        let midnight = late + Duration::from_secs(1);
        assert_eq!(UtcDay::at(midnight).date(), "2026-11-28");
        assert_eq!(UtcDay::at(midnight).secs_until_end(midnight), SECS_PER_DAY);
        assert_eq!(day.end(), midnight);
    }
}
