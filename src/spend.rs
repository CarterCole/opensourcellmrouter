//! What each API key has spent, kept in `[server] key_spend_file` so a key's
//! `budget_usd` holds across restarts. See `docs/security.md`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Context;
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
struct SpendFile {
    /// Dollars spent per key name, all time.
    keys: BTreeMap<String, f64>,
}

pub struct KeySpend {
    path: Option<PathBuf>,
    totals: Mutex<BTreeMap<String, f64>>,
}

impl KeySpend {
    /// Reads the spend kept at `path`, or starts from nothing if there's no
    /// file yet. A file that's there but unreadable stops startup: carrying
    /// on from zero would hand every key its whole budget again.
    pub fn load(path: impl Into<PathBuf>) -> anyhow::Result<Self> {
        let path = path.into();
        let totals = match std::fs::read_to_string(&path) {
            Ok(text) => {
                serde_json::from_str::<SpendFile>(&text)
                    .with_context(|| format!("reading key spend from {}", path.display()))?
                    .keys
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(err) => return Err(err).with_context(|| format!("reading key spend from {}", path.display())),
        };
        Ok(KeySpend { path: Some(path), totals: Mutex::new(totals) })
    }

    /// Spend kept in memory only, for tests.
    #[cfg(test)]
    pub fn in_memory() -> Self {
        KeySpend { path: None, totals: Mutex::new(BTreeMap::new()) }
    }

    /// Dollars `key` has spent.
    pub fn spent(&self, key: &str) -> f64 {
        self.totals.lock().unwrap().get(key).copied().unwrap_or(0.0)
    }

    /// Adds `usd` to `key`'s spend and writes the file, replacing it in one
    /// step so a crash mid-write can't leave it half written.
    pub fn add(&self, key: &str, usd: f64) {
        if !(usd.is_finite() && usd > 0.0) {
            return;
        }
        let mut totals = self.totals.lock().unwrap();
        *totals.entry(key.to_string()).or_insert(0.0) += usd;
        let Some(path) = &self.path else { return };
        let file = SpendFile { keys: totals.clone() };
        let tmp = path.with_extension("json.tmp");
        let written = serde_json::to_vec_pretty(&file)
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

    #[test]
    fn spend_adds_up_and_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("osr-spend-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("key-spend.json");
        let _ = std::fs::remove_file(&path);

        let spend = KeySpend::load(&path).unwrap();
        assert_eq!(spend.spent("lt"), 0.0);
        spend.add("lt", 0.25);
        spend.add("lt", 0.5);
        spend.add("other", 1.0);
        spend.add("lt", -3.0); // ignored
        assert!((spend.spent("lt") - 0.75).abs() < 1e-12);

        let reloaded = KeySpend::load(&path).unwrap();
        assert!((reloaded.spent("lt") - 0.75).abs() < 1e-12);
        assert!((reloaded.spent("other") - 1.0).abs() < 1e-12);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_corrupt_file_stops_startup() {
        let dir = std::env::temp_dir().join(format!("osr-spend-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("key-spend.json");
        std::fs::write(&path, "not json").unwrap();
        assert!(KeySpend::load(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
