//! Plate & Face Watchlists (`data/watchlists.json`) for BOLO / Whitelist / VIP matching.
use ibvap_core::{WatchlistEntry, WatchlistFile, WatchlistKind};
use std::path::{Path, PathBuf};

pub fn normalize_plate(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect()
}

#[derive(Debug, Clone)]
pub struct WatchlistMatch {
    pub entry: WatchlistEntry,
}

#[derive(Debug)]
pub struct WatchlistStore {
    pub path: PathBuf,
    pub data: WatchlistFile,
}

impl WatchlistStore {
    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let data = std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| serde_json::from_str::<WatchlistFile>(&t).ok())
            .unwrap_or_default();
        Self { path, data }
    }

    pub fn save(&self) -> std::io::Result<()> {
        if let Some(p) = self.path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p)?;
            }
        }
        let tmp = Path::new(&format!("{}.tmp", self.path.display())).to_path_buf();
        let text = serde_json::to_string_pretty(&self.data).unwrap_or_default();
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &self.path)
    }

    pub fn upsert(&mut self, mut entry: WatchlistEntry) -> std::io::Result<WatchlistEntry> {
        if matches!(
            entry.kind,
            WatchlistKind::PlateBolo | WatchlistKind::PlateWhitelist
        ) {
            entry.value = normalize_plate(&entry.value);
        }
        self.data.entries.retain(|e| e.id != entry.id);
        self.data.entries.push(entry.clone());
        self.save()?;
        Ok(entry)
    }

    pub fn remove(&mut self, id: &str) -> std::io::Result<bool> {
        let before = self.data.entries.len();
        self.data.entries.retain(|e| e.id != id);
        let removed = self.data.entries.len() != before;
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn match_plate(&self, plate: &str) -> Option<WatchlistMatch> {
        let norm = normalize_plate(plate);
        if norm.is_empty() {
            return None;
        }
        self.data
            .entries
            .iter()
            .find(|e| {
                e.enabled
                    && matches!(
                        e.kind,
                        WatchlistKind::PlateBolo | WatchlistKind::PlateWhitelist
                    )
                    && normalize_plate(&e.value) == norm
            })
            .cloned()
            .map(|entry| WatchlistMatch { entry })
    }

    pub fn match_face(&self, identity_id: &str, name: Option<&str>) -> Option<WatchlistMatch> {
        self.data
            .entries
            .iter()
            .find(|e| {
                e.enabled
                    && matches!(e.kind, WatchlistKind::FaceBolo | WatchlistKind::FaceVip)
                    && (e.value.eq_ignore_ascii_case(identity_id)
                        || name.is_some_and(|n| e.value.eq_ignore_ascii_case(n)))
            })
            .cloned()
            .map(|entry| WatchlistMatch { entry })
    }
}
