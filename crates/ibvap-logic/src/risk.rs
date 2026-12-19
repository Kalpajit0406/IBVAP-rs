//! Weighted risk fusion engine (`risk_engine.py` parity).
use ibvap_core::{Config, Detection, FaceHit, PostureFlags, WeaponHit};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, serde::Serialize)]
pub struct RiskAssessment {
    pub cam_id: i64,
    pub score: f64,
    /// "Normal" | "High" | "Critical"
    pub level: String,
    pub zone: f64,
    pub time_of_day: f64,
    pub behaviour: f64,
    pub weapon: bool,
    pub armed: bool,
    /// "armed" | "gun" | "posture" | ""
    pub weapon_tier: String,
    pub criminal_match: bool,
    pub criminal_name: String,
}

pub struct RiskEngine {
    pub crit_thresh: f64,
    pub high_thresh: f64,
    pub score_can_reach_critical: bool,
    pub aim_only_critical: bool,
    pub w_zone: f64,
    pub w_time: f64,
    pub w_beh: f64,
}

impl Default for RiskEngine {
    fn default() -> Self {
        Self::from_config(None)
    }
}

impl RiskEngine {
    pub fn from_config(cfg: Option<&Config>) -> Self {
        let aim_level = cfg
            .map(|c| c.str_path(&["risk", "posture_aim_level"], "High"))
            .unwrap_or_else(|| "High".into());
        Self {
            crit_thresh: cfg
                .map(|c| c.f64_path(&["risk", "threshold_critical"], 70.0))
                .unwrap_or(70.0),
            high_thresh: cfg
                .map(|c| c.f64_path(&["risk", "threshold_high"], 50.0))
                .unwrap_or(50.0),
            score_can_reach_critical: cfg
                .map(|c| c.bool_path(&["risk", "score_can_reach_critical"], false))
                .unwrap_or(false),
            aim_only_critical: aim_level.eq_ignore_ascii_case("critical"),
            w_zone: cfg
                .map(|c| c.f64_path(&["risk", "weights", "zone"], 0.40))
                .unwrap_or(0.40),
            w_time: cfg
                .map(|c| c.f64_path(&["risk", "weights", "time_of_day"], 0.20))
                .unwrap_or(0.20),
            w_beh: cfg
                .map(|c| c.f64_path(&["risk", "weights", "behaviour"], 0.40))
                .unwrap_or(0.40),
        }
    }

    pub fn time_of_day_score(hour_0_23: u32) -> f64 {
        if !(5..22).contains(&hour_0_23) {
            1.0
        } else if (5..7).contains(&hour_0_23) || (20..22).contains(&hour_0_23) {
            0.6
        } else {
            0.2
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assess(
        &self,
        cam_id: i64,
        zone_sensitivity: f64,
        dets: &[Detection],
        postures: &HashMap<i64, PostureFlags>,
        weapons: &[WeaponHit],
        faces: &[FaceHit],
        hour_0_23: u32,
    ) -> RiskAssessment {
        let persons = dets.iter().filter(|d| d.class_id == 0).count();
        let vehicles = dets
            .iter()
            .filter(|d| matches!(d.class_id, 2 | 3 | 5 | 7))
            .count();
        let count = persons + vehicles;

        let zone = if count > 0 { zone_sensitivity } else { 0.0 };
        let tod = Self::time_of_day_score(hour_0_23);
        let beh = if count == 0 {
            0.0
        } else {
            let base = if count == 1 {
                0.3
            } else if count <= 3 {
                0.6
            } else {
                0.8
            };
            let p_boost = postures
                .values()
                .map(|p| p.risk_weight() as f64)
                .fold(0.0f64, f64::max);
            (base + p_boost * 0.5).min(1.0)
        };

        let raw = zone * self.w_zone + tod * self.w_time + beh * self.w_beh;
        let mut score = (raw * 100.0).clamp(0.0, 100.0);
        let mut level = if score >= self.crit_thresh && self.score_can_reach_critical {
            "Critical".to_string()
        } else if score >= self.high_thresh {
            "High".to_string()
        } else {
            "Normal".to_string()
        };

        let aim_tracks: HashSet<i64> = postures
            .iter()
            .filter(|(_, p)| p.chest_aim)
            .map(|(&tid, _)| tid)
            .collect();
        let gun_tracks: HashSet<i64> = weapons
            .iter()
            .filter(|w| w.confirmed && w.person_track >= 0)
            .map(|w| w.person_track)
            .collect();

        let armed = !aim_tracks.is_disjoint(&gun_tracks);
        let mut weapon = !aim_tracks.is_empty() || !gun_tracks.is_empty();
        let weapon_tier;

        if armed {
            level = "Critical".to_string();
            score = score.max(99.0);
            weapon_tier = "armed".to_string();
        } else if !gun_tracks.is_empty() {
            level = "Critical".to_string();
            score = score.max(94.0);
            weapon_tier = "gun".to_string();
        } else if !aim_tracks.is_empty() && self.aim_only_critical {
            level = "Critical".to_string();
            score = score.max(92.0);
            weapon_tier = "posture".to_string();
        } else if !aim_tracks.is_empty() {
            level = "High".to_string();
            score = score.max((self.high_thresh + 15.0).min(69.0));
            weapon_tier = "posture".to_string();
            weapon = false;
        } else {
            weapon_tier = String::new();
        }

        let criminal = faces.iter().find(|f| f.on_watchlist && f.person_track >= 0);
        let (criminal_match, criminal_name) = match criminal {
            Some(hit) => {
                level = "Critical".to_string();
                score = score.max(96.0);
                (true, hit.matched_name.clone().unwrap_or_default())
            }
            None => (false, String::new()),
        };

        RiskAssessment {
            cam_id,
            score,
            level,
            zone,
            time_of_day: tod,
            behaviour: beh,
            weapon,
            armed,
            weapon_tier,
            criminal_match,
            criminal_name,
        }
    }
}
