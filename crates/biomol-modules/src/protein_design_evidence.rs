#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::expect_used))]

//! Calibration and evidence ledger for the unified Protein Design module.
//!
//! This module upgrades a bare candidate score into a traceable hypothesis:
//! internal controls (native sequence, composition-preserving decoys, repeated
//! seeds), a two-axis confidence report that never collapses into a "success"
//! score, explicit falsifiers, and an evidence ledger where every number says
//! how it was obtained. Nothing here is a measurement of folding, affinity or
//! catalysis, and nothing here is a laboratory instruction.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use bio_interface::{MpnnDesignCandidate, MpnnRunReport};
use serde::{Deserialize, Serialize};

use super::protein_design::{
    ProteinDesignBundle, ProteinDesignCampaign, ProteinDesignTransfer, protein_design_transfer,
    render_protein_design_markdown, render_transfer_fasta, write_text,
};

pub const EVIDENCE_SCHEMA: &str = "biomolcraft.protein-design-evidence.v1";

/// Where a number came from. `Predicted` and `Computed` are deliberately kept
/// apart from `Literature` and `UserInput`, and none of them means "measured".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    Computed,
    Predicted,
    Literature,
    UserInput,
}

impl EvidenceStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::Predicted => "predicted",
            Self::Literature => "literature",
            Self::UserInput => "user_input",
        }
    }
}

/// One traceable number attached to a design candidate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub metric: String,
    pub value: f64,
    pub status: EvidenceStatus,
    pub source: String,
    pub interpretation: String,
}

/// An externally computed metric keyed to a candidate id (e.g. `sample-001`).
/// The JSON file is an array of these objects; no file paths are executed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalEvidence {
    pub candidate_id: String,
    #[serde(flatten)]
    pub item: EvidenceItem,
}

/// Status of one axis of confidence. A proxy is explicitly weaker than a
/// prediction, and `Insufficient` is a valid, non-passing result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisStatus {
    Predicted,
    PredictedProxy,
    Insufficient,
}

impl AxisStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Predicted => "predicted",
            Self::PredictedProxy => "predicted_proxy",
            Self::Insufficient => "insufficient",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisConfidence {
    pub axis: String,
    pub status: AxisStatus,
    pub value: f64,
    pub basis: Vec<String>,
    /// Explicit boundary: what this axis is emphatically not a measurement of.
    pub not_a_measurement_of: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfidenceVerdict {
    SufficientForShortlist,
    InsufficientEvidence,
}

impl ConfidenceVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SufficientForShortlist => "sufficient_for_shortlist",
            Self::InsufficientEvidence => "insufficient_evidence",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateConfidence {
    pub verdict: ConfidenceVerdict,
    pub fold: AxisConfidence,
    pub functional: AxisConfidence,
    /// Disagreement between the two axes; 1.0 means one axis is unavailable.
    pub agreement_gap: f64,
    pub residual_risks: Vec<String>,
    /// Observations that would overturn this candidate's rank.
    pub falsifiers: Vec<String>,
    pub what_would_change_the_rank: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateCalibration {
    pub candidate_id: String,
    pub score: f64,
    pub seq_recovery: f64,
    pub identity_to_native: f64,
    /// Fraction of the candidate pool with a score <= this candidate's score.
    pub score_percentile_in_pool: f64,
    /// Recovery compared with the random-identity null of shuffled decoys.
    pub recovery_percentile_vs_decoys: f64,
    pub null_identity_mean: f64,
    pub null_identity_sd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedSensitivity {
    pub reports: usize,
    pub score_mean: Option<f64>,
    pub score_sd: Option<f64>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub schema: String,
    pub design_id: String,
    pub engine: String,
    pub native_sequence: String,
    pub decoy_count: usize,
    pub decoy_seed: u64,
    pub candidates: Vec<CandidateCalibration>,
    pub seed_sensitivity: SeedSensitivity,
    pub caveats: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateEvidence {
    pub candidate_id: String,
    pub evidence: Vec<EvidenceItem>,
    pub confidence: CandidateConfidence,
    pub calibration: CandidateCalibration,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesignEvidenceBundle {
    pub schema: String,
    pub design_id: String,
    pub goal: String,
    pub calibration: CalibrationReport,
    pub candidates: Vec<CandidateEvidence>,
}

fn identity_fraction(a: &str, b: &str) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let longest = a.len().max(b.len());
    let aligned = a.len().min(b.len());
    let matches = a.chars().zip(b.chars()).filter(|(x, y)| x == y).count();
    let matched = matches as f64 / aligned as f64;
    let penalty = (longest - aligned) as f64 / longest as f64;
    (matched * (1.0 - penalty)).clamp(0.0, 1.0)
}

/// Deterministic composition-preserving shuffles without an external RNG.
fn shuffled_decoys(native: &str, count: usize, seed: u64) -> Vec<String> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut chars: Vec<char> = native.chars().collect();
        for i in (1..chars.len()).rev() {
            let j = (next() % (i as u64 + 1)) as usize;
            chars.swap(i, j);
        }
        let seq: String = chars.into_iter().collect();
        if seq != native {
            out.push(seq);
        }
    }
    out
}

fn percentile_rank(value: f64, sample: &[f64]) -> f64 {
    if sample.is_empty() {
        return 0.5;
    }
    let below = sample.iter().filter(|&&v| v <= value).count();
    (below as f64 / sample.len() as f64).clamp(0.0, 1.0)
}

fn mean_sd(values: &[f64]) -> (Option<f64>, Option<f64>) {
    if values.is_empty() {
        return (None, None);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() < 2 {
        return (Some(mean), None);
    }
    let variance =
        values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    (Some(mean), Some(variance.sqrt()))
}

fn candidate_id(candidate: &MpnnDesignCandidate) -> String {
    format!("sample-{:03}", candidate.sample_id + 1)
}

/// Build internal controls: native reference, seeded composition decoys and
/// cross-seed score spread. All statistics are descriptive, not inferential.
#[must_use]
pub fn build_calibration_report(
    campaign: &ProteinDesignCampaign,
    reports: &[&MpnnRunReport],
    decoy_count: usize,
    decoy_seed: u64,
) -> CalibrationReport {
    let native = reports
        .first()
        .map_or_else(String::new, |r| r.native_sequence.clone());
    let engine = reports
        .first()
        .map_or_else(|| "none".to_string(), |r| r.engine.clone());
    let decoys = if native.is_empty() {
        Vec::new()
    } else {
        shuffled_decoys(&native, decoy_count.max(8), decoy_seed)
    };
    let null_ids: Vec<f64> = decoys
        .iter()
        .map(|d| identity_fraction(d, &native))
        .collect();
    let (null_mean, null_sd) = mean_sd(&null_ids);
    let all: Vec<&MpnnDesignCandidate> = reports.iter().flat_map(|r| r.candidates.iter()).collect();
    let scores: Vec<f64> = all.iter().map(|c| c.score).collect();
    let (score_mean, score_sd) = mean_sd(&scores);
    let seed_note = if reports.len() < 2 {
        "One report supplied: seed sensitivity not estimated. Repeat with a second --report-json before shortlisting.".to_string()
    } else {
        format!(
            "{} reports aggregated; score spread is descriptive, not a confidence interval.",
            reports.len()
        )
    };
    let candidates = reports.first().map_or_else(Vec::new, |report| {
        report
            .candidates
            .iter()
            .map(|c| CandidateCalibration {
                candidate_id: candidate_id(c),
                score: c.score,
                seq_recovery: c.seq_recovery,
                identity_to_native: identity_fraction(&c.sequence, &native),
                score_percentile_in_pool: percentile_rank(c.score, &scores),
                recovery_percentile_vs_decoys: percentile_rank(c.seq_recovery, &null_ids),
                null_identity_mean: null_mean.unwrap_or(0.0),
                null_identity_sd: null_sd.unwrap_or(0.0),
            })
            .collect()
    });
    CalibrationReport {
        schema: EVIDENCE_SCHEMA.to_string(),
        design_id: campaign.campaign_id.clone(),
        engine,
        native_sequence: native,
        decoy_count: decoys.len(),
        decoy_seed,
        candidates,
        seed_sensitivity: SeedSensitivity {
            reports: reports.len(),
            score_mean,
            score_sd,
            note: seed_note,
        },
        caveats: vec![
            "Decoys are seeded composition-preserving shuffles of the native sequence, not experimentally characterised proteins.".to_string(),
            "Recovery-vs-decoy percentile compares inverse-folding recovery with a random-identity null; it does not measure affinity, folding or activity.".to_string(),
            "Score percentile is relative to this candidate pool only and is not calibrated across targets or engines.".to_string(),
        ],
    }
}

fn normalise_functional(item: &EvidenceItem) -> f64 {
    match item.metric.to_ascii_lowercase().as_str() {
        "bsa" | "buried_surface_area" => (item.value / 2000.0).clamp(0.0, 1.0),
        "shape_complementarity" | "sc" => item.value.clamp(0.0, 1.0),
        "theozyme_rmsd" | "interface_rms" | "rmsd" => {
            (1.0 / (1.0 + item.value.max(0.0))).clamp(0.0, 1.0)
        }
        "ddg" | "delta_gg" => (1.0 / (1.0 + item.value.max(0.0))).clamp(0.0, 1.0),
        _ => item.value.clamp(0.0, 1.0),
    }
}

fn falsifiers_for(goal: &str, calibration: &CandidateCalibration) -> Vec<String> {
    let mut out = match goal {
        "enzyme" => vec![
            "An independent model places the catalytic groups outside the intended theozyme geometry.".to_string(),
            "The designed sequence loses the scaffold geometry at the designated catalytic positions.".to_string(),
        ],
        "binder" | "antibody" => vec![
            "An independent complex prediction disagrees with the intended interface at the designated hotspots.".to_string(),
            "Buried polar groups remain unsatisfied in the filtered interface model.".to_string(),
        ],
        _ => vec![
            "An independent fold prediction falls below the chosen confidence cut-off at designated sites.".to_string(),
        ],
    };
    if calibration.recovery_percentile_vs_decoys < 0.6 {
        out.push(
            "Decoy controls separate as well as this candidate: the recovery filter has no discriminative power here."
                .to_string(),
        );
    }
    out
}

/// Combine internal calibration with any externally supplied metrics into a
/// two-axis, explicitly bounded confidence report per candidate.
#[must_use]
pub fn build_design_evidence_bundle(
    campaign: &ProteinDesignCampaign,
    calibration: &CalibrationReport,
    external: &[ExternalEvidence],
) -> DesignEvidenceBundle {
    let candidates = calibration
        .candidates
        .iter()
        .map(|cal| {
            let mut items: Vec<EvidenceItem> = vec![
                EvidenceItem {
                    metric: "mpnn_score".to_string(),
                    value: cal.score,
                    status: EvidenceStatus::Computed,
                    source: format!("{} inverse folding, pool-relative", calibration.engine),
                    interpretation:
                        "Model preference only; lower is preferred, not a free-energy measurement."
                            .to_string(),
                },
                EvidenceItem {
                    metric: "seq_recovery".to_string(),
                    value: cal.seq_recovery,
                    status: EvidenceStatus::Computed,
                    source: format!("{} vs {}", calibration.engine, calibration.native_sequence.len()),
                    interpretation: "Fraction of native residues recovered by inverse folding."
                        .to_string(),
                },
                EvidenceItem {
                    metric: "identity_to_native".to_string(),
                    value: cal.identity_to_native,
                    status: EvidenceStatus::Computed,
                    source: "byte-wise comparison with native sequence".to_string(),
                    interpretation: "Sequence identity, not structural equivalence.".to_string(),
                },
                EvidenceItem {
                    metric: "score_percentile_in_pool".to_string(),
                    value: cal.score_percentile_in_pool,
                    status: EvidenceStatus::Computed,
                    source: "this candidate pool".to_string(),
                    interpretation: "Rank within this run; not calibrated across targets."
                        .to_string(),
                },
                EvidenceItem {
                    metric: "recovery_percentile_vs_decoys".to_string(),
                    value: cal.recovery_percentile_vs_decoys,
                    status: EvidenceStatus::Computed,
                    source: format!(
                        "{} seeded shuffles, seed {}",
                        calibration.decoy_count, calibration.decoy_seed
                    ),
                    interpretation: "Percentile against a random-identity null.".to_string(),
                },
            ];
            items.extend(
                external
                    .iter()
                    .filter(|e| e.candidate_id == cal.candidate_id)
                    .map(|e| e.item.clone()),
            );

            let fold_source = items.iter().find(|i| {
                matches!(
                    i.metric.to_ascii_lowercase().as_str(),
                    "plddt" | "pae" | "rmsd_to_backbone"
                )
            });
            let fold = match fold_source {
                Some(item) => AxisConfidence {
                    axis: "fold".to_string(),
                    status: AxisStatus::Predicted,
                    value: item.value.clamp(0.0, 1.0),
                    basis: vec![format!("{} ({})", item.metric, item.source)],
                    not_a_measurement_of:
                        "experimental stability, binding affinity or catalytic activity".to_string(),
                },
                None => AxisConfidence {
                    axis: "fold".to_string(),
                    status: AxisStatus::PredictedProxy,
                    value: cal.seq_recovery.clamp(0.0, 1.0),
                    basis: vec![
                        "seq_recovery from inverse folding (proxy only)".to_string(),
                        "no pLDDT/PAE/backbone RMSD supplied".to_string(),
                    ],
                    not_a_measurement_of:
                        "pLDDT, experimental stability, binding affinity or catalytic activity"
                            .to_string(),
                },
            };

            let functional_items: Vec<&EvidenceItem> = items
                .iter()
                .filter(|i| {
                    matches!(
                        i.metric.to_ascii_lowercase().as_str(),
                        "bsa" | "buried_surface_area"
                            | "shape_complementarity"
                            | "sc"
                            | "theozyme_rmsd"
                            | "interface_rms"
                            | "rmsd"
                            | "ddg"
                            | "delta_gg"
                    )
                })
                .collect();
            let functional = if functional_items.is_empty() {
                AxisConfidence {
                    axis: "functional".to_string(),
                    status: AxisStatus::Insufficient,
                    value: 0.0,
                    basis: vec![
                        "no interface/theozyme/stability evidence supplied".to_string(),
                        "required for a functional axis: BSA, shape complementarity, theozyme RMSD or ΔΔG"
                            .to_string(),
                    ],
                    not_a_measurement_of: "measured binding affinity or catalytic rate".to_string(),
                }
            } else {
                let value = functional_items
                    .iter()
                    .map(|i| normalise_functional(i))
                    .sum::<f64>()
                    / functional_items.len() as f64;
                AxisConfidence {
                    axis: "functional".to_string(),
                    status: AxisStatus::Predicted,
                    value: value.clamp(0.0, 1.0),
                    basis: functional_items
                        .iter()
                        .map(|i| format!("{} ({})", i.metric, i.source))
                        .collect(),
                    not_a_measurement_of: "measured binding affinity or catalytic rate".to_string(),
                }
            };

            let agreement_gap = if fold.status == AxisStatus::Insufficient
                || functional.status == AxisStatus::Insufficient
            {
                1.0
            } else {
                (fold.value - functional.value).abs()
            };
            let verdict = if fold.status != AxisStatus::Insufficient
                && functional.status != AxisStatus::Insufficient
                && agreement_gap <= 0.35
            {
                ConfidenceVerdict::SufficientForShortlist
            } else {
                ConfidenceVerdict::InsufficientEvidence
            };

            let mut residual_risks = campaign.caveats.clone();
            residual_risks.extend(calibration.caveats.iter().cloned());
            residual_risks.push(calibration.seed_sensitivity.note.clone());
            if fold.status == AxisStatus::PredictedProxy {
                residual_risks.push(
                    "Fold axis is a sequence-recovery proxy, not a structure-prediction metric."
                        .to_string(),
                );
            }

            CandidateEvidence {
                candidate_id: cal.candidate_id.clone(),
                evidence: items,
                confidence: CandidateConfidence {
                    verdict,
                    fold,
                    functional,
                    agreement_gap,
                    residual_risks,
                    falsifiers: falsifiers_for(&campaign.goal, cal),
                    what_would_change_the_rank: vec![
                        "An independent pLDDT/PAE or interface metric contradicting the proxy."
                            .to_string(),
                        "A second seed moving the score beyond the observed pool spread."
                            .to_string(),
                        "A decoy control scoring as well as this candidate.".to_string(),
                    ],
                },
                calibration: cal.clone(),
            }
        })
        .collect();
    DesignEvidenceBundle {
        schema: EVIDENCE_SCHEMA.to_string(),
        design_id: campaign.campaign_id.clone(),
        goal: campaign.goal.clone(),
        calibration: calibration.clone(),
        candidates,
    }
}

/// Render the ledger as Markdown with an explicit "not a measurement" banner.
#[must_use]
pub fn render_evidence_markdown(bundle: &DesignEvidenceBundle) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Evidence ledger — {}", bundle.design_id);
    let _ = writeln!(
        md,
        "\n> **All values below are computational estimates or internal statistics. \
         None is a measurement of folding, binding affinity or catalytic activity.**\n"
    );
    let _ = writeln!(
        md,
        "- **Goal:** `{}`\n- **Engine:** `{}`\n- **Decoys:** {} shuffles (seed {})\n- **Seed note:** {}",
        bundle.goal,
        bundle.calibration.engine,
        bundle.calibration.decoy_count,
        bundle.calibration.decoy_seed,
        bundle.calibration.seed_sensitivity.note
    );
    md.push_str("\n## Candidate confidence\n\n");
    md.push_str("| Candidate | Fold axis | Functional axis | Gap | Verdict |\n");
    md.push_str("|---|---|---|---:|---|\n");
    for c in &bundle.candidates {
        let conf = &c.confidence;
        let _ = writeln!(
            md,
            "| {} | {} {:.2} | {} {:.2} | {:.2} | {} |",
            c.candidate_id,
            conf.fold.status.as_str(),
            conf.fold.value,
            conf.functional.status.as_str(),
            conf.functional.value,
            conf.agreement_gap,
            conf.verdict.as_str()
        );
    }
    md.push_str("\n## Calibration against internal controls\n\n");
    md.push_str("| Candidate | Score | Pool pct | Recovery | Decoy pct | Identity to native |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|\n");
    for c in &bundle.candidates {
        let cal = &c.calibration;
        let _ = writeln!(
            md,
            "| {} | {:.4} | {:.2} | {:.2} | {:.2} | {:.2} |",
            cal.candidate_id,
            cal.score,
            cal.score_percentile_in_pool,
            cal.seq_recovery,
            cal.recovery_percentile_vs_decoys,
            cal.identity_to_native
        );
    }
    md.push_str("\n## Evidence items\n\n");
    for c in &bundle.candidates {
        let _ = writeln!(md, "### {}\n", c.candidate_id);
        for item in &c.evidence {
            let _ = writeln!(
                md,
                "- `{}` = {:.4} — `{}` — {}: {}",
                item.metric,
                item.value,
                item.status.as_str(),
                item.source,
                item.interpretation
            );
        }
        let _ = writeln!(md, "\n**Falsifiers:**");
        for f in &c.confidence.falsifiers {
            let _ = writeln!(md, "- {f}");
        }
        let _ = writeln!(md, "\n**Residual risks:**");
        for r in &c.confidence.residual_risks {
            let _ = writeln!(md, "- {r}");
        }
        let _ = writeln!(md, "\n**What would change the rank:**");
        for w in &c.confidence.what_would_change_the_rank {
            let _ = writeln!(md, "- {w}");
        }
        let _ = writeln!(
            md,
            "\n**Boundaries:** fold is not {}; functional is not {}.\n",
            c.confidence.fold.not_a_measurement_of, c.confidence.functional.not_a_measurement_of
        );
    }
    md
}

/// Attach the ledger to transfer records so another CraftBio app receives the
/// uncertainty, not only the sequence and score.
pub fn protein_design_transfers_with_evidence(
    campaign: &ProteinDesignCampaign,
    report: &MpnnRunReport,
    evidence: Option<&DesignEvidenceBundle>,
) -> Result<Vec<ProteinDesignTransfer>, String> {
    report
        .candidates
        .iter()
        .map(|candidate| {
            let mut transfer = protein_design_transfer(campaign, candidate, report)?;
            if let Some(bundle) = evidence
                && let Some(entry) = bundle
                    .candidates
                    .iter()
                    .find(|e| e.candidate_id == transfer.candidate_id)
            {
                transfer.confidence = Some(entry.confidence.clone());
                transfer.evidence_items = entry.evidence.clone();
                transfer.calibration = Some(entry.calibration.clone());
                transfer.falsifiers = entry.confidence.falsifiers.clone();
            }
            Ok(transfer)
        })
        .collect()
}

/// Write campaign, FASTA, transfer records and the evidence ledger together.
pub fn write_protein_design_bundle(
    out_dir: &Path,
    campaign: &ProteinDesignCampaign,
    report: Option<&MpnnRunReport>,
    evidence: Option<&DesignEvidenceBundle>,
) -> Result<ProteinDesignBundle, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let campaign_json = out_dir.join("campaign.json");
    let campaign_md = out_dir.join("campaign.md");
    write_text(
        &campaign_json,
        &serde_json::to_string_pretty(campaign).map_err(|e| e.to_string())?,
    )?;
    write_text(&campaign_md, &render_protein_design_markdown(campaign))?;
    let mut bundle = ProteinDesignBundle {
        campaign_json,
        campaign_md,
        ..Default::default()
    };
    if let Some(bundle_evidence) = evidence {
        write_evidence_bundle(out_dir, bundle_evidence)?;
    }
    let Some(report) = report else {
        return Ok(bundle);
    };
    let transfers = protein_design_transfers_with_evidence(campaign, report, evidence)?;
    if transfers.is_empty() {
        return Ok(bundle);
    }
    let mut fasta_text = String::new();
    for transfer in &transfers {
        fasta_text.push_str(&render_transfer_fasta(transfer));
        let path = out_dir.join(format!("{}.transfer.json", transfer.candidate_id));
        write_text(
            &path,
            &serde_json::to_string_pretty(transfer).map_err(|e| e.to_string())?,
        )?;
        bundle.transfers.push(path);
    }
    let fasta = out_dir.join("designs.fasta");
    write_text(&fasta, &fasta_text)?;
    bundle.fasta = Some(fasta);
    Ok(bundle)
}

/// Standalone `evidence.json` + `evidence.md` writer.
pub fn write_evidence_bundle(
    out_dir: &Path,
    bundle: &DesignEvidenceBundle,
) -> Result<(PathBuf, PathBuf), String> {
    let json = out_dir.join("evidence.json");
    let md = out_dir.join("evidence.md");
    write_text(
        &json,
        &serde_json::to_string_pretty(bundle).map_err(|e| e.to_string())?,
    )?;
    write_text(&md, &render_evidence_markdown(bundle))?;
    Ok((json, md))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn campaign() -> ProteinDesignCampaign {
        ProteinDesignCampaign {
            schema: "biomolcraft.protein-design-campaign.v1".to_string(),
            campaign_id: "PD-1".to_string(),
            goal: "enzyme".to_string(),
            strategy: "de_novo".to_string(),
            target_chains: vec!["A".to_string()],
            hotspots: vec!["A55".to_string()],
            fixed_positions: Vec::new(),
            candidate_budget: 2,
            stages: Vec::new(),
            filters: Vec::new(),
            evidence_requirements: Vec::new(),
            governance_notes: Vec::new(),
            caveats: vec!["computational hypothesis".to_string()],
            provenance: Vec::new(),
        }
    }

    fn report() -> MpnnRunReport {
        MpnnRunReport {
            engine: "ProteinMPNN".to_string(),
            input_pdb: "in.pdb".to_string(),
            native_sequence: "MKTAYIAKQRQISFVKSHFSRQLE".to_string(),
            design_chains: vec!['A'],
            mean_seq_recovery: 0.5,
            best_score: -1.0,
            elapsed_seconds: 0.1,
            fasta_path: "out.fa".to_string(),
            candidates: vec![
                MpnnDesignCandidate {
                    sample_id: 0,
                    header: ">c0".to_string(),
                    sequence: "MKTAYIAKQRQISFVKSHFSRQLE".to_string(),
                    score: -1.0,
                    global_score: -1.0,
                    seq_recovery: 0.5,
                    temperature: 0.1,
                    esm2_pll: None,
                },
                MpnnDesignCandidate {
                    sample_id: 1,
                    header: ">c1".to_string(),
                    sequence: "MKTAYIAKQRQISFVKSHFSRQLD".to_string(),
                    score: -0.5,
                    global_score: -0.5,
                    seq_recovery: 0.4,
                    temperature: 0.1,
                    esm2_pll: None,
                },
            ],
        }
    }

    #[test]
    fn decoys_are_deterministic_and_preserve_composition() {
        let native = "MKTAYIAKQRQISFVKSHFSRQLE";
        let a = shuffled_decoys(native, 8, 42);
        let b = shuffled_decoys(native, 8, 42);
        assert_eq!(a, b);
        assert_eq!(a.len(), 8);
        for d in &a {
            let count = |seq: &str, ch: char| seq.chars().filter(|c| *c == ch).count();
            for residue in "ACDEFGHIKLMNPQRSTVWY".chars() {
                assert_eq!(count(d, residue), count(native, residue));
            }
            assert_ne!(d, native);
        }
    }

    #[test]
    fn without_external_evidence_verdict_is_insufficient() {
        let rep = report();
        let calibration = build_calibration_report(&campaign(), &[&rep], 16, 42);
        let bundle = build_design_evidence_bundle(&campaign(), &calibration, &[]);
        assert!(
            bundle
                .candidates
                .iter()
                .all(|c| c.confidence.verdict == ConfidenceVerdict::InsufficientEvidence)
        );
        assert!(
            bundle
                .candidates
                .iter()
                .all(|c| c.confidence.functional.status == AxisStatus::Insufficient)
        );
        assert!(
            bundle
                .candidates
                .iter()
                .all(|c| !c.confidence.falsifiers.is_empty())
        );
        assert!(
            bundle
                .calibration
                .candidates
                .iter()
                .all(|c| (0.0..=1.0).contains(&c.score_percentile_in_pool))
        );
    }

    #[test]
    fn with_external_evidence_a_candidate_can_pass() {
        let rep = report();
        let calibration = build_calibration_report(&campaign(), &[&rep], 16, 42);
        let external = vec![
            ExternalEvidence {
                candidate_id: "sample-001".to_string(),
                item: EvidenceItem {
                    metric: "plddt".to_string(),
                    value: 0.82,
                    status: EvidenceStatus::Predicted,
                    source: "local fold predictor v1".to_string(),
                    interpretation: "predicted per-residue confidence".to_string(),
                },
            },
            ExternalEvidence {
                candidate_id: "sample-001".to_string(),
                item: EvidenceItem {
                    metric: "theozyme_rmsd".to_string(),
                    value: 0.2,
                    status: EvidenceStatus::Predicted,
                    source: "local geometry check v1".to_string(),
                    interpretation: "deviation from intended catalytic geometry".to_string(),
                },
            },
        ];
        let bundle = build_design_evidence_bundle(&campaign(), &calibration, &external);
        let first = &bundle.candidates[0];
        assert_eq!(
            first.confidence.verdict,
            ConfidenceVerdict::SufficientForShortlist
        );
        assert_eq!(first.confidence.fold.status, AxisStatus::Predicted);
        assert_eq!(first.confidence.functional.status, AxisStatus::Predicted);
        assert!(first.confidence.agreement_gap <= 0.35);
        let second = &bundle.candidates[1];
        assert_eq!(
            second.confidence.verdict,
            ConfidenceVerdict::InsufficientEvidence
        );
        let md = render_evidence_markdown(&bundle);
        assert!(md.contains("None is a measurement"));
        assert!(md.contains("Falsifiers"));
    }

    #[test]
    fn transfer_json_carries_evidence_and_round_trips() {
        let rep = report();
        let calibration = build_calibration_report(&campaign(), &[&rep], 16, 42);
        let bundle = build_design_evidence_bundle(&campaign(), &calibration, &[]);
        let transfers = protein_design_transfers_with_evidence(&campaign(), &rep, Some(&bundle))
            .expect("transfers");
        assert_eq!(transfers.len(), 2);
        assert!(transfers[0].confidence.is_some());
        assert_eq!(transfers[0].evidence_items.len(), 5);
        assert_eq!(
            transfers[0].falsifiers,
            transfers[0]
                .confidence
                .as_ref()
                .map_or_else(Vec::new, |c| c.falsifiers.clone())
        );
        let json = serde_json::to_string(&transfers[0]).expect("json");
        let decoded: ProteinDesignTransfer = serde_json::from_str(&json).expect("decode");
        assert_eq!(decoded.candidate_id, "sample-001");
        assert!(decoded.confidence.is_some());
    }

    #[test]
    fn legacy_transfer_json_without_evidence_still_decodes() {
        let legacy = r#"{"schema":"biomolcraft.protein-design-transfer.v1","design_id":"PD-1","candidate_id":"sample-001","goal":"enzyme","strategy":"de_novo","engine":"ProteinMPNN","chain":"A","sequence":"MKTAYIAKQRQISFVKSHFSRQLE","residue_count":24,"score":-1.0,"seq_recovery":0.5,"source_app":"biomolcraft","input_pdb":"in.pdb","fasta_path":"out.fa","caveats":[]}"#;
        let decoded: ProteinDesignTransfer =
            serde_json::from_str(legacy).expect("legacy transfer must decode");
        assert!(decoded.confidence.is_none());
        assert!(decoded.evidence_items.is_empty());
    }
}
