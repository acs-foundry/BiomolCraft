#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::expect_used))]

//! Unified Protein Design module for BiomolCraft.
//!
//! The module is a computational campaign planner and transfer layer, not a wet-lab
//! protocol. It follows the Lecture 12 framing: specify → generate → sequence →
//! predict/filter → shortlist → handoff. Every emitted sequence is a hypothesis that
//! still has to be measured; the module never claims catalytic or binding success.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use bio_interface::{MpnnDesignCandidate, MpnnRunReport};
use craftbio_scene::{
    ColorScheme, ProvenanceEntry, ProvenanceKind, RepresentationKind, SphereOverlay,
};
use craftbio_struct::Biomolecule;
use serde::{Deserialize, Serialize};

use crate::{ModuleExecutionOutput, run_antibody_module, run_enzyme_engineering_module};

pub const CAMPAIGN_SCHEMA: &str = "biomolcraft.protein-design-campaign.v1";
pub const TRANSFER_SCHEMA: &str = "biomolcraft.protein-design-transfer.v1";
const CANONICAL_AAS: &str = "ACDEFGHIKLMNPQRSTVWY";
const MIN_DESIGN_RESIDUES: usize = 10;
const MAX_DESIGN_RESIDUES: usize = 10_000;

/// Application-level goal. The distinction matters: binding interfaces are largely
/// designable, catalysis is not (transition-state stabilisation remains unreliable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProteinDesignGoal {
    Binder,
    Enzyme,
    Antibody,
    General,
}

impl ProteinDesignGoal {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Binder => "binder",
            Self::Enzyme => "enzyme",
            Self::Antibody => "antibody",
            Self::General => "general",
        }
    }

    #[must_use]
    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "binder" | "binding" | "ligand_binder" => Some(Self::Binder),
            "enzyme" | "catalysis" | "catalytic" => Some(Self::Enzyme),
            "antibody" | "antibodies" | "vhh" | "nanobody" => Some(Self::Antibody),
            "general" | "protein" | "other" => Some(Self::General),
            _ => None,
        }
    }

    #[must_use]
    pub fn evidence_requirements(self) -> Vec<&'static str> {
        match self {
            Self::Binder | Self::Antibody => vec![
                "Select an epitope/paratope and record buried surface area, shape complementarity and unsatisfied buried polar groups.",
                "Specificity is the hard part: a binder that also hits close relatives is not a useful result.",
                "Treat interface metrics and developability as computational filters, not as measured affinity.",
            ],
            Self::Enzyme => vec![
                "Define a theozyme: the intended relative geometry of catalytic groups and substrates.",
                "Proximity and orientation are designable; transition-state stabilisation is not reliably designable.",
                "Expect designed enzymes to start far slower than natural ones and to require iterative improvement; do not report activity from this artifact.",
            ],
            Self::General => vec![
                "Treat the intended fold as a hypothesis and check prediction confidence before shortlisting.",
                "Stability is a budget: function spends it, so track stability predictions alongside the intended change.",
                "Ask what the model was trained on, what it was validated against and what a wrong output would look like.",
            ],
        }
    }
}

/// Two strategies from Lecture 12. Redesign spends an existing folding budget;
/// de novo gains shape freedom but loses the guarantee that the fold exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProteinDesignStrategy {
    Redesign,
    DeNovo,
}

impl ProteinDesignStrategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Redesign => "redesign",
            Self::DeNovo => "de_novo",
        }
    }

    #[must_use]
    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "redesign" | "native" | "scaffold" => Some(Self::Redesign),
            "de_novo" | "denovo" | "from_scratch" | "generative" => Some(Self::DeNovo),
            _ => None,
        }
    }

    #[must_use]
    pub const fn generation_step(self) -> &'static str {
        match self {
            Self::Redesign => {
                "Keep the supplied scaffold; mutate/sequence-design locally instead of generating a new fold."
            }
            Self::DeNovo => {
                "Generate candidate backbones conditioned on the specified site or symmetry, then sequence them."
            }
        }
    }
}

/// Inputs required to plan a campaign. No field triggers a network download.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProteinDesignRequest {
    pub campaign_id: String,
    pub goal: ProteinDesignGoal,
    pub strategy: ProteinDesignStrategy,
    pub chains: Vec<char>,
    pub hotspots: Vec<String>,
    pub fixed_positions: Vec<String>,
    pub num_seqs: usize,
    pub sampling_temp: f64,
    pub omit_aas: String,
    pub seed: u64,
}

impl Default for ProteinDesignRequest {
    fn default() -> Self {
        Self {
            campaign_id: String::new(),
            goal: ProteinDesignGoal::General,
            strategy: ProteinDesignStrategy::Redesign,
            chains: Vec::new(),
            hotspots: Vec::new(),
            fixed_positions: Vec::new(),
            num_seqs: 8,
            sampling_temp: 0.1,
            omit_aas: "C".to_string(),
            seed: 42,
        }
    }
}

/// One step of the computational campaign. `status` is deliberately honest:
/// planning steps are `staged`, never `validated`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProteinDesignStage {
    pub id: String,
    pub title: String,
    pub status: String,
    pub detail: String,
}

/// Complete computational campaign plan plus its epistemic constraints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProteinDesignCampaign {
    pub schema: String,
    pub campaign_id: String,
    pub goal: String,
    pub strategy: String,
    pub target_chains: Vec<String>,
    pub hotspots: Vec<String>,
    pub fixed_positions: Vec<String>,
    pub candidate_budget: usize,
    pub stages: Vec<ProteinDesignStage>,
    pub filters: Vec<String>,
    pub evidence_requirements: Vec<String>,
    pub governance_notes: Vec<String>,
    pub caveats: Vec<String>,
    pub provenance: Vec<ProvenanceEntry>,
}

/// One candidate ready to move to another CraftBio app. The record is a composition
/// handoff; it does not assert that the sequence folds, binds or catalyses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProteinDesignTransfer {
    pub schema: String,
    pub design_id: String,
    pub candidate_id: String,
    pub goal: String,
    pub strategy: String,
    pub engine: String,
    pub chain: String,
    pub sequence: String,
    pub residue_count: usize,
    pub score: f64,
    pub seq_recovery: f64,
    pub source_app: String,
    pub input_pdb: String,
    pub fasta_path: String,
    pub caveats: Vec<String>,
}

/// Files produced by a bundle write. FASTA/transfer files are `None` when no
/// sequence-generating runtime or report was available.
#[derive(Debug, Clone, Default)]
pub struct ProteinDesignBundle {
    pub campaign_json: PathBuf,
    pub campaign_md: PathBuf,
    pub fasta: Option<PathBuf>,
    pub transfers: Vec<PathBuf>,
}

fn stage(id: &str, title: &str, status: &str, detail: impl Into<String>) -> ProteinDesignStage {
    ProteinDesignStage {
        id: id.to_string(),
        title: title.to_string(),
        status: status.to_string(),
        detail: detail.into(),
    }
}

fn safe_token(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "design".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalise and validate a designed amino-acid sequence.
///
/// Only the 20 ribosomal residues are accepted: the transfer layer must not silently
/// coerce ambiguous `X/B/Z/U` symbols or lose non-canonical chemistry in FASTA.
pub fn validate_protein_sequence(raw: &str) -> Result<String, String> {
    let sequence: String = raw
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if sequence.len() < MIN_DESIGN_RESIDUES {
        return Err(format!(
            "designed sequence is shorter than {MIN_DESIGN_RESIDUES} residues"
        ));
    }
    if sequence.len() > MAX_DESIGN_RESIDUES {
        return Err(format!(
            "designed sequence exceeds {MAX_DESIGN_RESIDUES} residues"
        ));
    }
    if let Some(bad) = sequence.chars().find(|c| !CANONICAL_AAS.contains(*c)) {
        return Err(format!(
            "non-canonical residue '{bad}' in designed sequence; use HELM/notation for modified residues"
        ));
    }
    Ok(sequence)
}

fn parse_chain_list(raw: &[String]) -> Result<Vec<char>, String> {
    let mut out = Vec::new();
    for token in raw {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let mut chars = token.chars();
        let Some(chain) = chars.next() else {
            continue;
        };
        if !chain.is_ascii_alphabetic() || chars.next().is_some() {
            return Err(format!("invalid chain token '{token}' (use A,B,C)"));
        }
        if !out.contains(&chain) {
            out.push(chain);
        }
    }
    Ok(out)
}

fn validate_hotspots(hotspots: &[String], chains: &[char]) -> Result<(), String> {
    for token in hotspots {
        let compact: String = token.chars().filter(|c| *c != ':').collect();
        let Some(chain) = compact.chars().next() else {
            return Err("empty hotspot token".to_string());
        };
        let digits: String = compact.chars().skip(1).collect();
        if !chain.is_ascii_alphabetic()
            || digits.is_empty()
            || !digits.chars().all(|c| c.is_ascii_digit())
        {
            return Err(format!("invalid hotspot '{token}' (use A55 or A:55)"));
        }
        if !chains.is_empty() && !chains.contains(&chain) {
            return Err(format!("hotspot chain '{chain}' is not in selected chains"));
        }
    }
    Ok(())
}

fn validate_fixed_positions(positions: &[String], chains: &[char]) -> Result<(), String> {
    for token in positions {
        let (chain, digits) = token
            .split_once(':')
            .ok_or_else(|| format!("invalid fixed position '{token}' (use A:55)"))?;
        let mut chain_chars = chain.chars();
        let Some(ch) = chain_chars.next() else {
            return Err(format!("invalid fixed position '{token}'"));
        };
        if chain_chars.next().is_some()
            || !ch.is_ascii_alphabetic()
            || digits.is_empty()
            || !digits.chars().all(|c| c.is_ascii_digit())
        {
            return Err(format!("invalid fixed position '{token}' (use A:55)"));
        }
        if !chains.is_empty() && !chains.contains(&ch) {
            return Err(format!(
                "fixed-position chain '{ch}' is not in selected chains"
            ));
        }
    }
    Ok(())
}

/// Build the campaign plan from the active structure and a request. Planning is
/// pure-Rust and offline; it does not download weights or launch external tools.
pub fn plan_protein_design_campaign(
    mol: &Biomolecule,
    req: &ProteinDesignRequest,
) -> Result<ProteinDesignCampaign, String> {
    let selected = if req.chains.is_empty() {
        mol.chains
            .iter()
            .filter(|ch| ch.sequence.chars().any(|c| CANONICAL_AAS.contains(c)))
            .map(|ch| ch.id)
            .collect()
    } else {
        parse_chain_list(&req.chains.iter().map(char::to_string).collect::<Vec<_>>())?
    };
    if selected.is_empty() {
        return Err("no protein chains available for protein design".to_string());
    }
    validate_hotspots(&req.hotspots, &selected)?;
    validate_fixed_positions(&req.fixed_positions, &selected)?;

    let campaign_id = if req.campaign_id.trim().is_empty() {
        format!("{}_protein_design", safe_token(&mol.id))
    } else {
        safe_token(req.campaign_id.trim())
    };
    let goal = req.goal;
    let strategy = req.strategy;
    let stages = vec![
        stage(
            "specify",
            "Specify the objective",
            "ready",
            format!(
                "Goal '{}' on chain(s) {:?}; strategy '{}'. A design remains a hypothesis until measured.",
                goal.as_str(),
                selected,
                strategy.as_str()
            ),
        ),
        stage(
            "generate",
            "Generate or reuse a backbone",
            "staged",
            strategy.generation_step(),
        ),
        stage(
            "sequence",
            "Assign sequence",
            "staged",
            format!(
                "Use `biomolcraft-cli design-seq` (ProteinMPNN/LigandMPNN) with {} candidates, temperature {:.2}, omit '{}', seed {}; fixed positions: {:?}.",
                req.num_seqs, req.sampling_temp, req.omit_aas, req.seed, req.fixed_positions
            ),
        ),
        stage(
            "predict_filter",
            "Predict and filter",
            "staged",
            "Use structure prediction as a filter (pLDDT/PAE and interface agreement), not as a generator. Positive ΔΔG is destabilising.",
        ),
        stage(
            "shortlist",
            "Shortlist",
            "staged",
            "Order the computation to reach a few tens of candidates at most; the laboratory decides the result.",
        ),
        stage(
            "handoff",
            "Compose handoff",
            "staged",
            "Export canonical-residue FASTA plus a transfer record for another CraftBio app. No synthesis or bench instructions are emitted.",
        ),
    ];
    let filters = vec![
        "Prediction confidence: keep high pLDDT and low PAE; record the cut-off and how many designs it removes.".to_string(),
        "Stability: positive ΔΔG is destabilising; treat stability as a budget spent by function.".to_string(),
        "Interface: buried surface area, shape complementarity and no unsatisfied buried polar groups.".to_string(),
        "Developability: flag liabilities before committing to a shortlist; do not equate a score with an experiment.".to_string(),
        "Energy functions carry roughly 1 kcal/mol error: an in-silico margin of that size is not a result.".to_string(),
    ];
    let governance = vec![
        "This artifact is a computational hypothesis, not a validated protein, a synthesis order or a wet-lab protocol.".to_string(),
        "Report every success rate with its denominator: designs generated, candidates ordered and candidates that expressed are different tasks.".to_string(),
        "Follow local biosafety review, containment and provider screening; declare what was made where required.".to_string(),
    ];
    let caveats = vec![
        "Transition-state stabilisation is not reliably designable; designed enzymes usually need iterative improvement.".to_string(),
        "Every filter discards some good designs along with bad ones; survivors are not proof of function.".to_string(),
        "FASTA preserves neither D/N-Me chemistry, cyclisation nor disulfides; use HELM/notation when those matter.".to_string(),
    ];

    Ok(ProteinDesignCampaign {
        schema: CAMPAIGN_SCHEMA.to_string(),
        campaign_id,
        goal: goal.as_str().to_string(),
        strategy: strategy.as_str().to_string(),
        target_chains: selected.iter().map(char::to_string).collect(),
        hotspots: req.hotspots.clone(),
        fixed_positions: req.fixed_positions.clone(),
        candidate_budget: req.num_seqs,
        stages,
        filters,
        evidence_requirements: goal
            .evidence_requirements()
            .into_iter()
            .map(str::to_string)
            .collect(),
        governance_notes: governance,
        caveats,
        provenance: vec![ProvenanceEntry {
            kind: ProvenanceKind::ComputationalPrediction,
            source_app: "biomolcraft::protein-design (offline DBTL planner)".to_string(),
            summary: format!(
                "Planned {} campaign on {:?} using {} strategy; no runtime was launched.",
                goal.as_str(),
                selected,
                strategy.as_str()
            ),
        }],
    })
}

/// Render the campaign plan as Markdown, including its epistemic limits.
#[must_use]
pub fn render_protein_design_markdown(campaign: &ProteinDesignCampaign) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Protein Design Campaign — {}", campaign.campaign_id);
    let _ = writeln!(
        md,
        "\n- **Goal:** `{}`\n- **Strategy:** `{}`\n- **Target chains:** {:?}\n- **Candidate budget:** {}",
        campaign.goal, campaign.strategy, campaign.target_chains, campaign.candidate_budget
    );
    md.push_str("\n## Computational route\n\n");
    for s in &campaign.stages {
        let _ = writeln!(
            md,
            "{}. **{}** — `{}`\n   {}",
            s.id, s.title, s.status, s.detail
        );
    }
    md.push_str("\n## Filters before shortlist\n\n");
    for f in &campaign.filters {
        let _ = writeln!(md, "- {f}");
    }
    md.push_str("\n## Goal-specific evidence to demand\n\n");
    for e in &campaign.evidence_requirements {
        let _ = writeln!(md, "- {e}");
    }
    md.push_str("\n## Interpretation and governance\n\n");
    for g in &campaign.governance_notes {
        let _ = writeln!(md, "- {g}");
    }
    for c in &campaign.caveats {
        let _ = writeln!(md, "- **Caveat:** {c}");
    }
    md
}

/// Execute the module against the active structure: plan the campaign and attach
/// goal-relevant 3D overlays. Existing enzyme/antibody audits are reused, never
/// reimplemented, and their failure is downgraded to a note rather than a crash.
pub fn run_protein_design_module(
    mol: &Biomolecule,
    req: &ProteinDesignRequest,
) -> Result<(ModuleExecutionOutput, ProteinDesignCampaign), String> {
    let campaign = plan_protein_design_campaign(mol, req)?;
    let mut highlights = std::collections::HashMap::new();
    let mut spheres: Vec<SphereOverlay> = Vec::new();

    for token in &campaign.hotspots {
        let compact: String = token.chars().filter(|c| *c != ':').collect();
        let Some(chain) = compact.chars().next() else {
            continue;
        };
        let digits: String = compact.chars().skip(1).collect();
        let Ok(res_seq) = digits.parse::<i32>() else {
            continue;
        };
        if let Some(ch) = mol.chain(chain)
            && let Some(res) = ch.residues.iter().find(|r| r.res_seq == res_seq)
        {
            highlights.insert((chain, res_seq), [0.98, 0.22, 0.38]);
            if let Some(gi) = res.guide_idx {
                spheres.push(SphereOverlay {
                    label: format!("Design site {token}"),
                    category: "Protein Design Site".to_string(),
                    coords: mol.atoms[gi].coords,
                    radius_a: 1.55,
                    rgba: [0.98, 0.28, 0.36, 0.74],
                });
            }
        }
    }

    let mut summary = render_protein_design_markdown(&campaign);
    match req.goal {
        ProteinDesignGoal::Enzyme => {
            let (vis, _) = run_enzyme_engineering_module(mol);
            summary.push_str("\n\n## Active-site audit (supporting evidence)\n\n");
            summary.push_str(&vis.summary_markdown);
            highlights.extend(vis.residue_highlights);
            spheres.extend(vis.sphere_overlays);
        }
        ProteinDesignGoal::Antibody => match run_antibody_module(mol, None, None) {
            Ok(bundle) => {
                summary.push_str("\n\n## Antibody/VHH audit (supporting evidence)\n\n");
                summary.push_str(&bundle.visual.summary_markdown);
                highlights.extend(bundle.visual.residue_highlights);
                spheres.extend(bundle.visual.sphere_overlays);
            }
            Err(e) => {
                let _ = writeln!(
                    summary,
                    "\n\n## Antibody/VHH audit\n\nNot available for the active structure: {e}"
                );
            }
        },
        ProteinDesignGoal::Binder | ProteinDesignGoal::General => {}
    }

    let vis = ModuleExecutionOutput {
        module_name: "Protein Design (DBTL)".to_string(),
        recommended_repr: Some(RepresentationKind::Cartoon),
        recommended_color: Some(ColorScheme::Chain),
        residue_highlights: highlights,
        sphere_overlays: spheres,
        line_overlays: Vec::new(),
        summary_markdown: summary,
        provenance: campaign.provenance.clone(),
    };
    Ok((vis, campaign))
}

/// Convert one ProteinMPNN candidate into a transferable record.
pub fn protein_design_transfer(
    campaign: &ProteinDesignCampaign,
    candidate: &MpnnDesignCandidate,
    report: &MpnnRunReport,
) -> Result<ProteinDesignTransfer, String> {
    let sequence = validate_protein_sequence(&candidate.sequence)?;
    let residue_count = sequence.len();
    let candidate_id = format!("sample-{:03}", candidate.sample_id + 1);
    let chain = campaign
        .target_chains
        .first()
        .cloned()
        .unwrap_or_else(|| "A".to_string());
    Ok(ProteinDesignTransfer {
        schema: TRANSFER_SCHEMA.to_string(),
        design_id: campaign.campaign_id.clone(),
        candidate_id: candidate_id.clone(),
        goal: campaign.goal.clone(),
        strategy: campaign.strategy.clone(),
        engine: report.engine.clone(),
        chain,
        sequence,
        residue_count,
        score: candidate.score,
        seq_recovery: candidate.seq_recovery,
        source_app: "biomolcraft".to_string(),
        input_pdb: report.input_pdb.clone(),
        fasta_path: report.fasta_path.clone(),
        caveats: vec![
            "Computational candidate; folding, binding and activity are unvalidated.".to_string(),
            "Canonical residues only; modifications require HELM/notation.".to_string(),
        ],
    })
}

/// Convert all report candidates into transfer records, keeping original order.
pub fn protein_design_transfers(
    campaign: &ProteinDesignCampaign,
    report: &MpnnRunReport,
) -> Result<Vec<ProteinDesignTransfer>, String> {
    report
        .candidates
        .iter()
        .map(|c| protein_design_transfer(campaign, c, report))
        .collect()
}

/// One-record FASTA suitable for Craft Link `record <payload>` handoff.
#[must_use]
pub fn render_transfer_fasta(transfer: &ProteinDesignTransfer) -> String {
    let accession = format!(
        "{}_{}",
        safe_token(&transfer.design_id),
        safe_token(&transfer.candidate_id)
    );
    format!(
        ">{} goal={} strategy={} engine={} chain={} residues={} score={:.4} source_app={}\n{}\n",
        accession,
        transfer.goal,
        transfer.strategy,
        safe_token(&transfer.engine),
        safe_token(&transfer.chain),
        transfer.residue_count,
        transfer.score,
        transfer.source_app,
        transfer.sequence
    )
}

fn write_text(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, text).map_err(|e| e.to_string())
}

/// Write a complete campaign bundle. Sequence artifacts are written only when a
/// locally available report/runtime supplied real candidates.
pub fn write_protein_design_bundle(
    out_dir: &Path,
    campaign: &ProteinDesignCampaign,
    report: Option<&MpnnRunReport>,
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
    let Some(report) = report else {
        return Ok(bundle);
    };
    let transfers = protein_design_transfers(campaign, report)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn transfer() -> ProteinDesignTransfer {
        ProteinDesignTransfer {
            schema: TRANSFER_SCHEMA.to_string(),
            design_id: "PD-1".to_string(),
            candidate_id: "sample-001".to_string(),
            goal: "enzyme".to_string(),
            strategy: "de_novo".to_string(),
            engine: "ProteinMPNN".to_string(),
            chain: "A".to_string(),
            sequence: "MKTAYIAKQRQISFVKSHFSRQLE".to_string(),
            residue_count: 24,
            score: -1.25,
            seq_recovery: 0.42,
            source_app: "biomolcraft".to_string(),
            input_pdb: "in.pdb".to_string(),
            fasta_path: "out/seqs/design.fa".to_string(),
            caveats: Vec::new(),
        }
    }

    #[test]
    fn validates_canonical_design_sequences() {
        assert!(validate_protein_sequence("mkta yiaqrs").is_ok());
        assert!(validate_protein_sequence("MKTAYIAQRX").is_err());
        assert!(validate_protein_sequence("MK").is_err());
    }

    #[test]
    fn transfer_fasta_is_single_record_and_parsable_header() {
        let fasta = render_transfer_fasta(&transfer());
        assert_eq!(fasta.lines().filter(|l| l.starts_with('>')).count(), 1);
        let header = fasta.lines().next().unwrap_or("");
        assert!(header.starts_with(">PD-1_sample-001 "));
        assert!(header.contains("goal=enzyme"));
        assert!(header.contains("source_app=biomolcraft"));
    }

    #[test]
    fn markdown_states_catalysis_limit_and_governance() {
        let campaign = ProteinDesignCampaign {
            schema: CAMPAIGN_SCHEMA.to_string(),
            campaign_id: "PD-1".to_string(),
            goal: "enzyme".to_string(),
            strategy: "de_novo".to_string(),
            target_chains: vec!["A".to_string()],
            hotspots: vec!["A55".to_string()],
            fixed_positions: Vec::new(),
            candidate_budget: 8,
            stages: Vec::new(),
            filters: Vec::new(),
            evidence_requirements: ProteinDesignGoal::Enzyme
                .evidence_requirements()
                .into_iter()
                .map(str::to_string)
                .collect(),
            governance_notes: vec!["computational hypothesis".to_string()],
            caveats: vec!["transition-state stabilisation".to_string()],
            provenance: Vec::new(),
        };
        let md = render_protein_design_markdown(&campaign);
        assert!(md.contains("transition-state stabilisation"));
        assert!(md.contains("computational hypothesis"));
    }

    #[test]
    fn rejects_unknown_goal_and_strategy() {
        assert!(ProteinDesignGoal::from_str_lossy("toxin").is_none());
        assert!(ProteinDesignStrategy::from_str_lossy("magic").is_none());
        assert_eq!(
            ProteinDesignStrategy::from_str_lossy("de novo"),
            Some(ProteinDesignStrategy::DeNovo)
        );
    }

    #[test]
    fn rejects_extended_and_oversized_design_sequences() {
        for residue in ['B', 'Z', 'U', 'J', 'O', 'X'] {
            let seq = format!("MKTAYIAKQRQISFVKSHFSR{residue}LE");
            assert!(
                validate_protein_sequence(&seq).is_err(),
                "{residue} must be rejected"
            );
        }
        let too_long = "A".repeat(MAX_DESIGN_RESIDUES + 1);
        assert!(validate_protein_sequence(&too_long).is_err());
    }

    #[test]
    fn transfer_json_round_trip_preserves_identity() {
        let original = transfer();
        let json = serde_json::to_string(&original).unwrap_or_default();
        let decoded: ProteinDesignTransfer =
            serde_json::from_str(&json).expect("transfer JSON round trip");
        assert_eq!(decoded.schema, TRANSFER_SCHEMA);
        assert_eq!(decoded.design_id, original.design_id);
        assert_eq!(decoded.sequence, original.sequence);
        assert_eq!(decoded.source_app, "biomolcraft");
        assert!(decoded.caveats.iter().all(|c| !c.is_empty()));
    }
}
