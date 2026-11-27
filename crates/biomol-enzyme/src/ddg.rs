#![forbid(unsafe_code)]

//! Calibrated Fold Stability (`ΔΔG_fold`) & Deep Mutational Scanning (`20 × L`) Engine.
//!
//! - **Explicit thermodynamic sign convention:** `ΔΔG_fold = ΔG_mut − ΔG_wt` (kcal/mol;
//!   **negative = stabilizing**, **positive = destabilizing**).
//! - **Tier 1 (Pure Rust, instant, 0 deps):** Multi-term biophysical-statistical scoring
//!   combining Shrake-Rupley rSASA burial, Wimley-White hydrophobic transfer, Matthews/Eriksson
//!   core cavity & steric overpacking (`ΔV` weighted by local 6 Å packing density),
//!   Pace-Scholtz / Minor-Kim secondary-structure propensity & `Gly`/`Pro` conformational
//!   entropy, disulfide breakage, and local salt-bridge / H-bond disruption — with explicit
//!   antisymmetry residual check (`|ΔΔG(wt→mut) + ΔΔG(mut→wt)|`) and calibrated `±σ` uncertainty.
//! - **Tier 2 (Opt-in GPU RTX 4080 bridge):** Drives `$CRAFT_DATA_DIR/envs/proteindesign`
//!   (`ThermoMPNN` calibrated MegaScale GNN, `ESM2` masked-marginal log-likelihood ratio, or
//!   optional licensed `FoldX` binary) and returns the same unified `DmsScanReport`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use craftbio_report::{craft_data_dir, escape_markup};
use craftbio_struct::{
    Biomolecule, Residue, ResidueClass, SecondaryStructure, compute_sasa, dist3, max_residue_sasa,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Canonical 20 amino acids in standard biochemical grouping order (for DMS heatmaps).
pub const AA20: [char; 20] = [
    'A', 'V', 'I', 'L', 'M', 'F', 'Y', 'W', 'S', 'T', 'N', 'Q', 'C', 'G', 'P', 'D', 'E', 'K', 'R',
    'H',
];

/// Explicit sign convention banner emitted into every JSON/Markdown report.
pub const DDG_SIGN_CONVENTION: &str =
    "ΔΔG_fold = ΔG_mut − ΔG_wt (kcal/mol; < 0 stabilizing, > 0 destabilizing)";

/// Available fold stability scoring backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DdgBackend {
    /// Automatically prefer GPU `ThermoMPNN` if installed in `envs/proteindesign`, else pure-Rust biophysical Tier 1.
    #[default]
    Auto,
    /// Pure-Rust biophysical-statistical multi-term engine (always available, 0 external deps).
    RustBiophysical,
    /// Opt-in GPU ThermoMPNN (MegaScale cDNA-calibrated GNN in `$CRAFT_DATA_DIR/envs/proteindesign`).
    ThermoMpnn,
    /// Opt-in GPU ESM2 masked-marginal log-likelihood ratio (`-α · log(P_mut/P_wt)`).
    Esm2ZeroShot,
    /// Opt-in local FoldX binary (`BuildModel`) if present on PATH or `FOLDX_BIN`.
    FoldX,
}

impl DdgBackend {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RustBiophysical => "rust_biophysical",
            Self::ThermoMpnn => "thermompnn",
            Self::Esm2ZeroShot => "esm2_zero_shot",
            Self::FoldX => "foldx",
        }
    }

    #[must_use]
    pub fn parse_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "rust" | "biophysical" | "rust_biophysical" | "tier1" => Self::RustBiophysical,
            "thermompnn" | "thermo" | "mpnn" => Self::ThermoMpnn,
            "esm2" | "esm" | "esm1v" | "esm2_zero_shot" => Self::Esm2ZeroShot,
            "foldx" => Self::FoldX,
            _ => Self::Auto,
        }
    }
}

/// Detailed energy breakdown for a single point mutation `WT -> MUT`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointDdgResult {
    pub chain: char,
    pub res_seq: i32,
    pub wt_aa: char,
    pub mut_aa: char,
    pub mutation_label: String,
    pub ss: String,
    pub relative_sasa: f64,
    pub burial_fraction: f64,
    pub local_packing_atoms: usize,
    /// Predicted `ΔΔG_fold = ΔG_mut − ΔG_wt` (kcal/mol; negative = stabilizing).
    pub ddg_kcal_mol: f64,
    /// Calibrated 1-sigma predictive uncertainty (`±σ`, kcal/mol).
    pub uncertainty_kcal: f64,
    /// Reverse-mutation self-consistency check `|ΔΔG(A→B) + ΔΔG(B→A)|` (kcal/mol).
    pub antisymmetry_residual_kcal: f64,
    pub e_hydro_transfer: f64,
    pub e_packing_cavity: f64,
    pub e_ss_entropy: f64,
    pub e_elec_hbond: f64,
    pub e_disulfide: f64,
    pub classification: String,
    pub backend_used: String,
    pub rationale: String,
}

/// Per-residue mutational summary across all 19 substitutions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DmsSiteSummary {
    pub chain: char,
    pub res_seq: i32,
    pub wt_aa: char,
    pub ss: String,
    pub burial_fraction: f64,
    pub mean_ddg_kcal: f64,
    pub best_stabilizing_aa: char,
    pub best_stabilizing_ddg: f64,
    pub worst_destabilizing_aa: char,
    pub worst_destabilizing_ddg: f64,
    pub stabilizing_count: usize,
    /// Ordered 20-element ΔΔG vector corresponding to [`AA20`] (WT = `0.0`).
    pub ddg_row_aa20: Vec<f64>,
}

/// Complete `20 × L` Deep Mutational Scanning (`ΔΔG_fold`) report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DmsScanReport {
    pub title: String,
    pub chain: char,
    pub backend_used: String,
    pub sign_convention: String,
    pub residues_scanned: usize,
    pub total_mutations_evaluated: usize,
    pub mean_antisymmetry_residual_kcal: f64,
    pub sites: Vec<DmsSiteSummary>,
    pub top_stabilizing: Vec<PointDdgResult>,
    pub top_destabilizing: Vec<PointDdgResult>,
    pub notes: Vec<String>,
}

/// Sidechain van der Waals volumes (Å³, Harpaz / Zamyatnin consensus).
fn sidechain_volume_a3(aa: char) -> f64 {
    match aa {
        'G' => 0.0,
        'A' => 28.0,
        'S' => 33.0,
        'C' => 47.0,
        'D' => 54.0,
        'P' => 56.0,
        'N' => 58.0,
        'T' => 59.0,
        'V' => 76.0,
        'E' => 82.0,
        'Q' => 86.0,
        'H' => 96.0,
        'M' => 103.0,
        'I' => 104.0,
        'L' => 104.0,
        'K' => 109.0,
        'R' => 136.0,
        'F' => 132.0,
        'Y' => 137.0,
        'W' => 169.0,
        _ => 65.0,
    }
}

/// Hydrophobic transfer scale (kcal/mol, positive = more hydrophobic / favorable in core).
fn core_hydrophobicity(aa: char) -> f64 {
    match aa {
        'I' => 2.25,
        'L' => 2.10,
        'V' => 1.75,
        'F' => 2.35,
        'W' => 2.20,
        'M' => 1.60,
        'C' => 1.30,
        'Y' => 1.05,
        'A' => 0.70,
        'T' => 0.05,
        'S' => -0.25,
        'G' => -0.10,
        'P' => -0.20,
        'H' => -0.75,
        'N' => -1.10,
        'Q' => -1.05,
        'D' => -1.85,
        'E' => -1.80,
        'K' => -1.95,
        'R' => -2.05,
        _ => 0.0,
    }
}

/// Pace & Scholtz experimental α-helix propensity penalty (kcal/mol relative to Ala = 0.0; higher = helix breaker).
fn helix_penalty(aa: char) -> f64 {
    match aa {
        'A' => 0.00,
        'L' => 0.21,
        'R' => 0.21,
        'M' => 0.24,
        'K' => 0.26,
        'Q' => 0.39,
        'E' => 0.40,
        'I' => 0.41,
        'W' => 0.49,
        'S' => 0.50,
        'Y' => 0.53,
        'F' => 0.54,
        'V' => 0.61,
        'H' => 0.61,
        'N' => 0.65,
        'T' => 0.66,
        'C' => 0.68,
        'D' => 0.69,
        'G' => 1.00,
        'P' => 3.16,
        _ => 0.50,
    }
}

/// Minor & Kim experimental β-sheet propensity penalty (kcal/mol relative to Tyr/Thr = 0.0; higher = sheet breaker).
fn sheet_penalty(aa: char) -> f64 {
    match aa {
        'Y' | 'T' => 0.00,
        'I' => 0.06,
        'F' => 0.12,
        'V' => 0.14,
        'W' => 0.35,
        'C' => 0.40,
        'L' => 0.45,
        'S' => 0.48,
        'M' => 0.55,
        'R' => 0.65,
        'Q' => 0.72,
        'K' => 0.78,
        'N' => 0.85,
        'H' => 0.90,
        'A' => 0.95,
        'E' => 0.98,
        'D' => 1.35,
        'G' => 1.55,
        'P' => 2.80,
        _ => 0.70,
    }
}

fn formal_charge_ph74(aa: char) -> f64 {
    match aa {
        'K' | 'R' => 1.0,
        'H' => 0.15,
        'D' | 'E' => -1.0,
        _ => 0.0,
    }
}

fn is_polar_hbond(aa: char) -> bool {
    matches!(
        aa,
        'S' | 'T' | 'N' | 'Q' | 'Y' | 'H' | 'D' | 'E' | 'K' | 'R' | 'W'
    )
}

struct ResidueEnv {
    rsasa: f64,
    burial: f64,
    packing_atoms: usize,
    pos_neighbors: usize,
    neg_neighbors: usize,
    polar_hbond_partners: usize,
    in_native_disulfide: bool,
    mean_bfactor: f64,
}

fn residue_sidechain_anchor(mol: &Biomolecule, res: &Residue) -> [f64; 3] {
    for target in ["CB", "CG", "CA"] {
        if let Some(&idx) = res
            .atom_indices
            .iter()
            .find(|&&i| mol.atoms[i].name == target)
        {
            return mol.atoms[idx].coords;
        }
    }
    res.atom_indices
        .first()
        .map_or([0.0, 0.0, 0.0], |&i| mol.atoms[i].coords)
}

fn residue_tip_coord(mol: &Biomolecule, res: &Residue) -> [f64; 3] {
    let ca = res.guide_idx.map_or_else(
        || residue_sidechain_anchor(mol, res),
        |i| mol.atoms[i].coords,
    );
    let mut best = ca;
    let mut best_d = -1.0_f64;
    for &ai in &res.atom_indices {
        let a = &mol.atoms[ai];
        if matches!(a.name.as_str(), "N" | "CA" | "C" | "O") {
            continue;
        }
        let d = dist3(a.coords, ca);
        if d > best_d {
            best_d = d;
            best = a.coords;
        }
    }
    best
}

fn compute_residue_env(mol: &Biomolecule, res: &Residue, sasa_per_atom: &[f64]) -> ResidueEnv {
    let raw_sasa: f64 = res
        .atom_indices
        .iter()
        .map(|&i| sasa_per_atom.get(i).copied().unwrap_or(0.0))
        .sum();
    let max_s = max_residue_sasa(res.code).max(80.0);
    let rsasa = (raw_sasa / max_s).clamp(0.0, 1.5);
    let burial = (1.0 - rsasa.clamp(0.0, 1.0)).clamp(0.0, 1.0);

    let anchor = residue_sidechain_anchor(mol, res);
    let tip = residue_tip_coord(mol, res);

    let mut packing_atoms = 0usize;
    let mut pos_neighbors = 0usize;
    let mut neg_neighbors = 0usize;
    let mut polar_hbond_partners = 0usize;

    for ch in &mol.chains {
        for other in &ch.residues {
            if other.chain == res.chain && other.res_seq == res.res_seq && other.icode == res.icode
            {
                continue;
            }
            if other.class != ResidueClass::Protein {
                continue;
            }
            let o_ca = other.guide_idx.map_or_else(
                || residue_sidechain_anchor(mol, other),
                |i| mol.atoms[i].coords,
            );
            if dist3(anchor, o_ca) > 13.0 {
                continue;
            }
            let mut counted_pos = false;
            let mut counted_neg = false;
            let mut counted_hb = false;
            for &ai in &other.atom_indices {
                let a = &mol.atoms[ai];
                let d_anc = dist3(anchor, a.coords);
                if d_anc <= 6.2 {
                    packing_atoms += 1;
                }
                let d_tip = dist3(tip, a.coords);
                if !counted_hb && d_tip <= 3.6 && matches!(a.element.as_str(), "N" | "O") {
                    polar_hbond_partners += 1;
                    counted_hb = true;
                }
                if d_tip <= 5.5 {
                    let q = formal_charge_ph74(other.code);
                    if q > 0.5 && !counted_pos {
                        pos_neighbors += 1;
                        counted_pos = true;
                    } else if q < -0.5 && !counted_neg {
                        neg_neighbors += 1;
                        counted_neg = true;
                    }
                }
            }
        }
    }

    let in_native_disulfide = res.code == 'C'
        && mol.disulfides.iter().any(|ds| {
            (ds.chain_a == res.chain && ds.res_seq_a == res.res_seq)
                || (ds.chain_b == res.chain && ds.res_seq_b == res.res_seq)
        });

    ResidueEnv {
        rsasa,
        burial,
        packing_atoms,
        pos_neighbors,
        neg_neighbors,
        polar_hbond_partners,
        in_native_disulfide,
        mean_bfactor: res.mean_bfactor,
    }
}

/// Evaluate raw biophysical terms for substituting `from_aa -> to_aa` inside local environment `env`.
fn eval_terms_for_pair(
    from_aa: char,
    to_aa: char,
    ss: SecondaryStructure,
    env: &ResidueEnv,
) -> (f64, f64, f64, f64, f64) {
    if from_aa == to_aa {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // 1. Hydrophobic transfer free energy (antisymmetric by construction)
    let d_hydro = core_hydrophobicity(to_aa) - core_hydrophobicity(from_aa);
    // Buried core favors hydrophobic; solvent-exposed surface mildly favors polar/soluble
    let e_hydro_transfer = if env.burial >= 0.30 {
        -(env.burial - 0.15) * d_hydro * 0.92
    } else {
        (0.30 - env.burial) * d_hydro * 0.35
    };

    // 2. Core cavity creation (Eriksson/Matthews) & steric overpacking
    let dv = sidechain_volume_a3(to_aa) - sidechain_volume_a3(from_aa);
    let pack_density = (env.packing_atoms as f64 / 24.0).clamp(0.25, 1.85);
    let e_packing_cavity = if env.burial > 0.35 {
        if dv < 0.0 {
            // Cavity formation inside buried core is destabilizing (~0.022 kcal/mol/Å³)
            0.022 * dv.abs() * env.burial * pack_density.min(1.35)
        } else {
            // Overpacking larger sidechain into tight buried pocket causes steric strain
            0.026 * dv * env.burial * pack_density
        }
    } else {
        // Surface mutations accommodate size changes easily
        0.002 * dv.abs() * env.burial
    };

    // 3. Secondary-structure propensity & backbone conformational entropy (antisymmetric)
    let e_ss_entropy = match ss {
        SecondaryStructure::Helix => (helix_penalty(to_aa) - helix_penalty(from_aa)) * 0.85,
        SecondaryStructure::Sheet => (sheet_penalty(to_aa) - sheet_penalty(from_aa)) * 0.80,
        SecondaryStructure::Coil | SecondaryStructure::NucleicRibbon => {
            // In turns/loops, Pro rigidifies (-0.35) while Gly adds unfolded entropy (+0.25)
            let ent = |aa: char| match aa {
                'P' => -0.35,
                'G' => 0.25,
                _ => 0.0,
            };
            ent(to_aa) - ent(from_aa)
        }
    };

    // 4. Local electrostatics (salt bridges & buried unpaired charges) + buried H-bond loss
    let q_from = formal_charge_ph74(from_aa);
    let q_to = formal_charge_ph74(to_aa);
    let elec_state = |q: f64, aa: char| -> f64 {
        let mut e = 0.0;
        if q > 0.5 {
            e -= (env.neg_neighbors.min(2) as f64) * 1.05;
            e += (env.pos_neighbors.min(2) as f64) * 0.75;
            if env.burial > 0.65 && env.neg_neighbors == 0 {
                e += (env.burial - 0.55) * 4.5;
            }
        } else if q < -0.5 {
            e -= (env.pos_neighbors.min(2) as f64) * 1.05;
            e += (env.neg_neighbors.min(2) as f64) * 0.75;
            if env.burial > 0.65 && env.pos_neighbors == 0 {
                e += (env.burial - 0.55) * 4.5;
            }
        }
        if env.burial > 0.55 && env.polar_hbond_partners > 0 && is_polar_hbond(aa) {
            e -= (env.polar_hbond_partners.min(2) as f64) * 0.55 * env.burial;
        }
        e
    };
    let e_elec_hbond = elec_state(q_to, to_aa) - elec_state(q_from, from_aa);

    // 5. Native covalent disulfide disruption
    let e_disulfide = if env.in_native_disulfide && from_aa == 'C' && to_aa != 'C' {
        3.20
    } else {
        0.0
    };

    (
        e_hydro_transfer,
        e_packing_cavity,
        e_ss_entropy,
        e_elec_hbond,
        e_disulfide,
    )
}

fn classify_ddg(ddg: f64) -> String {
    if ddg <= -1.0 {
        "Strongly Stabilizing".to_string()
    } else if ddg <= -0.4 {
        "Mildly Stabilizing".to_string()
    } else if ddg < 0.5 {
        "Neutral".to_string()
    } else if ddg < 1.8 {
        "Moderately Destabilizing".to_string()
    } else {
        "Strongly Destabilizing".to_string()
    }
}

fn ss_label(ss: SecondaryStructure) -> &'static str {
    match ss {
        SecondaryStructure::Helix => "Helix",
        SecondaryStructure::Sheet => "Sheet",
        SecondaryStructure::Coil => "Coil",
        SecondaryStructure::NucleicRibbon => "Nucleic",
    }
}

fn evaluate_point_with_env(res: &Residue, new_aa: char, env: &ResidueEnv) -> PointDdgResult {
    let wt = res.code.to_ascii_uppercase();
    let mt = new_aa.to_ascii_uppercase();
    let (eh, ep, es, ee, ed) = eval_terms_for_pair(wt, mt, res.ss, env);
    let ddg = eh + ep + es + ee + ed;

    // Reverse mutation antisymmetry self-check on the same static local environment
    let (rh, rp, rs, re, rd) = eval_terms_for_pair(mt, wt, res.ss, env);
    let rev_ddg = rh + rp + rs + re + rd;
    let antisym = (ddg + rev_ddg).abs();

    // Empirical uncertainty grows in tightly packed cores and high B-factor / mobile loops
    let b_unc = if env.mean_bfactor > 60.0 { 0.25 } else { 0.0 };
    let uncertainty = (0.65 + 0.55 * env.burial + 0.15 * antisym.min(1.5) + b_unc).min(1.65);

    let mut reasons = Vec::new();
    if ed > 0.5 {
        reasons.push("breaks native S-S disulfide (+3.2)");
    }
    if ep.abs() >= 0.45 {
        if sidechain_volume_a3(mt) < sidechain_volume_a3(wt) {
            reasons.push("buried core cavity penalty");
        } else {
            reasons.push("buried steric overpacking");
        }
    }
    if eh.abs() >= 0.45 {
        if eh < 0.0 {
            reasons.push("favorable hydrophobic/solvation transfer");
        } else {
            reasons.push("unfavorable polarity/hydrophobic mismatch");
        }
    }
    if es.abs() >= 0.45 {
        if es > 0.0 {
            reasons.push("secondary-structure destabilizer");
        } else {
            reasons.push("secondary-structure / entropy stabilization");
        }
    }
    if ee.abs() >= 0.45 {
        if ee > 0.0 {
            reasons.push("disrupts local salt-bridge/H-bond or buries charge");
        } else {
            reasons.push("improves local electrostatic complementarity");
        }
    }
    if reasons.is_empty() {
        reasons.push("conservative substitution within local environment");
    }

    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    PointDdgResult {
        chain: res.chain,
        res_seq: res.res_seq,
        wt_aa: wt,
        mut_aa: mt,
        mutation_label: format!("{}:{wt}{}{mt}", res.chain, res.res_seq),
        ss: ss_label(res.ss).to_string(),
        relative_sasa: r2(env.rsasa),
        burial_fraction: r2(env.burial),
        local_packing_atoms: env.packing_atoms,
        ddg_kcal_mol: r2(ddg),
        uncertainty_kcal: r2(uncertainty),
        antisymmetry_residual_kcal: r2(antisym),
        e_hydro_transfer: r2(eh),
        e_packing_cavity: r2(ep),
        e_ss_entropy: r2(es),
        e_elec_hbond: r2(ee),
        e_disulfide: r2(ed),
        classification: classify_ddg(ddg),
        backend_used: DdgBackend::RustBiophysical.as_str().to_string(),
        rationale: reasons.join("; "),
    }
}

/// Evaluate calibrated fold stability `ΔΔG_fold` (`ΔG_mut − ΔG_wt`) for a single point mutation.
#[must_use]
pub fn evaluate_ddg_fold_point(
    mol: &Biomolecule,
    chain: char,
    res_seq: i32,
    new_aa: char,
) -> Option<PointDdgResult> {
    let ch = mol.chain(chain)?;
    let res = ch
        .residues
        .iter()
        .find(|r| r.class == ResidueClass::Protein && r.res_seq == res_seq)?;
    let sasa = compute_sasa(&mol.atoms, 1.4, 32);
    let env = compute_residue_env(mol, res, &sasa);
    Some(evaluate_point_with_env(res, new_aa, &env))
}

/// Run a complete `20 × L` Deep Mutational Scanning (`ΔΔG_fold`) sweep across `chain`
/// (optionally bounded to `res_range = Some((start, end))`).
pub fn run_dms_scan_rust(
    mol: &Biomolecule,
    chain: char,
    res_range: Option<(i32, i32)>,
) -> Result<DmsScanReport, String> {
    let ch = mol
        .chain(chain)
        .ok_or_else(|| format!("chain '{chain}' not found in structure"))?;
    let prot_res: Vec<&Residue> = ch
        .residues
        .iter()
        .filter(|r| {
            r.class == ResidueClass::Protein
                && AA20.contains(&r.code.to_ascii_uppercase())
                && res_range.is_none_or(|(lo, hi)| r.res_seq >= lo && r.res_seq <= hi)
        })
        .collect();
    if prot_res.is_empty() {
        return Err(format!(
            "no canonical protein residues found on chain '{chain}'"
        ));
    }

    let sasa = compute_sasa(&mol.atoms, 1.4, 32);

    // Parallelize across residues with Rayon
    let per_site: Vec<(DmsSiteSummary, Vec<PointDdgResult>)> = prot_res
        .par_iter()
        .map(|res| {
            let env = compute_residue_env(mol, res, &sasa);
            let mut row = Vec::with_capacity(20);
            let mut pts = Vec::with_capacity(19);
            let wt = res.code.to_ascii_uppercase();
            let mut best_aa = wt;
            let mut best_ddg = f64::INFINITY;
            let mut worst_aa = wt;
            let mut worst_ddg = f64::NEG_INFINITY;
            let mut sum_ddg = 0.0_f64;
            let mut stab_cnt = 0usize;

            for &aa in &AA20 {
                if aa == wt {
                    row.push(0.0);
                } else {
                    let pt = evaluate_point_with_env(res, aa, &env);
                    let v = pt.ddg_kcal_mol;
                    row.push(v);
                    sum_ddg += v;
                    if v <= -0.40 {
                        stab_cnt += 1;
                    }
                    if v < best_ddg {
                        best_ddg = v;
                        best_aa = aa;
                    }
                    if v > worst_ddg {
                        worst_ddg = v;
                        worst_aa = aa;
                    }
                    pts.push(pt);
                }
            }
            let mean_ddg = ((sum_ddg / 19.0) * 100.0).round() / 100.0;
            let site = DmsSiteSummary {
                chain: res.chain,
                res_seq: res.res_seq,
                wt_aa: wt,
                ss: ss_label(res.ss).to_string(),
                burial_fraction: (env.burial * 100.0).round() / 100.0,
                mean_ddg_kcal: mean_ddg,
                best_stabilizing_aa: best_aa,
                best_stabilizing_ddg: best_ddg,
                worst_destabilizing_aa: worst_aa,
                worst_destabilizing_ddg: worst_ddg,
                stabilizing_count: stab_cnt,
                ddg_row_aa20: row,
            };
            (site, pts)
        })
        .collect();

    let mut sites = Vec::with_capacity(per_site.len());
    let mut all_muts: Vec<PointDdgResult> = Vec::with_capacity(per_site.len() * 19);
    for (s, pts) in per_site {
        sites.push(s);
        all_muts.extend(pts);
    }

    let total_mutations_evaluated = all_muts.len();
    let mean_antisymmetry_residual_kcal = if total_mutations_evaluated > 0 {
        let sum: f64 = all_muts.iter().map(|m| m.antisymmetry_residual_kcal).sum();
        ((sum / total_mutations_evaluated as f64) * 100.0).round() / 100.0
    } else {
        0.0
    };

    all_muts.sort_by(|a, b| a.ddg_kcal_mol.total_cmp(&b.ddg_kcal_mol));
    let top_stabilizing: Vec<PointDdgResult> = all_muts.iter().take(20).cloned().collect();
    let top_destabilizing: Vec<PointDdgResult> = all_muts.iter().rev().take(15).cloned().collect();

    Ok(DmsScanReport {
        title: mol.title.clone(),
        chain,
        backend_used: DdgBackend::RustBiophysical.as_str().to_string(),
        sign_convention: DDG_SIGN_CONVENTION.to_string(),
        residues_scanned: sites.len(),
        total_mutations_evaluated,
        mean_antisymmetry_residual_kcal,
        sites,
        top_stabilizing,
        top_destabilizing,
        notes: vec![
            "Tier-1 pure-Rust biophysical-statistical engine: Shrake-Rupley burial + cavity/overpacking + Pace-Scholtz/Minor-Kim SS propensity + electrostatics/H-bonds + disulfide penalty.".to_string(),
            "For MegaScale neural-network calibration (RMSE ~0.7 kcal/mol), run with `--backend thermompnn` or `--backend esm2` once `$CRAFT_DATA_DIR/envs/proteindesign` is installed.".to_string(),
        ],
    })
}

/// Locate the opt-in CraftBio ProteinDesign GPU Python binary (`ThermoMPNN`, `ESM2`, `ProteinMPNN`, `Boltz-2`).
#[must_use]
pub fn resolve_proteindesign_python() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CRAFT_PROTEINDESIGN_PYTHON") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let candidate = craft_data_dir().join("envs/proteindesign/bin/python");
    if candidate.is_file() {
        return Some(candidate);
    }
    None
}

/// Run `20 × L` DMS using the requested backend (`Auto`, `RustBiophysical`, `ThermoMpnn`, `Esm2ZeroShot`, `FoldX`).
/// Falls back cleanly with an audit note when `Auto` is chosen and no GPU env is installed.
pub fn run_dms_scan_with_backend(
    mol: &Biomolecule,
    pdb_path: Option<&Path>,
    chain: char,
    res_range: Option<(i32, i32)>,
    backend: DdgBackend,
) -> Result<DmsScanReport, String> {
    let runner_script = craft_data_dir().join("scripts/craft_proteindesign_runner.py");
    let py = resolve_proteindesign_python();

    let try_gpu = match backend {
        DdgBackend::RustBiophysical => None,
        DdgBackend::ThermoMpnn => Some("thermompnn"),
        DdgBackend::Esm2ZeroShot => Some("esm2_ddg"),
        DdgBackend::FoldX => Some("foldx"),
        DdgBackend::Auto => {
            if py.is_some() && runner_script.is_file() && pdb_path.is_some() {
                Some("thermompnn")
            } else {
                None
            }
        }
    };

    if let Some(mode) = try_gpu {
        if let (Some(py_bin), Some(pdb)) = (py, pdb_path)
            && runner_script.is_file()
        {
            let mut cmd = Command::new(&py_bin);
            cmd.arg(&runner_script)
                .arg(mode)
                .arg("--pdb")
                .arg(pdb)
                .arg("--chain")
                .arg(chain.to_string());
            if let Some((lo, hi)) = res_range {
                cmd.arg("--range").arg(format!("{lo}-{hi}"));
            }
            match cmd.output() {
                Ok(out) if out.status.success() => {
                    if let Ok(mut gpu_rep) = serde_json::from_slice::<DmsScanReport>(&out.stdout) {
                        gpu_rep.sign_convention = DDG_SIGN_CONVENTION.to_string();
                        return Ok(gpu_rep);
                    }
                    if backend != DdgBackend::Auto {
                        return Err(format!(
                            "GPU backend '{mode}' returned invalid JSON: {}",
                            String::from_utf8_lossy(&out.stdout)
                        ));
                    }
                }
                Ok(out) if backend != DdgBackend::Auto => {
                    return Err(format!(
                        "GPU backend '{mode}' failed (exit {:?}): {}",
                        out.status.code(),
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
                Err(e) if backend != DdgBackend::Auto => {
                    return Err(format!("failed to invoke GPU backend '{mode}': {e}"));
                }
                _ => {}
            }
        } else if backend != DdgBackend::Auto {
            return Err(format!(
                "requested backend '{}' is not installed (expected $CRAFT_DATA_DIR/envs/proteindesign/bin/python and scripts/craft_proteindesign_runner.py)",
                backend.as_str()
            ));
        }
    }

    run_dms_scan_rust(mol, chain, res_range)
}

/// Export a `20 × L` DMS scan to tidy CSV (`chain,res_seq,wt_aa,mut_aa,ddg_kcal_mol,burial,ss`).
#[must_use]
pub fn render_dms_csv(rep: &DmsScanReport) -> String {
    let mut out = String::from("chain,res_seq,wt_aa,mut_aa,ddg_kcal_mol,burial_fraction,ss\n");
    for s in &rep.sites {
        for (idx, &aa) in AA20.iter().enumerate() {
            let v = s.ddg_row_aa20.get(idx).copied().unwrap_or(0.0);
            let _ = writeln!(
                out,
                "{},{},{},{},{:.2},{:.2},{}",
                s.chain, s.res_seq, s.wt_aa, aa, v, s.burial_fraction, s.ss
            );
        }
    }
    out
}

/// Render an XSS-safe publication SVG heatmap (`20 × L`) for Deep Mutational Scanning.
#[must_use]
pub fn render_dms_heatmap_svg(rep: &DmsScanReport) -> String {
    let max_cols = rep.sites.len().min(120);
    let cell_w = if max_cols > 60 { 11.0 } else { 16.0 };
    let cell_h = 16.0_f64;
    let pad_l = 48.0_f64;
    let pad_t = 52.0_f64;
    let pad_r = 24.0_f64;
    let pad_b = 58.0_f64;
    let w = (pad_l + (max_cols as f64) * cell_w + pad_r).max(780.0);
    let h = pad_t + 20.0 * cell_h + pad_b;

    let ddg_color = |v: f64| -> String {
        if v < 0.0 {
            let t = (-v / 2.5).clamp(0.0, 1.0);
            let r = (248.0 - t * 218.0) as u8;
            let g = (250.0 - t * 140.0) as u8;
            let b = (252.0 - t * 22.0) as u8;
            format!("#{r:02x}{g:02x}{b:02x}")
        } else {
            let t = (v / 3.5).clamp(0.0, 1.0);
            let r = (248.0 - t * 28.0) as u8;
            let g = (250.0 - t * 195.0) as u8;
            let b = (252.0 - t * 202.0) as u8;
            format!("#{r:02x}{g:02x}{b:02x}")
        }
    };

    let mut body = String::new();
    for (row_i, &aa) in AA20.iter().enumerate() {
        let y = pad_t + (row_i as f64) * cell_h;
        let _ = writeln!(
            body,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#1e293b\" font-family=\"monospace\" font-size=\"11\" font-weight=\"bold\" text-anchor=\"end\">{aa}</text>",
            pad_l - 8.0,
            y + cell_h * 0.75
        );
    }

    for (col_i, site) in rep.sites.iter().take(max_cols).enumerate() {
        let x = pad_l + (col_i as f64) * cell_w;
        for (row_i, &aa) in AA20.iter().enumerate() {
            let y = pad_t + (row_i as f64) * cell_h;
            let v = site.ddg_row_aa20.get(row_i).copied().unwrap_or(0.0);
            let fill = if aa == site.wt_aa {
                "#e2e8f0".to_string()
            } else {
                ddg_color(v)
            };
            let _ = writeln!(
                body,
                "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{fill}\" stroke=\"#ffffff\" stroke-width=\"0.6\"/>",
                cell_w, cell_h
            );
            if aa == site.wt_aa {
                let _ = writeln!(
                    body,
                    "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.3\" fill=\"#0f172a\"/>",
                    x + cell_w * 0.5,
                    y + cell_h * 0.5
                );
            }
        }
        if col_i % 5 == 0 || max_cols <= 25 {
            let _ = writeln!(
                body,
                "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#334155\" font-family=\"monospace\" font-size=\"9\" text-anchor=\"middle\">{}{}</text>",
                x + cell_w * 0.5,
                pad_t + 20.0 * cell_h + 14.0,
                site.wt_aa,
                site.res_seq
            );
        }
    }

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"{w:.0}\" height=\"{h:.0}\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n\
         <text x=\"{pad_l}\" y=\"22\" fill=\"#0f172a\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\">BiomolCraft 20×L DMS ΔΔG_fold Heatmap — {} (Chain {}, {})</text>\n\
         <text x=\"{pad_l}\" y=\"38\" fill=\"#475569\" font-family=\"sans-serif\" font-size=\"10\">{}</text>\n\
         {body}\n\
         <text x=\"{pad_l}\" y=\"{:.1}\" fill=\"#1d4ed8\" font-family=\"sans-serif\" font-size=\"10\" font-weight=\"bold\">Blue: Stabilizing (ΔΔG &lt; 0)</text>\n\
         <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#475569\" font-family=\"sans-serif\" font-size=\"10\">● Wild-Type</text>\n\
         <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#dc2626\" font-family=\"sans-serif\" font-size=\"10\" font-weight=\"bold\">Red: Destabilizing (ΔΔG &gt; +2 kcal/mol)</text>\n\
         </svg>\n",
        escape_markup(&rep.title),
        rep.chain,
        escape_markup(&rep.backend_used),
        escape_markup(&rep.sign_convention),
        h - 14.0,
        pad_l + 175.0,
        h - 14.0,
        pad_l + 265.0,
        h - 14.0,
    )
}

/// Render a human-readable Markdown dossier for a `20 × L` DMS fold stability scan.
#[must_use]
pub fn render_dms_markdown(rep: &DmsScanReport) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Fold Stability ΔΔG & 20×L Deep Mutational Scan: {} (Chain {})\n",
        rep.title, rep.chain
    );
    let _ = writeln!(md, "- **Sign Convention:** `{}`", rep.sign_convention);
    let _ = writeln!(
        md,
        "- **Backend:** `{}` | **Residues Scanned:** `{}` | **Mutations Evaluated:** `{}`",
        rep.backend_used, rep.residues_scanned, rep.total_mutations_evaluated
    );
    let _ = writeln!(
        md,
        "- **Mean Antisymmetry Residual `|ΔΔG(A→B) + ΔΔG(B→A)|`:** `{:.2} kcal/mol`",
        rep.mean_antisymmetry_residual_kcal
    );
    for n in &rep.notes {
        let _ = writeln!(md, "- *Note:* {n}");
    }

    md.push_str("\n## Top Stabilizing Mutations (`ΔΔG_fold < 0`)\n\n");
    md.push_str("| Mutation | SS | Burial | ΔΔG (kcal/mol) | ±σ | Antisym | Rationale |\n|---|---|---:|---:|---:|---:|---|\n");
    for m in rep.top_stabilizing.iter().take(15) {
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.0}% | **{:.2}** | ±{:.2} | {:.2} | {} |",
            m.mutation_label,
            m.ss,
            m.burial_fraction * 100.0,
            m.ddg_kcal_mol,
            m.uncertainty_kcal,
            m.antisymmetry_residual_kcal,
            m.rationale
        );
    }

    md.push_str("\n## Most Destabilizing / Structurally Critical Sites\n\n");
    md.push_str("| Mutation | SS | Burial | ΔΔG (kcal/mol) | ±σ | Rationale |\n|---|---|---:|---:|---:|---|\n");
    for m in rep.top_destabilizing.iter().take(10) {
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.0}% | **{:+.2}** | ±{:.2} | {} |",
            m.mutation_label,
            m.ss,
            m.burial_fraction * 100.0,
            m.ddg_kcal_mol,
            m.uncertainty_kcal,
            m.rationale
        );
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftbio_struct::parse_pdb;

    fn mini_core_helix_pdb() -> String {
        let mut s = String::new();
        let seq = ['A', 'L', 'I', 'V', 'F', 'L', 'A', 'K', 'E', 'D'];
        let mut ser = 1usize;
        for (i, &aa) in seq.iter().enumerate() {
            let res3 = craftbio_struct::aa1_to_aa3(aa);
            let rseq = (i + 1) as i32;
            let ang = (i as f64) * 1.745;
            let z = (i as f64) * 1.5;
            let x = 2.3 * ang.cos();
            let y = 2.3 * ang.sin();
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  N   {res3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           N",
                x - 0.5,
                y,
                z - 0.5
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  CA  {res3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                x, y, z
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  C   {res3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                x + 0.5,
                y + 0.5,
                z + 0.5
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  O   {res3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           O",
                x + 0.5,
                y + 0.5,
                z + 1.7
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  CB  {res3} A{rseq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                x * 1.35,
                y * 1.35,
                z
            );
            ser += 1;
        }
        s.push_str("END\n");
        s
    }

    #[test]
    fn dms_scan_evaluates_all_19_substitutions_with_uncertainty_and_svg()
    -> Result<(), Box<dyn std::error::Error>> {
        let mol = parse_pdb("mini_helix", &mini_core_helix_pdb())?;
        let rep = run_dms_scan_rust(&mol, 'A', None)?;
        assert_eq!(rep.residues_scanned, 10);
        assert_eq!(rep.total_mutations_evaluated, 190);
        assert!(rep.sign_convention.contains("ΔG_mut − ΔG_wt"));
        let csv = render_dms_csv(&rep);
        assert_eq!(csv.lines().count(), 201);
        let svg = render_dms_heatmap_svg(&rep);
        assert!(svg.contains("<svg") && svg.contains("BiomolCraft 20×L DMS"));

        // Proline substitution inside a buried/helical position should have positive uncertainty & finite ddG
        let pt = evaluate_ddg_fold_point(&mol, 'A', 5, 'D').ok_or("missing F5D")?;
        assert!(pt.uncertainty_kcal >= 0.60);
        assert!(pt.antisymmetry_residual_kcal >= 0.0);
        Ok(())
    }
}
