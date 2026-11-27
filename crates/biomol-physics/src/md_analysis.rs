#![forbid(unsafe_code)]

//! Pure-Rust MD Trajectory Analytics Engine (`md_analysis`) for `BiomolCraft`:
//! Computes Kabsch-aligned backbone/Cα **RMSD(t)**, per-residue **RMSF**, **Radius of Gyration (`Rg`)**,
//! **End-to-End distance**, and **Persistent Hydrogen-Bond Occupancy (%)** across ANY loaded
//! multi-frame trajectory (`.dcd`, `.xtc`, multi-MODEL `.pdb`, OpenMM CUDA MD, Local Langevin MD,
//! or ANM Normal Modes), plus publication-grade XSS-safe SVG charts and 3D B-factor RMSF mapping.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use craftbio_report::escape_markup;
use craftbio_struct::{Biomolecule, ResidueClass, detect_hbonds, dist3, kabsch_superpose};
use serde::{Deserialize, Serialize};

/// Per-frame global structural trajectory metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MdFrameMetrics {
    pub frame_index: usize,
    pub time_ps: f64,
    pub ca_rmsd_a: f64,
    pub rg_a: f64,
    pub end_to_end_a: f64,
    pub hbond_count: usize,
}

/// Per-residue fluctuation (RMSF) summary across the trajectory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidueRmsf {
    pub chain: char,
    pub res_seq: i32,
    pub res_name: String,
    pub code: char,
    pub rmsf_a: f64,
    pub is_flexible_peak: bool,
}

/// Persistent hydrogen bond observed across trajectory frames.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HBondOccupancy {
    pub donor_label: String,
    pub acceptor_label: String,
    pub is_interchain: bool,
    pub frames_present: usize,
    pub frames_sampled: usize,
    pub occupancy_pct: f64,
    pub mean_distance_a: f64,
}

/// Complete MD Trajectory Analytics report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MdTrajectoryAnalysis {
    pub title: String,
    pub frame_count: usize,
    pub guide_atoms_aligned: usize,
    pub mean_rmsd_a: f64,
    pub max_rmsd_a: f64,
    pub final_rmsd_a: f64,
    pub mean_rg_a: f64,
    pub std_rg_a: f64,
    pub mean_rmsf_a: f64,
    pub max_rmsf_a: f64,
    pub flexible_peaks: Vec<String>,
    pub frame_metrics: Vec<MdFrameMetrics>,
    pub residue_rmsf: Vec<ResidueRmsf>,
    pub hbond_occupancies: Vec<HBondOccupancy>,
}

fn compute_rg(pts: &[[f64; 3]]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    let mut c = [0.0; 3];
    for p in pts {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let n = pts.len() as f64;
    c[0] /= n;
    c[1] /= n;
    c[2] /= n;
    let sq: f64 = pts
        .iter()
        .map(|p| {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            dx * dx + dy * dy + dz * dz
        })
        .sum();
    (sq / n).sqrt()
}

/// Analyze a loaded multi-frame biomolecular trajectory (`mol.frames`) for Kabsch RMSD,
/// per-residue RMSF, Radius of Gyration (`Rg`), and persistent H-bond occupancy (%).
pub fn analyze_md_trajectory(
    mol: &Biomolecule,
    hbond_cutoff_a: f64,
) -> Result<MdTrajectoryAnalysis, String> {
    if mol.atoms.is_empty() {
        return Err("cannot analyze empty biomolecule".to_string());
    }
    if mol.frames.is_empty() {
        return Err(
            "no trajectory frames loaded (run `md`, `anm`, or load a `.dcd`/`.xtc`/multi-MODEL PDB first)"
                .to_string(),
        );
    }

    // Collect polymer guide atoms (CA for proteins, C4'/P for nucleic acids)
    let mut guide_meta: Vec<(usize, char, i32, String, char)> = Vec::new();
    for ch in &mol.chains {
        for r in &ch.residues {
            if matches!(
                r.class,
                ResidueClass::Protein | ResidueClass::Rna | ResidueClass::Dna
            ) && let Some(gidx) = r.guide_idx
                && gidx < mol.atoms.len()
            {
                guide_meta.push((gidx, r.chain, r.res_seq, r.res_name.clone(), r.code));
            }
        }
    }
    if guide_meta.len() < 3 {
        // Fallback to all heavy atoms
        for (i, a) in mol.atoms.iter().enumerate() {
            guide_meta.push((i, a.chain, a.res_seq, a.res_name.clone(), a.res_code));
        }
    }

    let n_guide = guide_meta.len();
    let ref_frame_coords = &mol.frames[0].coords;
    if ref_frame_coords.len() != mol.atoms.len() {
        return Err(format!(
            "frame 0 atom count ({}) does not match topology ({})",
            ref_frame_coords.len(),
            mol.atoms.len()
        ));
    }
    let ref_guides: Vec<[f64; 3]> = guide_meta
        .iter()
        .map(|&(i, ..)| ref_frame_coords[i])
        .collect();

    // Superpose every frame onto frame 0 via exact Kabsch alignment & accumulate mean coordinates for RMSF
    let n_frames = mol.frames.len();
    let mut aligned_guides_all: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_frames);
    let mut mean_guides = vec![[0.0_f64; 3]; n_guide];
    let mut frame_metrics = Vec::with_capacity(n_frames);

    // Sample up to 60 evenly spaced frames for H-bond occupancy so 1000-frame trajectories stay instant
    let hb_stride = (n_frames / 60).max(1);
    let mut hb_counts: BTreeMap<(String, String, bool), (usize, f64)> = BTreeMap::new();
    let mut hb_frames_sampled = 0usize;
    let mut scratch_mol = mol.clone();

    for (fi, fr) in mol.frames.iter().enumerate() {
        if fr.coords.len() != mol.atoms.len() {
            continue;
        }
        let cur_guides: Vec<[f64; 3]> = guide_meta.iter().map(|&(i, ..)| fr.coords[i]).collect();
        let (rmsd, aligned) = match kabsch_superpose(&cur_guides, &ref_guides) {
            Ok(tf) => {
                let pts: Vec<[f64; 3]> = cur_guides.iter().map(|&p| tf.apply(p)).collect();
                (tf.rmsd_a, pts)
            }
            Err(_) => {
                let sq: f64 = cur_guides
                    .iter()
                    .zip(&ref_guides)
                    .map(|(a, b)| {
                        let dx = a[0] - b[0];
                        let dy = a[1] - b[1];
                        let dz = a[2] - b[2];
                        dx * dx + dy * dy + dz * dz
                    })
                    .sum();
                ((sq / (n_guide.max(1) as f64)).sqrt(), cur_guides.clone())
            }
        };

        for (k, &p) in aligned.iter().enumerate() {
            mean_guides[k][0] += p[0];
            mean_guides[k][1] += p[1];
            mean_guides[k][2] += p[2];
        }

        let rg = compute_rg(&cur_guides);
        let e2e = if n_guide >= 2 {
            dist3(cur_guides[0], cur_guides[n_guide - 1])
        } else {
            0.0
        };

        let mut frame_hb = 0usize;
        if fi % hb_stride == 0 {
            hb_frames_sampled += 1;
            for (atom, &c) in scratch_mol.atoms.iter_mut().zip(&fr.coords) {
                atom.coords = c;
            }
            let hbs = detect_hbonds(
                &scratch_mol,
                None,
                None,
                hbond_cutoff_a.clamp(2.6, 4.0),
                115.0,
            );
            frame_hb = hbs.len();
            // Deduplicate per residue-pair within a single frame so occupancy stays <= 100%
            let mut seen_this_frame: BTreeMap<(String, String, bool), f64> = BTreeMap::new();
            for hb in hbs {
                let da = &scratch_mol.atoms[hb.atom_a];
                let aa = &scratch_mol.atoms[hb.atom_b];
                let d_lbl = format!("{}:{}{}({})", da.chain, da.res_name, da.res_seq, da.name);
                let a_lbl = format!("{}:{}{}({})", aa.chain, aa.res_name, aa.res_seq, aa.name);
                let inter = da.chain != aa.chain;
                let key = if d_lbl <= a_lbl {
                    (d_lbl, a_lbl, inter)
                } else {
                    (a_lbl, d_lbl, inter)
                };
                seen_this_frame
                    .entry(key)
                    .and_modify(|d| *d = d.min(hb.distance_a))
                    .or_insert(hb.distance_a);
            }
            for (key, d) in seen_this_frame {
                hb_counts
                    .entry(key)
                    .and_modify(|(cnt, dsum)| {
                        *cnt += 1;
                        *dsum += d;
                    })
                    .or_insert((1, d));
            }
        }

        aligned_guides_all.push(aligned);
        let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
        frame_metrics.push(MdFrameMetrics {
            frame_index: fr.frame_index,
            time_ps: (fr.time_ps * 100.0).round() / 100.0,
            ca_rmsd_a: r3(rmsd),
            rg_a: r3(rg),
            end_to_end_a: r3(e2e),
            hbond_count: frame_hb,
        });
    }

    let valid_frames = aligned_guides_all.len().max(1);
    for m in &mut mean_guides {
        m[0] /= valid_frames as f64;
        m[1] /= valid_frames as f64;
        m[2] /= valid_frames as f64;
    }

    // Per-residue RMSF = sqrt( mean_t || r_i(t) - <r_i> ||^2 )
    let mut raw_rmsf = vec![0.0_f64; n_guide];
    for frame_pts in &aligned_guides_all {
        for (k, (&p, &avg)) in frame_pts.iter().zip(&mean_guides).enumerate() {
            let dx = p[0] - avg[0];
            let dy = p[1] - avg[1];
            let dz = p[2] - avg[2];
            raw_rmsf[k] += dx * dx + dy * dy + dz * dz;
        }
    }
    for v in &mut raw_rmsf {
        *v = (*v / valid_frames as f64).sqrt();
    }

    let mean_rmsf = raw_rmsf.iter().sum::<f64>() / (n_guide.max(1) as f64);
    let rmsf_var = raw_rmsf
        .iter()
        .map(|&v| (v - mean_rmsf).powi(2))
        .sum::<f64>()
        / (n_guide.max(1) as f64);
    let rmsf_sd = rmsf_var.sqrt();
    let peak_thresh = mean_rmsf + 1.25 * rmsf_sd;

    let mut residue_rmsf = Vec::with_capacity(n_guide);
    let mut flexible_peaks = Vec::new();
    for (k, &(_, ch, rseq, ref rname, code)) in guide_meta.iter().enumerate() {
        let val = (raw_rmsf[k] * 1000.0).round() / 1000.0;
        let is_peak = val > peak_thresh && val > 0.25;
        if is_peak {
            flexible_peaks.push(format!("{ch}:{rname}{rseq} ({val:.2} Å)"));
        }
        residue_rmsf.push(ResidueRmsf {
            chain: ch,
            res_seq: rseq,
            res_name: rname.clone(),
            code,
            rmsf_a: val,
            is_flexible_peak: is_peak,
        });
    }

    let mut hbond_occupancies: Vec<HBondOccupancy> = hb_counts
        .into_iter()
        .map(|((d, a, inter), (cnt, dsum))| {
            let occ = (cnt as f64 / hb_frames_sampled.max(1) as f64) * 100.0;
            HBondOccupancy {
                donor_label: d,
                acceptor_label: a,
                is_interchain: inter,
                frames_present: cnt,
                frames_sampled: hb_frames_sampled,
                occupancy_pct: (occ * 10.0).round() / 10.0,
                mean_distance_a: ((dsum / cnt.max(1) as f64) * 100.0).round() / 100.0,
            }
        })
        .collect();
    hbond_occupancies.sort_by(|a, b| {
        b.occupancy_pct
            .total_cmp(&a.occupancy_pct)
            .then_with(|| b.is_interchain.cmp(&a.is_interchain))
    });
    hbond_occupancies.truncate(60);

    let mean_rmsd = frame_metrics.iter().map(|f| f.ca_rmsd_a).sum::<f64>()
        / (frame_metrics.len().max(1) as f64);
    let max_rmsd = frame_metrics
        .iter()
        .map(|f| f.ca_rmsd_a)
        .fold(0.0_f64, f64::max);
    let final_rmsd = frame_metrics.last().map_or(0.0, |f| f.ca_rmsd_a);

    let mean_rg =
        frame_metrics.iter().map(|f| f.rg_a).sum::<f64>() / (frame_metrics.len().max(1) as f64);
    let rg_var = frame_metrics
        .iter()
        .map(|f| (f.rg_a - mean_rg).powi(2))
        .sum::<f64>()
        / (frame_metrics.len().max(1) as f64);
    let max_rmsf = raw_rmsf.iter().copied().fold(0.0_f64, f64::max);

    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    Ok(MdTrajectoryAnalysis {
        title: mol.title.clone(),
        frame_count: frame_metrics.len(),
        guide_atoms_aligned: n_guide,
        mean_rmsd_a: r3(mean_rmsd),
        max_rmsd_a: r3(max_rmsd),
        final_rmsd_a: r3(final_rmsd),
        mean_rg_a: r3(mean_rg),
        std_rg_a: r3(rg_var.sqrt()),
        mean_rmsf_a: r3(mean_rmsf),
        max_rmsf_a: r3(max_rmsf),
        flexible_peaks,
        frame_metrics,
        residue_rmsf,
        hbond_occupancies,
    })
}

/// Write per-residue RMSF (`Å`) into `atom.b_factor` so BiomolCraft can color mobility in 3D (`color bfactor`).
pub fn apply_rmsf_to_bfactors(mol: &mut Biomolecule, analysis: &MdTrajectoryAnalysis) {
    let map: BTreeMap<(char, i32), f64> = analysis
        .residue_rmsf
        .iter()
        .map(|r| ((r.chain, r.res_seq), r.rmsf_a))
        .collect();
    for a in &mut mol.atoms {
        if let Some(&val) = map.get(&(a.chain, a.res_seq)) {
            a.b_factor = val;
        }
    }
    for ch in &mut mol.chains {
        for r in &mut ch.residues {
            if let Some(&val) = map.get(&(r.chain, r.res_seq)) {
                r.mean_bfactor = val;
            }
        }
    }
}

/// Render an XSS-safe dual-panel publication SVG chart of RMSD(t), Rg(t), and Per-Residue RMSF.
#[must_use]
pub fn render_md_analytics_svg(rep: &MdTrajectoryAnalysis) -> String {
    let w = 900.0_f64;
    let h = 440.0_f64;
    let pad_l = 64.0_f64;
    let pad_r = 28.0_f64;

    // Top panel: RMSD(t) (blue) & Rg(t) normalized/annotated (emerald)
    let t_y0 = 44.0_f64;
    let t_h = 150.0_f64;
    let n_f = rep.frame_metrics.len().max(2);
    let max_rmsd = rep.max_rmsd_a.max(0.5) * 1.15;
    let mut rmsd_pts = String::new();
    for (i, fm) in rep.frame_metrics.iter().enumerate() {
        let x = pad_l + (i as f64 / (n_f - 1) as f64) * (w - pad_l - pad_r);
        let y = (t_y0 + t_h) - (fm.ca_rmsd_a / max_rmsd) * t_h;
        let _ = write!(rmsd_pts, "{x:.1},{y:.1} ");
    }

    // Bottom panel: Per-residue RMSF
    let b_y0 = 246.0_f64;
    let b_h = 150.0_f64;
    let n_r = rep.residue_rmsf.len().max(2);
    let max_rmsf = rep.max_rmsf_a.max(0.5) * 1.15;
    let mut rmsf_pts = String::new();
    let mut peak_marks = String::new();
    for (i, rr) in rep.residue_rmsf.iter().enumerate() {
        let x = pad_l + (i as f64 / (n_r - 1) as f64) * (w - pad_l - pad_r);
        let y = (b_y0 + b_h) - (rr.rmsf_a / max_rmsf) * b_h;
        let _ = write!(rmsf_pts, "{x:.1},{y:.1} ");
        if rr.is_flexible_peak {
            let _ = writeln!(
                peak_marks,
                "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"3.2\" fill=\"#e11d48\"/>"
            );
        }
    }

    let short_title: String = if rep.title.chars().count() > 36 {
        let mut s: String = rep.title.chars().take(35).collect();
        s.push('…');
        s
    } else {
        rep.title.clone()
    };

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"{w:.0}\" height=\"{h:.0}\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n\
         <text x=\"{pad_l}\" y=\"24\" fill=\"#0f172a\" font-family=\"sans-serif\" font-size=\"13.5\" font-weight=\"bold\">MD Trajectory Analytics — {} ({} frames | Mean RMSD {:.2} Å | Mean Rg {:.2}±{:.2} Å)</text>\n\
         <rect x=\"{pad_l}\" y=\"{t_y0}\" width=\"{:.1}\" height=\"{t_h}\" fill=\"#f8fafc\" stroke=\"#cbd5e1\"/>\n\
         <polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.2\" points=\"{rmsd_pts}\"/>\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#2563eb\" font-family=\"monospace\" font-size=\"10\">RMSD</text>\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">{max_rmsd:.2}Å</text>\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">0.00Å</text>\n\
         <text x=\"{pad_l}\" y=\"232\" fill=\"#0f172a\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Per-Residue Cα RMSF (Mean {:.2} Å, Max {:.2} Å — Red dots: Flexible Loop/Hinge Peaks)</text>\n\
         <rect x=\"{pad_l}\" y=\"{b_y0}\" width=\"{:.1}\" height=\"{b_h}\" fill=\"#f8fafc\" stroke=\"#cbd5e1\"/>\n\
         <polyline fill=\"none\" stroke=\"#0d9488\" stroke-width=\"2.0\" points=\"{rmsf_pts}\"/>\n\
         {peak_marks}\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#0d9488\" font-family=\"monospace\" font-size=\"10\">RMSF</text>\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">{max_rmsf:.2}Å</text>\n\
         <text x=\"10\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">0.00Å</text>\n\
         </svg>\n",
        escape_markup(&short_title),
        rep.frame_count,
        rep.mean_rmsd_a,
        rep.mean_rg_a,
        rep.std_rg_a,
        w - pad_l - pad_r,
        t_y0 + 16.0,
        t_y0 + 30.0,
        t_y0 + t_h,
        rep.mean_rmsf_a,
        rep.max_rmsf_a,
        w - pad_l - pad_r,
        b_y0 + 16.0,
        b_y0 + 30.0,
        b_y0 + b_h,
    )
}

/// Render a Markdown summary of MD trajectory RMSD, Rg, RMSF peaks, and persistent H-bonds.
#[must_use]
pub fn render_md_analytics_markdown(rep: &MdTrajectoryAnalysis) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# MD Trajectory Analytics: {}\n", rep.title);
    let _ = writeln!(
        md,
        "- **Frames:** `{}` | **Guide Atoms Aligned (Kabsch):** `{}`",
        rep.frame_count, rep.guide_atoms_aligned
    );
    let _ = writeln!(
        md,
        "- **Backbone/Cα RMSD:** mean `{:.2} Å`, max `{:.2} Å`, final `{:.2} Å`",
        rep.mean_rmsd_a, rep.max_rmsd_a, rep.final_rmsd_a
    );
    let _ = writeln!(
        md,
        "- **Radius of Gyration (`Rg`):** `{:.2} ± {:.2} Å`",
        rep.mean_rg_a, rep.std_rg_a
    );
    let _ = writeln!(
        md,
        "- **Per-Residue RMSF:** mean `{:.2} Å`, max `{:.2} Å`",
        rep.mean_rmsf_a, rep.max_rmsf_a
    );
    if !rep.flexible_peaks.is_empty() {
        let _ = writeln!(
            md,
            "- **Flexible Loop / Hinge Peaks:** {}",
            rep.flexible_peaks
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    if !rep.hbond_occupancies.is_empty() {
        md.push_str("\n## Persistent Hydrogen-Bond Occupancy\n\n| Donor | Acceptor | Scope | Occupancy | Mean Dist (Å) |\n|---|---|---|---:|---:|\n");
        for hb in rep.hbond_occupancies.iter().take(20) {
            let scope = if hb.is_interchain {
                "**Interface**"
            } else {
                "Intra-chain"
            };
            let _ = writeln!(
                md,
                "| `{}` | `{}` | {} | **{:.1}%** ({}/{}) | {:.2} |",
                hb.donor_label,
                hb.acceptor_label,
                scope,
                hb.occupancy_pct,
                hb.frames_present,
                hb.frames_sampled,
                hb.mean_distance_a
            );
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::md_rust::run_local_langevin_md;
    use craftbio_struct::parse_pdb;

    #[test]
    fn analyzes_md_trajectory_rmsd_rmsf_rg_and_hbonds() -> Result<(), Box<dyn std::error::Error>> {
        let mut pdb = String::new();
        let mut ser = 1usize;
        for i in 1..=10 {
            let z = (i as f64) * 1.5;
            let ang = (i as f64) * 1.74;
            let x = 2.3 * ang.cos();
            let y = 2.3 * ang.sin();
            let _ = writeln!(
                pdb,
                "ATOM  {ser:>5}  N   ALA A{i:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           N",
                x - 0.5,
                y,
                z - 0.5
            );
            ser += 1;
            let _ = writeln!(
                pdb,
                "ATOM  {ser:>5}  CA  ALA A{i:>4}    {x:>8.3}{y:>8.3}{z:>8.3}  1.00 20.00           C"
            );
            ser += 1;
            let _ = writeln!(
                pdb,
                "ATOM  {ser:>5}  O   ALA A{i:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           O",
                x + 0.5,
                y + 0.3,
                z + 1.2
            );
            ser += 1;
        }
        pdb.push_str("END\n");
        let mut mol = parse_pdb("md_an_test", &pdb)?;
        let _ = run_local_langevin_md(&mut mol, &[], 40, 4, 300.0, 1.5, 7)?;
        let rep = analyze_md_trajectory(&mol, 3.6)?;
        assert!(rep.frame_count >= 5);
        assert_eq!(rep.residue_rmsf.len(), 10);
        assert!(rep.mean_rg_a > 1.0);
        assert!(rep.mean_rmsf_a >= 0.0);
        let svg = render_md_analytics_svg(&rep);
        assert!(svg.contains("<svg") && svg.contains("MD Trajectory Analytics"));
        apply_rmsf_to_bfactors(&mut mol, &rep);
        assert!(mol.atoms.iter().any(|a| a.b_factor >= 0.0));
        Ok(())
    }
}
