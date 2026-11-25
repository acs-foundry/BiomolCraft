#![forbid(unsafe_code)]

//! Pure-Rust Protein–Protein Rigid-Body Docking (`ppi_dock`) with HADDOCK-style Hotspot AIR
//! Restraints, Uniform SO(3) Rotational Search, Shape Complementarity + Electrostatics +
//! Hydrophobic Desolvation Scoring, 6-DOF Local Refinement, and iRMSD Pose Clustering.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

use craftbio_struct::{
    Biomolecule, ResidueClass, black_mould_sap_hydro, compute_sasa, detect_clashes_between,
    detect_contacts_between, detect_hbonds_between, dist3, vdw_radius,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Configuration for pure-Rust rigid-body Protein–Protein Docking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpiDockConfig {
    /// Receptor chain IDs (empty = all protein chains in receptor).
    pub receptor_chains: Vec<char>,
    /// Ligand/partner chain IDs (empty = all protein chains in ligand).
    pub ligand_chains: Vec<char>,
    /// Optional receptor hotspot residue numbers (HADDOCK AIR guidance).
    pub receptor_hotspots: Vec<i32>,
    /// Optional ligand hotspot residue numbers (e.g. `F4, F7` in MiS1).
    pub ligand_hotspots: Vec<i32>,
    /// Number of uniform SO(3) rotations sampled per anchor patch (default `72`, max `240`).
    pub num_rotations: usize,
    /// Number of receptor surface anchor patches (default `16` focused / `36` blind).
    pub num_anchors: usize,
    /// Maximum clustered top poses to return (default `10`).
    pub top_k: usize,
    /// iRMSD clustering threshold in Å (default `4.0`).
    pub cluster_rmsd_a: f64,
}

impl Default for PpiDockConfig {
    fn default() -> Self {
        Self {
            receptor_chains: Vec::new(),
            ligand_chains: Vec::new(),
            receptor_hotspots: Vec::new(),
            ligand_hotspots: Vec::new(),
            num_rotations: 72,
            num_anchors: 20,
            top_k: 10,
            cluster_rmsd_a: 4.0,
        }
    }
}

/// Single docked and clustered Protein–Protein binding mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpiDockPose {
    pub rank: usize,
    pub composite_score: f64,
    pub shape_comp_score: f64,
    pub electrostatics_score: f64,
    pub hydrophobic_score: f64,
    pub hotspot_air_score: f64,
    pub clash_penalty: f64,
    pub interface_bsa_a2: f64,
    pub hbond_count: usize,
    pub salt_bridge_count: usize,
    pub contact_count: usize,
    pub steric_clash_count: usize,
    pub cluster_size: usize,
    pub ligand_centroid: [f64; 3],
    pub translation: [f64; 3],
    pub euler_zyx_rad: [f64; 3],
    /// Transformed heavy-atom coordinates of the ligand matching `ligand.atoms` 1:1.
    #[serde(skip)]
    pub transformed_ligand_coords: Vec<[f64; 3]>,
}

/// Complete Protein–Protein Docking campaign report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpiDockReport {
    pub receptor_title: String,
    pub ligand_title: String,
    pub mode: String,
    pub poses_evaluated: usize,
    pub elapsed_ms: u128,
    pub poses: Vec<PpiDockPose>,
}

#[derive(Clone)]
struct DockAtom {
    coords: [f64; 3],
    vdw: f64,
    charge: f64,
    hydro: f64,
    is_hotspot: bool,
    is_ca: bool,
    is_surface: bool,
}

fn mat3_from_euler(rx: f64, ry: f64, rz: f64) -> [[f64; 3]; 3] {
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let (sz, cz) = rz.sin_cos();
    [
        [cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz],
        [cy * sz, cx * cz + sx * sy * sz, cx * sy * sz - cz * sx],
        [-sy, cy * sx, cx * cy],
    ]
}

fn apply_rt(p: [f64; 3], cen: [f64; 3], rot: &[[f64; 3]; 3], tr: [f64; 3]) -> [f64; 3] {
    let dx = p[0] - cen[0];
    let dy = p[1] - cen[1];
    let dz = p[2] - cen[2];
    [
        rot[0][0] * dx + rot[0][1] * dy + rot[0][2] * dz + tr[0],
        rot[1][0] * dx + rot[1][1] * dy + rot[1][2] * dz + tr[1],
        rot[2][0] * dx + rot[2][1] * dy + rot[2][2] * dz + tr[2],
    ]
}

struct SpatialGrid {
    inv_cell: f64,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl SpatialGrid {
    fn build(atoms: &[DockAtom], cell_size: f64) -> Self {
        let inv_cell = 1.0 / cell_size.max(0.5);
        let mut cells: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for (i, a) in atoms.iter().enumerate() {
            let k = (
                (a.coords[0] * inv_cell).floor() as i32,
                (a.coords[1] * inv_cell).floor() as i32,
                (a.coords[2] * inv_cell).floor() as i32,
            );
            cells.entry(k).or_default().push(i);
        }
        Self { inv_cell, cells }
    }

    fn for_each_nearby<F: FnMut(usize)>(&self, p: [f64; 3], mut f: F) {
        let cx = (p[0] * self.inv_cell).floor() as i32;
        let cy = (p[1] * self.inv_cell).floor() as i32;
        let cz = (p[2] * self.inv_cell).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in bucket {
                            f(idx);
                        }
                    }
                }
            }
        }
    }
}

fn extract_dock_atoms(
    mol: &Biomolecule,
    chains: &[char],
    hotspots: &[i32],
) -> Vec<DockAtom> {
    let sasa = compute_sasa(&mol.atoms, 1.4, 16);
    mol.atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| {
            a.res_class == ResidueClass::Protein
                && (chains.is_empty() || chains.contains(&a.chain))
        })
        .map(|(i, a)| {
            let is_surface = sasa.get(i).copied().unwrap_or(0.0) > 1.5;
            DockAtom {
                coords: a.coords,
                vdw: vdw_radius(&a.element),
                charge: a.formal_charge,
                hydro: black_mould_sap_hydro(a.res_code),
                is_hotspot: hotspots.contains(&a.res_seq),
                is_ca: a.name == "CA",
                is_surface,
            }
        })
        .collect()
}

fn centroid_of(atoms: &[DockAtom]) -> [f64; 3] {
    if atoms.is_empty() {
        return [0.0; 3];
    }
    let mut c = [0.0; 3];
    for a in atoms {
        c[0] += a.coords[0];
        c[1] += a.coords[1];
        c[2] += a.coords[2];
    }
    let inv = 1.0 / (atoms.len() as f64);
    [c[0] * inv, c[1] * inv, c[2] * inv]
}

fn radius_of(atoms: &[DockAtom], cen: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for a in atoms {
        sum += dist3(a.coords, cen);
    }
    (sum / (atoms.len().max(1) as f64)).max(3.5)
}

#[derive(Clone, Copy)]
struct RawScore {
    total: f64,
    shape: f64,
    elec: f64,
    hydro: f64,
    air: f64,
    clash: f64,
}

#[allow(clippy::too_many_arguments)]
fn score_pose_fast(
    rec: &[DockAtom],
    grid: &SpatialGrid,
    lig: &[DockAtom],
    lig_cen: [f64; 3],
    rot: &[[f64; 3]; 3],
    tr: [f64; 3],
    has_rec_hotspots: bool,
    has_lig_hotspots: bool,
) -> RawScore {
    let mut shape = 0.0_f64;
    let mut elec = 0.0_f64;
    let mut hydro = 0.0_f64;
    let mut air = 0.0_f64;
    let mut clash = 0.0_f64;

    for la in lig {
        let lp = apply_rt(la.coords, lig_cen, rot, tr);
        grid.for_each_nearby(lp, |ri| {
            let ra = &rec[ri];
            let dx = lp[0] - ra.coords[0];
            let dy = lp[1] - ra.coords[1];
            let dz = lp[2] - ra.coords[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > 36.0 {
                return;
            }
            let d = d2.sqrt().max(0.2);
            let r_sum = la.vdw + ra.vdw;
            if d < r_sum * 0.78 {
                let pen = r_sum * 0.78 - d;
                clash += 4.5 * pen * pen + 1.2 * pen;
            } else if d <= r_sum + 1.65 {
                // Favorable shape complementarity contact shell
                let w = if ra.is_surface { 1.0 } else { 0.35 };
                shape -= 0.14 * w;
                // Hydrophobic desolvation complementarity
                if la.hydro > 0.15 && ra.hydro > 0.15 {
                    hydro -= 0.16 * la.hydro * ra.hydro;
                }
            }
            // Screened Coulombic electrostatics
            if la.charge.abs() > 0.05 && ra.charge.abs() > 0.05 && d < 6.0 {
                elec += (1.8 * la.charge * ra.charge / d.max(2.2)).clamp(-1.5, 1.5);
            }
            // HADDOCK-style Ambiguous Interaction Restraint (AIR) bonus for hotspot pairing
            if (has_rec_hotspots || has_lig_hotspots) && d <= 5.5 {
                let mult = match (ra.is_hotspot, la.is_hotspot) {
                    (true, true) => 0.45,
                    (true, false) if !has_lig_hotspots => 0.25,
                    (false, true) if !has_rec_hotspots => 0.25,
                    (true, false) | (false, true) => 0.08,
                    (false, false) => 0.0,
                };
                if mult > 0.0 {
                    air -= mult * (1.0 - (d / 6.0));
                }
            }
        });
    }

    let total = shape + elec + hydro + air + clash;
    RawScore {
        total,
        shape,
        elec,
        hydro,
        air,
        clash,
    }
}

/// Generate uniform SO(3) Euler angles using Fibonacci sphere axis + twist angle.
fn sample_so3_rotations(count: usize) -> Vec<[f64; 3]> {
    let n = count.clamp(12, 240);
    let n_twist = 4usize;
    let n_dir = (n / n_twist).max(4);
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut rots = Vec::with_capacity(n_dir * n_twist);
    for i in 0..n_dir {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / (n_dir as f64);
        let rx = y.clamp(-1.0, 1.0).acos() - PI * 0.5;
        let ry = (golden * (i as f64)) % TAU;
        for t in 0..n_twist {
            let rz = TAU * (t as f64) / (n_twist as f64);
            rots.push([rx, ry, rz]);
        }
    }
    rots
}

/// Sample anchor positions around the receptor surface (either around hotspot centroid or blind Fibonacci shell).
fn sample_receptor_anchors(
    rec: &[DockAtom],
    lig_radius: f64,
    num_anchors: usize,
) -> Vec<[f64; 3]> {
    let rec_cen = centroid_of(rec);
    let hotspots: Vec<&DockAtom> = rec.iter().filter(|a| a.is_hotspot).collect();

    if !hotspots.is_empty() {
        let mut h_cen = [0.0; 3];
        for h in &hotspots {
            h_cen[0] += h.coords[0];
            h_cen[1] += h.coords[1];
            h_cen[2] += h.coords[2];
        }
        let inv = 1.0 / (hotspots.len() as f64);
        h_cen = [h_cen[0] * inv, h_cen[1] * inv, h_cen[2] * inv];

        // Outward normal from receptor core through hotspot patch
        let raw_out = [
            h_cen[0] - rec_cen[0],
            h_cen[1] - rec_cen[1],
            h_cen[2] - rec_cen[2],
        ];
        let l = (raw_out[0] * raw_out[0] + raw_out[1] * raw_out[1] + raw_out[2] * raw_out[2])
            .sqrt()
            .max(1e-6);
        let u = [raw_out[0] / l, raw_out[1] / l, raw_out[2] / l];
        let ref_v = if u[2].abs() < 0.85 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let t1 = [
            u[1] * ref_v[2] - u[2] * ref_v[1],
            u[2] * ref_v[0] - u[0] * ref_v[2],
            u[0] * ref_v[1] - u[1] * ref_v[0],
        ];
        let lt1 = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2])
            .sqrt()
            .max(1e-6);
        let t1 = [t1[0] / lt1, t1[1] / lt1, t1[2] / lt1];
        let t2 = [
            u[1] * t1[2] - u[2] * t1[1],
            u[2] * t1[0] - u[0] * t1[2],
            u[0] * t1[1] - u[1] * t1[0],
        ];

        let mut anchors = Vec::new();
        let standoff = (lig_radius * 0.72).clamp(3.2, 11.0);
        for d_off in [standoff * 0.75, standoff, standoff * 1.25] {
            anchors.push([
                h_cen[0] + u[0] * d_off,
                h_cen[1] + u[1] * d_off,
                h_cen[2] + u[2] * d_off,
            ]);
            for k in 0..6 {
                let ang = TAU * (k as f64) / 6.0;
                let r_lat = 4.2;
                anchors.push([
                    h_cen[0] + u[0] * d_off + t1[0] * r_lat * ang.cos() + t2[0] * r_lat * ang.sin(),
                    h_cen[1] + u[1] * d_off + t1[1] * r_lat * ang.cos() + t2[1] * r_lat * ang.sin(),
                    h_cen[2] + u[2] * d_off + t1[2] * r_lat * ang.cos() + t2[2] * r_lat * ang.sin(),
                ]);
            }
        }
        anchors.truncate(num_anchors.max(12));
        return anchors;
    }

    // Blind surface docking: shoot rays from receptor centroid along Fibonacci directions
    let n_dirs = num_anchors.clamp(12, 48);
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut anchors = Vec::with_capacity(n_dirs);
    for i in 0..n_dirs {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / (n_dirs as f64);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let phi = golden * (i as f64);
        let dir = [r * phi.cos(), y, r * phi.sin()];
        // Find outermost receptor atom along this ray direction
        let mut max_proj = 4.0_f64;
        for a in rec {
            let v = [
                a.coords[0] - rec_cen[0],
                a.coords[1] - rec_cen[1],
                a.coords[2] - rec_cen[2],
            ];
            let proj = v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2];
            if proj > max_proj {
                max_proj = proj;
            }
        }
        let dist = max_proj + (lig_radius * 0.72).clamp(3.0, 9.5);
        anchors.push([
            rec_cen[0] + dir[0] * dist,
            rec_cen[1] + dir[1] * dist,
            rec_cen[2] + dir[2] * dist,
        ]);
    }
    anchors
}

/// Run pure-Rust rigid-body Protein–Protein Docking with optional hotspot AIR restraints.
pub fn run_ppi_docking(
    receptor: &Biomolecule,
    ligand: &Biomolecule,
    cfg: &PpiDockConfig,
) -> Result<PpiDockReport, String> {
    let t0 = std::time::Instant::now();
    let rec_atoms = extract_dock_atoms(receptor, &cfg.receptor_chains, &cfg.receptor_hotspots);
    let lig_atoms = extract_dock_atoms(ligand, &cfg.ligand_chains, &cfg.ligand_hotspots);
    if rec_atoms.is_empty() || lig_atoms.is_empty() {
        return Err("receptor or ligand contains zero protein atoms for PPI docking".to_string());
    }

    let lig_cen = centroid_of(&lig_atoms);
    let lig_rad = radius_of(&lig_atoms, lig_cen);
    let grid = SpatialGrid::build(&rec_atoms, 6.0);
    let has_rec_hot = rec_atoms.iter().any(|a| a.is_hotspot);
    let has_lig_hot = lig_atoms.iter().any(|a| a.is_hotspot);

    let anchors = sample_receptor_anchors(&rec_atoms, lig_rad, cfg.num_anchors);
    let rots = sample_so3_rotations(cfg.num_rotations);

    // Coarse global search (parallelized over anchor × rotation pairs)
    let tasks: Vec<([f64; 3], [f64; 3])> = anchors
        .iter()
        .flat_map(|&anc| rots.iter().map(move |&eul| (anc, eul)))
        .collect();
    let poses_evaluated = tasks.len();

    let mut scored: Vec<(RawScore, [f64; 3], [f64; 3])> = tasks
        .par_iter()
        .map(|&(anc, eul)| {
            let rot = mat3_from_euler(eul[0], eul[1], eul[2]);
            let sc = score_pose_fast(
                &rec_atoms,
                &grid,
                &lig_atoms,
                lig_cen,
                &rot,
                anc,
                has_rec_hot,
                has_lig_hot,
            );
            (sc, anc, eul)
        })
        .collect();

    scored.sort_by(|a, b| a.0.total.total_cmp(&b.0.total));
    scored.truncate(32);

    // Continuous 6-DOF local coordinate-descent refinement on top 32 candidates
    let refined: Vec<(RawScore, [f64; 3], [f64; 3])> = scored
        .into_par_iter()
        .map(|(mut best_sc, mut best_tr, mut best_eul)| {
            for &(step_t, step_r) in &[(1.6_f64, 0.22_f64), (0.7, 0.10), (0.3, 0.04)] {
                for _iter in 0..3 {
                    let mut improved = false;
                    for axis in 0..3 {
                        for dir in [-1.0_f64, 1.0_f64] {
                            let mut tr = best_tr;
                            tr[axis] += dir * step_t;
                            let rot = mat3_from_euler(best_eul[0], best_eul[1], best_eul[2]);
                            let sc = score_pose_fast(
                                &rec_atoms,
                                &grid,
                                &lig_atoms,
                                lig_cen,
                                &rot,
                                tr,
                                has_rec_hot,
                                has_lig_hot,
                            );
                            if sc.total < best_sc.total {
                                best_sc = sc;
                                best_tr = tr;
                                improved = true;
                            }
                        }
                    }
                    for axis in 0..3 {
                        for dir in [-1.0_f64, 1.0_f64] {
                            let mut eul = best_eul;
                            eul[axis] += dir * step_r;
                            let rot = mat3_from_euler(eul[0], eul[1], eul[2]);
                            let sc = score_pose_fast(
                                &rec_atoms,
                                &grid,
                                &lig_atoms,
                                lig_cen,
                                &rot,
                                best_tr,
                                has_rec_hot,
                                has_lig_hot,
                            );
                            if sc.total < best_sc.total {
                                best_sc = sc;
                                best_eul = eul;
                                improved = true;
                            }
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }
            (best_sc, best_tr, best_eul)
        })
        .collect();

    let mut refined_sorted = refined;
    refined_sorted.sort_by(|a, b| a.0.total.total_cmp(&b.0.total));

    // Greedy ligand-Cα RMSD clustering
    let ca_indices: Vec<usize> = lig_atoms
        .iter()
        .enumerate()
        .filter(|(_, a)| a.is_ca)
        .map(|(i, _)| i)
        .collect();
    let sample_idx: Vec<usize> = if ca_indices.is_empty() {
        (0..lig_atoms.len()).step_by(3).collect()
    } else {
        ca_indices
    };

    type ClusterEntry = (RawScore, [f64; 3], [f64; 3], Vec<[f64; 3]>, usize);
    let mut clusters: Vec<ClusterEntry> = Vec::new();
    for (sc, tr, eul) in refined_sorted {
        let rot = mat3_from_euler(eul[0], eul[1], eul[2]);
        let ca_pts: Vec<[f64; 3]> = sample_idx
            .iter()
            .map(|&i| apply_rt(lig_atoms[i].coords, lig_cen, &rot, tr))
            .collect();
        let mut merged = false;
        for cl in &mut clusters {
            let sq: f64 = cl
                .3
                .iter()
                .zip(&ca_pts)
                .map(|(a, b)| {
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    let dz = a[2] - b[2];
                    dx * dx + dy * dy + dz * dz
                })
                .sum();
            let rmsd = (sq / (ca_pts.len().max(1) as f64)).sqrt();
            if rmsd < cfg.cluster_rmsd_a {
                cl.4 += 1;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((sc, tr, eul, ca_pts, 1));
            if clusters.len() >= cfg.top_k.max(1) {
                break;
            }
        }
    }

    // Build exact full-atom interface metrics (ΔBSA, H-bonds, salt bridges, clashes) for each clustered pose
    let rec_sasa = compute_sasa(&receptor.atoms, 1.4, 24);
    let rec_sasa_sum: f64 = rec_sasa.iter().sum();
    let lig_sasa = compute_sasa(&ligand.atoms, 1.4, 24);
    let lig_sasa_sum: f64 = lig_sasa.iter().sum();

    let mut poses = Vec::with_capacity(clusters.len());
    for (idx, (sc, tr, eul, _, cluster_size)) in clusters.into_iter().enumerate() {
        let rot = mat3_from_euler(eul[0], eul[1], eul[2]);
        let mut transformed = Vec::with_capacity(ligand.atoms.len());
        let mut merged_mol = receptor.clone();
        let mut lig_shifted = ligand.clone();

        for a in &mut lig_shifted.atoms {
            let p = apply_rt(a.coords, lig_cen, &rot, tr);
            a.coords = p;
            transformed.push(p);
            if a.chain == 'A' && receptor.chain('A').is_some() {
                a.chain = 'L';
            }
        }
        for a in &lig_shifted.atoms {
            merged_mol.atoms.push(a.clone());
        }

        let complex_sasa: f64 = compute_sasa(&merged_mol.atoms, 1.4, 24).iter().sum();
        let bsa = ((rec_sasa_sum + lig_sasa_sum - complex_sasa).max(0.0) * 10.0).round() / 10.0;
        let hbonds = detect_hbonds_between(receptor, None, &lig_shifted, None, 3.6, 115.0);
        let clashes = detect_clashes_between(receptor, None, &lig_shifted, None, 0.72);
        let contacts = detect_contacts_between(receptor, None, &lig_shifted, None, 4.5, 500);

        let mut salt_bridges = 0usize;
        for c in &contacts {
            let qa = receptor.atoms[c.atom_a].formal_charge;
            let qb = lig_shifted.atoms[c.atom_b].formal_charge;
            if qa * qb < -0.5 && c.distance_a <= 4.2 {
                salt_bridges += 1;
            }
        }

        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        poses.push(PpiDockPose {
            rank: idx + 1,
            composite_score: r2(sc.total),
            shape_comp_score: r2(sc.shape),
            electrostatics_score: r2(sc.elec),
            hydrophobic_score: r2(sc.hydro),
            hotspot_air_score: r2(sc.air),
            clash_penalty: r2(sc.clash),
            interface_bsa_a2: bsa,
            hbond_count: hbonds.len(),
            salt_bridge_count: salt_bridges,
            contact_count: contacts.len(),
            steric_clash_count: clashes.len(),
            cluster_size,
            ligand_centroid: [r2(tr[0]), r2(tr[1]), r2(tr[2])],
            translation: tr,
            euler_zyx_rad: eul,
            transformed_ligand_coords: transformed,
        });
    }

    let mode = if has_rec_hot || has_lig_hot {
        "Hotspot-Guided (HADDOCK AIR)".to_string()
    } else {
        "Blind Global Surface Docking".to_string()
    };

    Ok(PpiDockReport {
        receptor_title: receptor.title.clone(),
        ligand_title: ligand.title.clone(),
        mode,
        poses_evaluated,
        elapsed_ms: t0.elapsed().as_millis(),
        poses,
    })
}

/// Export docked receptor + top PPI ligand poses as a multi-MODEL PDB openable directly in BiomolCraft.
#[must_use]
pub fn write_ppi_dock_multimodel_pdb(
    receptor: &Biomolecule,
    ligand: &Biomolecule,
    report: &PpiDockReport,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "REMARK   1 BIOMOLCRAFT PURE-RUST PPI DOCKING ({} poses, {})",
        report.poses.len(),
        report.mode
    );
    let lig_chain_fallback = if receptor.chain('A').is_some() && ligand.chain('A').is_some() {
        Some('L')
    } else {
        None
    };

    for pose in &report.poses {
        let _ = writeln!(
            out,
            "MODEL     {:>4}\nREMARK   2 SCORE={:.2} BSA={:.1} HBONDS={} SALT={} CLASHES={}",
            pose.rank,
            pose.composite_score,
            pose.interface_bsa_a2,
            pose.hbond_count,
            pose.salt_bridge_count,
            pose.steric_clash_count
        );
        let mut ser = 1usize;
        for a in &receptor.atoms {
            let rec_kw = if a.is_hetatm { "HETATM" } else { "ATOM  " };
            let _ = writeln!(
                out,
                "{rec_kw}{:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}",
                ser % 100_000,
                a.name,
                a.res_name,
                a.chain,
                a.res_seq,
                a.icode,
                a.coords[0],
                a.coords[1],
                a.coords[2],
                a.occupancy,
                a.b_factor,
                a.element
            );
            ser += 1;
        }
        out.push_str("TER\n");
        for (i, a) in ligand.atoms.iter().enumerate() {
            let p = pose
                .transformed_ligand_coords
                .get(i)
                .copied()
                .unwrap_or(a.coords);
            let ch = lig_chain_fallback.unwrap_or(a.chain);
            let rec_kw = if a.is_hetatm { "HETATM" } else { "ATOM  " };
            let _ = writeln!(
                out,
                "{rec_kw}{:>5} {:<4} {:>3} {}{:>4}{}   {:>8.3}{:>8.3}{:>8.3}{:>6.2}{:>6.2}          {:>2}",
                ser % 100_000,
                a.name,
                a.res_name,
                ch,
                a.res_seq,
                a.icode,
                p[0],
                p[1],
                p[2],
                a.occupancy,
                a.b_factor,
                a.element
            );
            ser += 1;
        }
        out.push_str("TER\nENDMDL\n");
    }
    out.push_str("END\n");
    out
}

/// Render a Markdown summary table of PPI rigid-body docking poses.
#[must_use]
pub fn render_ppi_dock_markdown(rep: &PpiDockReport) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# BiomolCraft Protein–Protein Docking: {} + {}\n",
        rep.receptor_title, rep.ligand_title
    );
    let _ = writeln!(
        md,
        "- **Mode:** {} | **Poses Sampled:** `{}` | **Elapsed:** `{} ms`",
        rep.mode, rep.poses_evaluated, rep.elapsed_ms
    );
    md.push_str("\n| Rank | Composite | Shape | Hydro | Elec | AIR | ΔBSA (Å²) | H-Bonds | Salt | Clashes | Cluster |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for p in &rep.poses {
        let _ = writeln!(
            md,
            "| #{} | **{:.2}** | {:.2} | {:.2} | {:.2} | {:.2} | {:.1} | {} | {} | {} | {} |",
            p.rank,
            p.composite_score,
            p.shape_comp_score,
            p.hydrophobic_score,
            p.electrostatics_score,
            p.hotspot_air_score,
            p.interface_bsa_a2,
            p.hbond_count,
            p.salt_bridge_count,
            p.steric_clash_count,
            p.cluster_size
        );
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftbio_struct::parse_pdb;

    fn mini_partner_pdb(chain: char, res_name: &str, shift_x: f64) -> String {
        let mut s = String::new();
        let mut ser = 1usize;
        for i in 1..=6 {
            let x = shift_x + (i as f64) * 1.6;
            let y = ((i as f64) * 0.9).sin() * 1.4;
            let z = ((i as f64) * 0.6).cos() * 1.2;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  CA  {res_name} {chain}{i:>4}    {x:>8.3}{y:>8.3}{z:>8.3}  1.00 20.00           C"
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  CB  {res_name} {chain}{i:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           C",
                x,
                y + 1.3,
                z
            );
            ser += 1;
            let _ = writeln!(
                s,
                "ATOM  {ser:>5}  O   {res_name} {chain}{i:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00 20.00           O",
                x,
                y - 1.2,
                z
            );
            ser += 1;
        }
        s.push_str("END\n");
        s
    }

    #[test]
    fn ppi_docking_docks_complementary_partners_with_positive_bsa()
    -> Result<(), Box<dyn std::error::Error>> {
        let rec = parse_pdb("rec", &mini_partner_pdb('A', "ASP", 0.0))?;
        let lig = parse_pdb("lig", &mini_partner_pdb('B', "LYS", 25.0))?;
        let cfg = PpiDockConfig {
            receptor_hotspots: vec![2, 3, 4],
            ligand_hotspots: vec![2, 3],
            num_rotations: 24,
            num_anchors: 12,
            top_k: 5,
            ..PpiDockConfig::default()
        };
        let rep = run_ppi_docking(&rec, &lig, &cfg)?;
        assert!(!rep.poses.is_empty());
        assert!(
            rep.poses[0].interface_bsa_a2 > 50.0,
            "expected positive buried surface area, got {}",
            rep.poses[0].interface_bsa_a2
        );
        let multi = write_ppi_dock_multimodel_pdb(&rec, &lig, &rep);
        assert!(multi.contains("MODEL        1") && multi.contains("ENDMDL"));
        Ok(())
    }
}
