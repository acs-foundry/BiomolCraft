#![forbid(unsafe_code)]

//! Opt-In De Novo Protein Design & AI Folding Bridges (`$CRAFT_DATA_DIR/envs/proteindesign`):
//! - Probes isolated GPU runtime (`CUDA`, `ProteinMPNN` / `LigandMPNN`, `ThermoMPNN`, `ESM2`,
//!   `Boltz-2` / `Chai-1`, `RFdiffusion`).
//! - Executes live **ProteinMPNN / LigandMPNN** inverse folding directly from `BiomolCraft`
//!   parsing native `seq_recovery`, `score`, and `global_score` metrics + optional `ESM2` /
//!   `Boltz-2` Design→Fold→Filter triage.
//! - Analyzes `.a3m` / `.fasta` multiple sequence alignments to compute per-position coverage
//!   depth, sequence identity, effective depth (`Neff`), and ColabFold-style MSA coverage SVGs.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use craftbio_report::{craft_data_dir, escape_markup};
use serde::{Deserialize, Serialize};

/// Input specification for staging or executing a de novo protein/nanobody binder campaign.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeNovoRequest {
    pub campaign_name: String,
    pub target_pdb_path: String,
    pub target_chain: char,
    pub target_residue_range: String,
    pub hotspot_residues: Vec<String>,
    pub binder_length_min: usize,
    pub binder_length_max: usize,
    pub num_designs: usize,
    pub mpnn_seqs_per_backbone: usize,
    pub cofold_backend: String,
}

/// Detected availability of optional external AI binder tools on the local host.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolAvailability {
    pub dockcraft_cli: bool,
    pub python3: bool,
    pub proteindesign_env: Option<String>,
    pub cuda_ready: bool,
    pub rfdiffusion_env: bool,
    pub proteinmpnn_env: bool,
    pub thermompnn_env: bool,
    pub esm2_env: bool,
    pub boltz_or_chai: bool,
    pub note: String,
}

/// Staged zero-download de novo binder pipeline scripts + validation gates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeNovoStagePlan {
    pub campaign_name: String,
    pub toolchain: ToolAvailability,
    pub rfdiffusion_contig: String,
    pub rfdiffusion_command: String,
    pub proteinmpnn_fixed_chains_jsonl: String,
    pub proteinmpnn_command: String,
    pub esm2_scoring_script: String,
    pub dockcraft_cofold_command: String,
    pub go_nogo_gates: Vec<String>,
    pub wetlab_validation_controls: Vec<String>,
}

/// Configuration for live ProteinMPNN / LigandMPNN inverse folding execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpnnRunConfig {
    pub input_pdb: PathBuf,
    pub design_chains: Vec<char>,
    pub fixed_positions: Vec<String>,
    pub num_seqs: usize,
    pub sampling_temp: f64,
    pub omit_aas: String,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub use_ligand_mpnn: bool,
}

impl Default for MpnnRunConfig {
    fn default() -> Self {
        Self {
            input_pdb: PathBuf::new(),
            design_chains: vec!['A'],
            fixed_positions: Vec::new(),
            num_seqs: 8,
            sampling_temp: 0.1,
            omit_aas: "C".to_string(),
            seed: 42,
            out_dir: PathBuf::from("mpnn_design_out"),
            use_ligand_mpnn: false,
        }
    }
}

/// Single designed sequence returned by ProteinMPNN / LigandMPNN.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpnnDesignCandidate {
    pub sample_id: usize,
    pub header: String,
    pub sequence: String,
    pub score: f64,
    pub global_score: f64,
    pub seq_recovery: f64,
    pub temperature: f64,
    pub esm2_pll: Option<f64>,
}

/// Structured output of a live ProteinMPNN / LigandMPNN inverse folding run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpnnRunReport {
    pub engine: String,
    pub input_pdb: String,
    pub native_sequence: String,
    pub design_chains: Vec<char>,
    pub mean_seq_recovery: f64,
    pub best_score: f64,
    pub elapsed_seconds: f64,
    pub fasta_path: String,
    pub candidates: Vec<MpnnDesignCandidate>,
}

/// Per-position depth & sequence identity summary from an `.a3m` or `.fasta` MSA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MsaCoverageReport {
    pub query_name: String,
    pub query_length: usize,
    pub total_sequences: usize,
    pub neff_80: f64,
    pub mean_depth: f64,
    pub min_depth: usize,
    pub max_depth: usize,
    pub low_coverage_positions: usize,
    pub per_pos_depth: Vec<usize>,
    pub per_pos_mean_identity: Vec<f64>,
    pub verdict: String,
}

fn command_exists(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Locate the isolated CraftBio ProteinDesign Python binary (`$CRAFT_DATA_DIR/envs/proteindesign/bin/python`).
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

/// Probe locally installed optional external AI binder tools without downloading any weights.
#[must_use]
pub fn probe_denovo_toolchain() -> ToolAvailability {
    let dockcraft_cli = command_exists("dockcraft-cli");
    let python3 = command_exists("python3");
    let pd_py = resolve_proteindesign_python();
    let data_dir = craft_data_dir();
    let runner = data_dir.join("scripts/craft_proteindesign_runner.py");

    let mut cuda_ready = false;
    let mut esm2_env = false;
    let mut thermompnn_env = data_dir
        .join("models/thermompnn/thermoMPNN_default.pt")
        .is_file();
    let mut proteinmpnn_env = std::env::var("PROTEINMPNN_DIR").is_ok()
        || command_exists("protein_mpnn_run.py")
        || data_dir
            .join("models/proteinmpnn/vanilla_model_weights/v_48_020.pt")
            .is_file();
    let mut boltz_or_chai = command_exists("boltz")
        || command_exists("chai-lab")
        || data_dir.join("envs/proteindesign/bin/boltz").is_file()
        || data_dir.join("envs/cofold/bin/boltz").is_file();
    let rfdiffusion_env = std::env::var("RFDIFFUSION_DIR").is_ok()
        || command_exists("run_inference.py")
        || data_dir.join("models/rfdiffusion").is_dir();

    if let Some(ref py) = pd_py {
        let probe_cmd = "import json, importlib.util;\
            torch_ok = importlib.util.find_spec('torch') is not None;\
            cuda_ok = False;\
            exec('import torch; cuda_ok = bool(torch.cuda.is_available())') if torch_ok else None;\
            esm_ok = importlib.util.find_spec('transformers') is not None or importlib.util.find_spec('esm') is not None;\
            boltz_ok = importlib.util.find_spec('boltz') is not None;\
            print(json.dumps({'cuda': cuda_ok, 'esm': esm_ok, 'boltz': boltz_ok}))";
        if let Ok(out) = Command::new(py).args(["-c", probe_cmd]).output()
            && out.status.success()
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        {
            cuda_ready = v
                .get("cuda")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            esm2_env = v
                .get("esm")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if v.get("boltz")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                boltz_or_chai = true;
            }
        }
        if runner.is_file() && data_dir.join("models/proteinmpnn").is_dir() {
            proteinmpnn_env = true;
        }
        if runner.is_file() && data_dir.join("models/thermompnn").is_dir() {
            thermompnn_env = true;
        }
    }

    let note = if pd_py.is_some()
        && (proteinmpnn_env || thermompnn_env || esm2_env || boltz_or_chai)
    {
        format!(
            "Live CraftBio ProteinDesign GPU runtime detected (CUDA={cuda_ready}, ProteinMPNN={proteinmpnn_env}, ThermoMPNN={thermompnn_env}, ESM2={esm2_env}, Boltz/Chai={boltz_or_chai})."
        )
    } else if rfdiffusion_env && proteinmpnn_env && boltz_or_chai {
        "Full external generative binder stack detected on host.".to_string()
    } else {
        "Opt-in dry-run staging mode (0 GB extra AI weights installed): reproducible scripts generated for local GPU or HPC execution.".to_string()
    };

    ToolAvailability {
        dockcraft_cli,
        python3,
        proteindesign_env: pd_py.map(|p| p.display().to_string()),
        cuda_ready,
        rfdiffusion_env,
        proteinmpnn_env,
        thermompnn_env,
        esm2_env,
        boltz_or_chai,
        note,
    }
}

/// Parse ProteinMPNN / LigandMPNN FASTA output headers (`>T=0.1, sample=1, score=..., global_score=..., seq_recovery=...`).
#[must_use]
pub fn parse_mpnn_fasta_output(fasta_text: &str) -> (String, Vec<MpnnDesignCandidate>) {
    let mut records: Vec<(String, String)> = Vec::new();
    let mut cur_hdr = String::new();
    let mut cur_seq = String::new();
    for line in fasta_text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('>') {
            if !cur_hdr.is_empty() {
                records.push((cur_hdr, cur_seq));
                cur_seq = String::new();
            }
            cur_hdr = rest.to_string();
        } else if !t.is_empty() {
            cur_seq.push_str(t);
        }
    }
    if !cur_hdr.is_empty() {
        records.push((cur_hdr, cur_seq));
    }

    let mut native_seq = String::new();
    let mut candidates = Vec::new();
    let extract_f64 = |hdr: &str, key: &str| -> Option<f64> {
        for part in hdr.split(',') {
            let p = part.trim();
            if let Some(val) = p.strip_prefix(key)
                && let Ok(v) = val.trim().parse::<f64>()
            {
                return Some(v);
            }
        }
        None
    };

    for (idx, (hdr, seq)) in records.into_iter().enumerate() {
        if idx == 0 && !hdr.contains("sample=") {
            native_seq = seq;
            continue;
        }
        let sample_id = extract_f64(&hdr, "sample=")
            .map_or(candidates.len() + 1, |v| v.round().max(1.0) as usize);
        let score = extract_f64(&hdr, "score=").unwrap_or(0.0);
        let global_score = extract_f64(&hdr, "global_score=").unwrap_or(score);
        let temperature = extract_f64(&hdr, "T=").unwrap_or(0.1);
        let seq_recovery = extract_f64(&hdr, "seq_recovery=").unwrap_or_else(|| {
            if native_seq.is_empty() {
                0.0
            } else {
                let matches = native_seq
                    .bytes()
                    .zip(seq.bytes())
                    .filter(|(a, b)| a == b)
                    .count();
                matches as f64 / (native_seq.len().max(1) as f64)
            }
        });
        candidates.push(MpnnDesignCandidate {
            sample_id,
            header: hdr,
            sequence: seq,
            score: (score * 10000.0).round() / 10000.0,
            global_score: (global_score * 10000.0).round() / 10000.0,
            seq_recovery: (seq_recovery * 10000.0).round() / 10000.0,
            temperature,
            esm2_pll: None,
        });
    }
    candidates.sort_by(|a, b| a.score.total_cmp(&b.score));
    (native_seq, candidates)
}

/// Execute live ProteinMPNN / LigandMPNN inverse folding via `$CRAFT_DATA_DIR/envs/proteindesign`.
pub fn run_proteinmpnn_design(cfg: &MpnnRunConfig) -> Result<MpnnRunReport, String> {
    let py = resolve_proteindesign_python().ok_or_else(|| {
        "ProteinDesign environment not found (expected $CRAFT_DATA_DIR/envs/proteindesign/bin/python)"
            .to_string()
    })?;
    let runner = craft_data_dir().join("scripts/craft_proteindesign_runner.py");
    if !runner.is_file() {
        return Err(format!(
            "CraftBio ProteinDesign runner missing at {}",
            runner.display()
        ));
    }
    std::fs::create_dir_all(&cfg.out_dir).map_err(|e| e.to_string())?;
    let chains_str: String = cfg
        .design_chains
        .iter()
        .map(char::to_string)
        .collect::<Vec<_>>()
        .join(",");

    let mut cmd = Command::new(&py);
    cmd.arg(&runner)
        .arg(if cfg.use_ligand_mpnn {
            "ligandmpnn"
        } else {
            "proteinmpnn"
        })
        .arg("--pdb")
        .arg(&cfg.input_pdb)
        .arg("--chains")
        .arg(&chains_str)
        .arg("--num-seqs")
        .arg(cfg.num_seqs.clamp(1, 64).to_string())
        .arg("--temp")
        .arg(format!("{:.3}", cfg.sampling_temp.clamp(0.01, 1.5)))
        .arg("--omit-aas")
        .arg(&cfg.omit_aas)
        .arg("--seed")
        .arg(cfg.seed.to_string())
        .arg("--out-dir")
        .arg(&cfg.out_dir);
    if !cfg.fixed_positions.is_empty() {
        cmd.arg("--fixed-positions")
            .arg(cfg.fixed_positions.join(","));
    }

    let out = cmd
        .output()
        .map_err(|e| format!("failed to launch ProteinMPNN: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ProteinMPNN exited with {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    serde_json::from_slice::<MpnnRunReport>(&out.stdout).map_err(|e| {
        format!(
            "invalid JSON from ProteinMPNN runner: {e} (stdout={})",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

/// Analyze an `.a3m` or aligned `.fasta` MSA for per-position coverage depth, identity, and `Neff`.
pub fn analyze_msa_coverage(msa_text: &str) -> Result<MsaCoverageReport, String> {
    let mut seqs: Vec<(String, String)> = Vec::new();
    let mut cur_name = String::new();
    let mut cur_seq = String::new();
    for line in msa_text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(hdr) = t.strip_prefix('>') {
            if !cur_seq.is_empty() {
                seqs.push((cur_name, cur_seq));
                cur_seq = String::new();
            }
            cur_name = hdr.split_whitespace().next().unwrap_or("query").to_string();
        } else {
            // Strip A3M lowercase insertion characters so every row aligns cleanly to query columns
            for ch in t.chars() {
                if !ch.is_ascii_lowercase() && !ch.is_whitespace() {
                    cur_seq.push(ch);
                }
            }
        }
    }
    if !cur_seq.is_empty() {
        seqs.push((cur_name, cur_seq));
    }
    if seqs.is_empty() {
        return Err("empty MSA alignment".to_string());
    }

    let query_name = seqs[0].0.clone();
    let query_bytes: Vec<u8> = seqs[0]
        .1
        .bytes()
        .filter(|&b| b != b'-' && b != b'.')
        .collect();
    let qlen = query_bytes.len();
    if qlen == 0 {
        return Err("query sequence in MSA has length 0".to_string());
    }

    // Track query column indices in raw first sequence
    let q_cols: Vec<usize> = seqs[0]
        .1
        .bytes()
        .enumerate()
        .filter(|&(_, b)| b != b'-' && b != b'.')
        .map(|(i, _)| i)
        .collect();

    let mut depth = vec![0usize; qlen];
    let mut id_sum = vec![0.0_f64; qlen];
    let mut norm_rows: Vec<Vec<u8>> = Vec::with_capacity(seqs.len());

    for (_, raw) in &seqs {
        let rb = raw.as_bytes();
        let mut row = vec![b'-'; qlen];
        let mut aligned_cnt = 0usize;
        let mut identical_cnt = 0usize;
        for (pos, &col) in q_cols.iter().enumerate() {
            let b = rb.get(col).copied().unwrap_or(b'-');
            row[pos] = b;
            if b != b'-' && b != b'.' && b != b'X' {
                aligned_cnt += 1;
                if b == query_bytes[pos] {
                    identical_cnt += 1;
                }
            }
        }
        let seq_id = if aligned_cnt > 0 {
            identical_cnt as f64 / aligned_cnt as f64
        } else {
            0.0
        };
        for (pos, &b) in row.iter().enumerate() {
            if b != b'-' && b != b'.' {
                depth[pos] += 1;
                id_sum[pos] += seq_id;
            }
        }
        norm_rows.push(row);
    }

    // Compute Neff at 80% identity clustering (capped at first 512 rows for sub-millisecond speed)
    let sample_n = norm_rows.len().min(512);
    let mut neff = 0.0_f64;
    for i in 0..sample_n {
        let mut cluster_neighbors = 0usize;
        for j in 0..sample_n {
            let mut both = 0usize;
            let mut same = 0usize;
            for k in 0..qlen {
                let a = norm_rows[i][k];
                let b = norm_rows[j][k];
                if a != b'-' && b != b'-' {
                    both += 1;
                    if a == b {
                        same += 1;
                    }
                }
            }
            if both > 0 && (same as f64 / both as f64) >= 0.80 {
                cluster_neighbors += 1;
            }
        }
        neff += 1.0 / (cluster_neighbors.max(1) as f64);
    }
    if norm_rows.len() > sample_n {
        neff *= (norm_rows.len() as f64) / (sample_n as f64);
    }

    let per_pos_mean_identity: Vec<f64> = depth
        .iter()
        .zip(&id_sum)
        .map(|(&d, &s)| {
            if d > 0 {
                ((s / d as f64) * 1000.0).round() / 1000.0
            } else {
                0.0
            }
        })
        .collect();

    let min_depth = depth.iter().copied().min().unwrap_or(0);
    let max_depth = depth.iter().copied().max().unwrap_or(0);
    let mean_depth = ((depth.iter().sum::<usize>() as f64 / qlen as f64) * 10.0).round() / 10.0;
    let low_coverage_positions = depth.iter().filter(|&&d| d < 30).count();

    let verdict = if neff >= 100.0 && low_coverage_positions == 0 {
        "Deep MSA (High AlphaFold2/Boltz-2 structural reliability)".to_string()
    } else if neff >= 30.0 {
        "Moderate MSA (Good fold confidence; inspect low-depth regions)".to_string()
    } else {
        "Shallow / Orphan MSA (Neff < 30; rely on ESMFold/pLDDT caution)".to_string()
    };

    Ok(MsaCoverageReport {
        query_name,
        query_length: qlen,
        total_sequences: seqs.len(),
        neff_80: (neff * 10.0).round() / 10.0,
        mean_depth,
        min_depth,
        max_depth,
        low_coverage_positions,
        per_pos_depth: depth,
        per_pos_mean_identity,
        verdict,
    })
}

/// Render an XSS-safe ColabFold-style MSA coverage & sequence-identity SVG plot.
#[must_use]
pub fn render_msa_coverage_svg(rep: &MsaCoverageReport) -> String {
    let w = 860.0_f64;
    let h = 300.0_f64;
    let pad_l = 64.0_f64;
    let pad_r = 24.0_f64;
    let pad_t = 48.0_f64;
    let pad_b = 42.0_f64;
    let pw = w - pad_l - pad_r;
    let ph = h - pad_t - pad_b;
    let n = rep.query_length.max(2);
    let max_d = (rep.max_depth.max(10) as f64) * 1.1;

    let mut depth_pts = String::new();
    let mut id_pts = String::new();
    for i in 0..rep.query_length {
        let x = pad_l + (i as f64 / (n - 1) as f64) * pw;
        let yd = (pad_t + ph) - (rep.per_pos_depth[i] as f64 / max_d) * ph;
        let yi = (pad_t + ph) - rep.per_pos_mean_identity[i].clamp(0.0, 1.0) * ph;
        let _ = write!(depth_pts, "{x:.1},{yd:.1} ");
        let _ = write!(id_pts, "{x:.1},{yi:.1} ");
    }

    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.0} {h:.0}\" width=\"{w:.0}\" height=\"{h:.0}\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n\
         <text x=\"{pad_l}\" y=\"22\" fill=\"#0f172a\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\">MSA Coverage Profile — {} (N={}, Neff={:.1}, Mean Depth={:.1})</text>\n\
         <text x=\"{pad_l}\" y=\"38\" fill=\"#475569\" font-family=\"sans-serif\" font-size=\"10\">{}</text>\n\
         <rect x=\"{pad_l}\" y=\"{pad_t}\" width=\"{pw:.1}\" height=\"{ph:.1}\" fill=\"#f8fafc\" stroke=\"#cbd5e1\"/>\n\
         <polyline fill=\"none\" stroke=\"#0f172a\" stroke-width=\"2.2\" points=\"{depth_pts}\"/>\n\
         <polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"1.6\" stroke-dasharray=\"5,3\" points=\"{id_pts}\"/>\n\
         <text x=\"8\" y=\"{:.1}\" fill=\"#0f172a\" font-family=\"monospace\" font-size=\"10\">Depth</text>\n\
         <text x=\"8\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">{}</text>\n\
         <text x=\"8\" y=\"{:.1}\" fill=\"#475569\" font-family=\"monospace\" font-size=\"10\">0</text>\n\
         <text x=\"{pad_l}\" y=\"{:.1}\" fill=\"#0f172a\" font-family=\"sans-serif\" font-size=\"10\">Black: Alignment Depth | Dashed Blue: Mean Sequence Identity (0–100%)</text>\n\
         </svg>\n",
        escape_markup(&rep.query_name),
        rep.total_sequences,
        rep.neff_80,
        rep.mean_depth,
        escape_markup(&rep.verdict),
        pad_t + 14.0,
        pad_t + 28.0,
        rep.max_depth,
        pad_t + ph,
        h - 12.0,
    )
}

/// Render Markdown summary for a live ProteinMPNN / LigandMPNN design run.
#[must_use]
pub fn render_mpnn_markdown(rep: &MpnnRunReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# {} Inverse Folding Report\n", rep.engine);
    let _ = writeln!(
        md,
        "- **Input PDB:** `{}` | **Designed Chains:** `{:?}` | **Elapsed:** `{:.2} s`",
        rep.input_pdb, rep.design_chains, rep.elapsed_seconds
    );
    let _ = writeln!(
        md,
        "- **Candidates:** `{}` | **Mean Seq Recovery:** **`{:.1}%`** | **Best MPNN Score:** `{:.4}`",
        rep.candidates.len(),
        rep.mean_seq_recovery * 100.0,
        rep.best_score
    );
    let _ = writeln!(md, "- **FASTA Output:** `{}`\n", rep.fasta_path);
    md.push_str("| Sample | Score | Global Score | Seq Recovery | Temp | Sequence (preview) |\n|---:|---:|---:|---:|---:|---|\n");
    for c in rep.candidates.iter().take(16) {
        let prev: String = c.sequence.chars().take(40).collect();
        let _ = writeln!(
            md,
            "| #{} | **{:.4}** | {:.4} | {:.1}% | {:.2} | `{prev}` |",
            c.sample_id,
            c.score,
            c.global_score,
            c.seq_recovery * 100.0,
            c.temperature
        );
    }
    md
}

/// Generate a complete, reproducible `RFdiffusion -> ProteinMPNN -> ESM2 -> DockCraft co-fold`
/// de novo binder staging package targeting user-specified 3D epitope hotspots.
#[must_use]
pub fn stage_denovo_binder(req: &DeNovoRequest) -> DeNovoStagePlan {
    let toolchain = probe_denovo_toolchain();
    let hotspots = if req.hotspot_residues.is_empty() {
        format!(
            "[{}10,{}15,{}20]",
            req.target_chain, req.target_chain, req.target_chain
        )
    } else {
        format!("[{}]", req.hotspot_residues.join(","))
    };
    let contig = format!(
        "[{}{}/0 {}-{}]",
        req.target_chain, req.target_residue_range, req.binder_length_min, req.binder_length_max
    );
    let rfdiffusion_command = format!(
        "python3 ${{RFDIFFUSION_DIR:-/opt/RFdiffusion}}/scripts/run_inference.py \\\n  inference.output_prefix=out_{name}/design \\\n  inference.input_pdb={pdb} \\\n  'contigmap.contigs={contig}' \\\n  'ppi.hotspot_res={hotspots}' \\\n  inference.num_designs={n} \\\n  denoiser.noise_scale_ca=0 denoiser.noise_scale_frame=0",
        name = req.campaign_name,
        pdb = req.target_pdb_path,
        n = req.num_designs.max(1)
    );

    let proteinmpnn_fixed_chains_jsonl = format!(
        "{{\"target\": [\"{}\"], \"designed\": [\"A\"]}}",
        req.target_chain
    );
    let proteinmpnn_command = format!(
        "biomolcraft-cli design-seq --pdb {pdb} --chains A --num-seqs {k} --temp 0.1 --omit-aas C --out-dir out_{name}/mpnn",
        pdb = req.target_pdb_path,
        name = req.campaign_name,
        k = req.mpnn_seqs_per_backbone.max(1)
    );

    let esm2_scoring_script = format!(
        "#!/usr/bin/env python3\n\
\"\"\"Opt-in ESM2/ThermoMPNN & BiomolCraft TAP developability filter for {name}.\"\"\"\n\
# 1. Run `biomolcraft-cli ddg --pdb <design.pdb> --chain A --backend auto` for ΔΔG_fold + DMS.\n\
# 2. Run `biomolcraft-cli module --name antibodies --pdb <design.pdb>` to eliminate TAP/PTM/MHC-II liabilities.\n",
        name = req.campaign_name
    );

    let backend = if req.cofold_backend.trim().is_empty() {
        "boltz2"
    } else {
        req.cofold_backend.trim()
    };
    let dockcraft_cofold_command = format!(
        "dockcraft-cli co-fold --backend {backend} --target-fasta out_{name}/complex_candidate.fasta --out-dir out_{name}/cofold",
        name = req.campaign_name
    );

    let go_nogo_gates = vec![
        "Gate 1 (Co-folding confidence): Boltz-2 / Chai-1 interface `ipTM >= 0.75`, binder `pLDDT >= 80`, interface `PAE <= 8.0 Å`, backbone `RMSD_design <= 2.0 Å`.".to_string(),
        "Gate 2 (BiomolCraft 3D Interface): `ΔBSA >= 650 Å²`, `>= 4` H-bonds/salt-bridges, zero steric clashes, confirmed epitope overlap with intended hotspots.".to_string(),
        "Gate 3 (BiomolCraft TAP & Fold Stability): Zero Red TAP flags, `max 3D SAP < 0.85`, zero unpaired Cys, favorable ThermoMPNN/ESM2 stability.".to_string(),
        "Gate 4 (Scientific Integrity): In-silico designs are hypotheses only — NEVER treat high ipTM/pLDDT as proof of experimental affinity without wet-lab SPR/BLI.".to_string(),
    ];

    let wetlab_validation_controls = vec![
        "Positive control: known clinical/reference binder on the same antigen (e.g. Trastuzumab for HER2 or Envafolimab for PD-L1).".to_string(),
        "Negative controls: scrambled-CDR / non-binding scaffold + irrelevant antigen channel in SPR/BLI to reject sticky polyreactive binders.".to_string(),
        "Biophysical QC: SEC-MALS monomer fraction (>= 95%), nanoDSF melting temperature (Tm >= 65°C), and endotoxin-free expression yield.".to_string(),
    ];

    DeNovoStagePlan {
        campaign_name: req.campaign_name.clone(),
        toolchain,
        rfdiffusion_contig: contig,
        rfdiffusion_command,
        proteinmpnn_fixed_chains_jsonl,
        proteinmpnn_command,
        esm2_scoring_script,
        dockcraft_cofold_command,
        go_nogo_gates,
        wetlab_validation_controls,
    }
}

/// Render a clean Markdown de novo binder staging dossier.
#[must_use]
pub fn render_denovo_markdown(plan: &DeNovoStagePlan) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# De Novo Binder Staging Plan: {}\n",
        plan.campaign_name
    );
    let _ = writeln!(md, "- **Toolchain Status:** {}", plan.toolchain.note);
    let _ = writeln!(
        md,
        "- **Detected Binaries:** `dockcraft-cli={}` | `CUDA={}` | `RFdiffusion={}` | `ProteinMPNN={}` | `ThermoMPNN={}` | `ESM2={}` | `Boltz/Chai={}`\n",
        plan.toolchain.dockcraft_cli,
        plan.toolchain.cuda_ready,
        plan.toolchain.rfdiffusion_env,
        plan.toolchain.proteinmpnn_env,
        plan.toolchain.thermompnn_env,
        plan.toolchain.esm2_env,
        plan.toolchain.boltz_or_chai
    );
    let _ = writeln!(
        md,
        "## 1. RFdiffusion Backbone Generation (`{}`)\n",
        plan.rfdiffusion_contig
    );
    let _ = writeln!(md, "```bash\n{}\n```\n", plan.rfdiffusion_command);
    let _ = writeln!(md, "## 2. ProteinMPNN Inverse Folding (Cys-Omitted)\n");
    let _ = writeln!(
        md,
        "Fixed-chain JSONL: `{}`\n",
        plan.proteinmpnn_fixed_chains_jsonl
    );
    let _ = writeln!(md, "```bash\n{}\n```\n", plan.proteinmpnn_command);
    let _ = writeln!(
        md,
        "## 3. Structure Co-Folding Verification (DockCraft Bridge)\n"
    );
    let _ = writeln!(md, "```bash\n{}\n```\n", plan.dockcraft_cofold_command);
    let _ = writeln!(md, "## 4. Strict In-Silico GO/NO-GO Triage Gates\n");
    for g in &plan.go_nogo_gates {
        let _ = writeln!(md, "- {g}");
    }
    let _ = writeln!(md, "\n## 5. Mandatory Orthogonal Wet-Lab Controls\n");
    for c in &plan.wetlab_validation_controls {
        let _ = writeln!(md, "- {c}");
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mpnn_fasta_and_computes_msa_coverage_and_svg() -> Result<(), String> {
        let fasta = "\
>native, score=1.2000, global_score=1.2500
DTHFRTFRSHSDYRRI
>T=0.1, sample=1, score=0.8123, global_score=0.9012, seq_recovery=0.6250
DTHFRTFRSHADYRRV
>T=0.1, sample=2, score=0.7450, global_score=0.8310, seq_recovery=0.7500
DTHFRTFRSHSDYRRL
";
        let (nat, cands) = parse_mpnn_fasta_output(fasta);
        assert_eq!(nat, "DTHFRTFRSHSDYRRI");
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].sample_id, 2); // sorted by lowest score
        assert!((cands[0].seq_recovery - 0.75).abs() < 1e-4);

        let a3m = "\
>query_socs1
DTHFRTFRSHSDYRRI
>homolog1
DTHFRTFRSHSDYRRI
>homolog2
DTHFRTFaaRSHADYRRL
>homolog3
--HFRTFRSHSEYRR-
";
        let cov = analyze_msa_coverage(a3m)?;
        assert_eq!(cov.query_length, 16);
        assert_eq!(cov.total_sequences, 4);
        assert_eq!(cov.max_depth, 4);
        assert_eq!(cov.min_depth, 3);
        let svg = render_msa_coverage_svg(&cov);
        assert!(svg.contains("<svg") && svg.contains("MSA Coverage Profile"));
        Ok(())
    }
}
