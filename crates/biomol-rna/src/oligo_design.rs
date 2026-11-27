//! Pure-Rust mRNA-to-Oligonucleotide Designer (`siRNA` & `ASO Gapmer`) for "Undruggable" Targets.
//!
//! Tiles a target mRNA sequence to design antisense siRNA (21-nt: 19-nt duplex + 3' UU) or
//! RNase H1-competent ASO gapmers (20-nt: 5-10-5 wings/gap), scoring:
//! - GC content, thermodynamic 5'-antisense asymmetry (Reynolds / Ui-Tei RISC loading rules),
//! - homopolymer / G-quadruplex / TLR7-8 immunogenic motif avoidance,
//! - antisense guide self-folding MFE (`fold_rna_mfe`),
//! - local target mRNA site accessibility (unpaired fraction over ±20 nt window),
//! - optional local transcriptome off-target seed (nt 2–8) and near-match audit, and
//! - bench-ready synthesis modification recipes (2'-OMe / 2'-F / PS / GalNAc or 5-10-5 MOE/LNA PS gapmer).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::{RnaError, fold_rna_mfe, sanitize_rna_sequence};

/// Oligonucleotide modality to design against a target mRNA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OligoModality {
    SiRna,
    AsoGapmer,
}

impl OligoModality {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SiRna => "siRNA (21-nt RISC guide)",
            Self::AsoGapmer => "ASO Gapmer (20-nt 5-10-5 RNase H1)",
        }
    }
}

/// One scored antisense oligonucleotide candidate ready for synthesis & validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OligoCandidate {
    pub rank: usize,
    pub mrna_start_1based: usize,
    pub mrna_end_1based: usize,
    pub modality: OligoModality,
    pub target_site_5to3: String,
    pub antisense_guide_5to3: String,
    pub sense_passenger_5to3: Option<String>,
    pub seed_2to8: String,
    pub design_score: f64,
    pub gc_percent: f64,
    pub guide_self_mfe_kcal_mol: f64,
    pub target_local_unpaired_pct: f64,
    pub five_prime_asymmetry_ok: bool,
    pub homopolymer_flag: bool,
    pub tlr7_8_flag: bool,
    pub g4_flag: bool,
    pub seed_offtarget_hits: usize,
    pub near_match_offtarget_hits: usize,
    pub chemical_modification_pattern: String,
    pub delivery_recommendation: String,
    pub rationale: Vec<String>,
}

/// Complete mRNA tiling & oligo design report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OligoDesignReport {
    pub target_name: String,
    pub modality: OligoModality,
    pub mrna_length_nt: usize,
    pub windows_evaluated: usize,
    pub offtarget_transcripts_checked: usize,
    pub target_organ: String,
    pub candidates: Vec<OligoCandidate>,
    pub scientific_disclaimer: String,
}

/// Parse one or more FASTA records into `(header, sanitized_rna)`.
pub fn parse_fasta_transcripts(raw: &str) -> Result<Vec<(String, String)>, RnaError> {
    let mut records: Vec<(String, String)> = Vec::new();
    let mut cur_name = String::from("target_mrna");
    let mut cur_seq = String::new();
    let mut saw_header = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(hdr) = trimmed.strip_prefix('>') {
            if !cur_seq.is_empty() {
                records.push((cur_name.clone(), sanitize_rna_sequence(&cur_seq)?));
                cur_seq.clear();
            }
            saw_header = true;
            cur_name = hdr
                .split_whitespace()
                .next()
                .unwrap_or("transcript")
                .to_string();
        } else {
            cur_seq.push_str(trimmed);
        }
    }
    if !cur_seq.is_empty() {
        let name = if saw_header {
            cur_name
        } else {
            "target_mrna".to_string()
        };
        records.push((name, sanitize_rna_sequence(&cur_seq)?));
    }
    if records.is_empty() {
        return Err(RnaError::EmptySequence);
    }
    Ok(records)
}

fn rna_complement(b: char) -> char {
    match b {
        'A' => 'U',
        'U' => 'A',
        'G' => 'C',
        'C' => 'G',
        other => other,
    }
}

/// Compute 5'->3' reverse complement in RNA alphabet (`A/U/G/C`).
#[must_use]
pub fn reverse_complement_rna(seq: &str) -> String {
    seq.chars().rev().map(rna_complement).collect()
}

fn has_homopolymer(seq: &str) -> bool {
    seq.contains("AAAA") || seq.contains("UUUU") || seq.contains("GGGG") || seq.contains("CCCC")
}

fn has_tlr_motif(seq: &str) -> bool {
    seq.contains("UGUGU") || seq.contains("GUCCUUCAA") || seq.contains("UUGUU")
}

fn has_g4_like(seq: &str) -> bool {
    seq.matches("GGG").count() >= 2
}

/// Format an ESC-style modified siRNA antisense strand (alternating 2'-OMe `m` / 2'-F `f`,
/// phosphorothioate `*` at both termini, and 5'-vinylphosphonate `5VP-`).
fn format_sirna_esc_chemistry(guide_21: &str) -> String {
    let chars: Vec<char> = guide_21.chars().collect();
    let n = chars.len();
    let mut out = String::from("5VP-");
    for (idx, &b) in chars.iter().enumerate() {
        // Canonical ESC pattern: 2'-F at positions 2, 6, 14, 16 (1-based) to preserve AGO2 cleavage,
        // 2'-OMe elsewhere, with phosphorothioate (*) caps at the first 2 and last 2 linkages.
        let pos1 = idx + 1;
        let mod_prefix = if matches!(pos1, 2 | 6 | 14 | 16) {
            'f'
        } else {
            'm'
        };
        out.push(mod_prefix);
        out.push(b);
        if idx + 1 < n && (idx < 2 || idx + 2 >= n) {
            out.push('*');
        }
    }
    out
}

/// Format a 5-10-5 RNase H1-competent ASO gapmer (5x 2'-MOE/LNA wings + 10x DNA gap, full PS `*`
/// backbone, and 5-methyl-C on CpG steps to reduce TLR9 activation).
fn format_aso_gapmer_chemistry(aso_20: &str) -> String {
    let chars: Vec<char> = aso_20.chars().collect();
    let n = chars.len();
    let wing = 5usize.min(n / 4);
    let mut out = String::new();
    for (idx, &b) in chars.iter().enumerate() {
        let dna_base = if b == 'U' { 'T' } else { b };
        let is_cpg_c = dna_base == 'C' && chars.get(idx + 1) == Some(&'G');
        let base_str = if is_cpg_c {
            "(5mC)".to_string()
        } else {
            dna_base.to_string()
        };
        if idx < wing || idx + wing >= n {
            out.push_str("[MOE-");
            out.push_str(&base_str);
            out.push(']');
        } else {
            out.push('d');
            out.push_str(&base_str);
        }
        if idx + 1 < n {
            out.push('*');
        }
    }
    out
}

/// Tile a target mRNA sequence and return the top ranked siRNA or ASO gapmer candidates.
#[allow(clippy::too_many_lines)]
pub fn design_oligos_from_mrna(
    target_name: &str,
    mrna_raw: &str,
    modality: OligoModality,
    offtarget_transcripts: &[(String, String)],
    organ: &str,
    top_n: usize,
) -> Result<OligoDesignReport, RnaError> {
    let mrna = sanitize_rna_sequence(mrna_raw)?;
    let win_len = match modality {
        OligoModality::SiRna => 19usize,
        OligoModality::AsoGapmer => 20usize,
    };
    let mrna_chars: Vec<char> = mrna.chars().collect();
    let n = mrna_chars.len();
    if n < win_len {
        return Err(RnaError::EmptySequence);
    }

    // Pre-sanitize off-target transcripts once
    let clean_offtargets: Vec<String> = offtarget_transcripts
        .iter()
        .filter_map(|(_, seq)| sanitize_rna_sequence(seq).ok())
        .collect();

    // Limit evaluation density cleanly on very long mRNAs while keeping every nucleotide covered for <= 4000 nt
    let step = if n > 4000 { 2usize } else { 1usize };
    let mut scored: Vec<OligoCandidate> = Vec::new();
    let mut windows_evaluated = 0usize;

    let delivery_recommendation = if organ.eq_ignore_ascii_case("liver") {
        "Triantennary GalNAc 3'-conjugate (hepatocyte ASGPR uptake; SC dosing)".to_string()
    } else if organ.eq_ignore_ascii_case("brain") || organ.eq_ignore_ascii_case("cns") {
        match modality {
            OligoModality::AsoGapmer => {
                "Intrathecal naked 2'-MOE/PS ASO or TfR1-antibody conjugate (BBB)".to_string()
            }
            OligoModality::SiRna => {
                "2'-O-hexadecyl (C16) lipid-conjugated siRNA (intrathecal CNS delivery)".to_string()
            }
        }
    } else {
        "Ionizable LNP (50:10:38.5:1.5, N/P=6) or tissue-targeted antibody/lipid conjugate"
            .to_string()
    };

    let mut i = 0usize;
    while i + win_len <= n {
        windows_evaluated += 1;
        let site: String = mrna_chars[i..i + win_len].iter().collect();
        let rc = reverse_complement_rna(&site);
        let guide = match modality {
            OligoModality::SiRna => format!("{rc}UU"),
            OligoModality::AsoGapmer => rc.clone(),
        };
        let sense = match modality {
            OligoModality::SiRna => Some(format!("{site}UU")),
            OligoModality::AsoGapmer => None,
        };

        let gc_cnt = site.chars().filter(|&c| c == 'G' || c == 'C').count();
        let gc_pct = ((gc_cnt as f64 / win_len as f64) * 1000.0).round() / 10.0;

        // 5' thermodynamic asymmetry: guide pos 1..=4 (5' end) should be AU-rich vs 3' end (pos 16..=19)
        let rc_chars: Vec<char> = rc.chars().collect();
        let au_5p = rc_chars
            .iter()
            .take(4)
            .filter(|&&c| c == 'A' || c == 'U')
            .count();
        let gc_3p = rc_chars
            .iter()
            .rev()
            .take(4)
            .filter(|&&c| c == 'G' || c == 'C')
            .count();
        let pos1_au = matches!(rc_chars.first(), Some('A' | 'U'));
        let pos10_au = matches!(rc_chars.get(9), Some('A' | 'U'));
        let five_prime_asymmetry_ok = pos1_au && au_5p >= 2 && (au_5p + gc_3p) >= 4;

        let homopolymer_flag = has_homopolymer(&site) || has_homopolymer(&rc);
        let tlr7_8_flag = has_tlr_motif(&site) || has_tlr_motif(&guide);
        let g4_flag = has_g4_like(&site) || has_g4_like(&guide);

        // Quick pre-score before running Zuker MFE so long transcripts stay blazing fast
        let mut score = 50.0_f64;
        let mut rationale = Vec::new();
        match modality {
            OligoModality::SiRna => {
                if (35.0..=52.0).contains(&gc_pct) {
                    score += 18.0;
                    rationale.push(format!("Optimal siRNA GC ({gc_pct:.1}%)"));
                } else if (30.0..=58.0).contains(&gc_pct) {
                    score += 8.0;
                } else {
                    score -= 18.0;
                    rationale.push(format!("Suboptimal GC ({gc_pct:.1}%)"));
                }
                if five_prime_asymmetry_ok {
                    score += 16.0;
                    rationale.push("Favorable 5'-AU / 3'-GC RISC loading asymmetry".to_string());
                } else if pos1_au {
                    score += 6.0;
                } else {
                    score -= 8.0;
                }
                if pos10_au {
                    score += 5.0;
                    rationale.push("AGO2 cleavage site pos-10 A/U bonus".to_string());
                }
            }
            OligoModality::AsoGapmer => {
                if (45.0..=60.0).contains(&gc_pct) {
                    score += 18.0;
                    rationale.push(format!("Optimal gapmer Tm/GC ({gc_pct:.1}%)"));
                } else if (38.0..=65.0).contains(&gc_pct) {
                    score += 8.0;
                } else {
                    score -= 18.0;
                    rationale.push(format!("Suboptimal gapmer GC ({gc_pct:.1}%)"));
                }
                if site.contains("GGGA") || site.contains("CCAC") {
                    score += 5.0;
                    rationale.push("Favorable RNase H1 motif".to_string());
                }
                if guide.contains("CG") {
                    score -= 4.0;
                    rationale
                        .push("Contains CpG (mitigated via 5mC in chemistry recipe)".to_string());
                }
            }
        }
        if homopolymer_flag {
            score -= 14.0;
            rationale.push("Homopolymer run (>=4 identical nt)".to_string());
        }
        if tlr7_8_flag {
            score -= 12.0;
            rationale.push("Putative TLR7/8 immunostimulatory motif".to_string());
        }
        if g4_flag {
            score -= 16.0;
            rationale.push("Putative G-quadruplex propensity".to_string());
        }

        // Antisense guide self-folding MFE (21 nt -> instantaneous!)
        let guide_fold = fold_rna_mfe(&guide)?;
        if guide_fold.mfe_kcal_mol >= -2.0 {
            score += 10.0;
            rationale.push(format!(
                "Open guide structure (MFE {:.1} kcal/mol)",
                guide_fold.mfe_kcal_mol
            ));
        } else if guide_fold.mfe_kcal_mol < -4.5 {
            score -= 12.0;
            rationale.push(format!(
                "Strong guide self-hairpin (MFE {:.1} kcal/mol)",
                guide_fold.mfe_kcal_mol
            ));
        }

        // Local target mRNA accessibility (±18 nt around site, ~55 nt window -> fast & exact)
        let ctx_start = i.saturating_sub(18);
        let ctx_end = (i + win_len + 18).min(n);
        let local_ctx: String = mrna_chars[ctx_start..ctx_end].iter().collect();
        let local_fold = fold_rna_mfe(&local_ctx)?;
        let site_rel_start = i - ctx_start;
        let site_rel_end = site_rel_start + win_len;
        let db_bytes = local_fold.dot_bracket.as_bytes();
        let unpaired = (site_rel_start..site_rel_end.min(db_bytes.len()))
            .filter(|&k| db_bytes[k] == b'.')
            .count();
        let unpaired_pct = ((unpaired as f64 / win_len as f64) * 1000.0).round() / 10.0;
        if unpaired_pct >= 45.0 {
            score += 12.0;
            rationale.push(format!(
                "Accessible target site ({unpaired_pct:.1}% unpaired)"
            ));
        } else if unpaired_pct < 20.0 {
            score -= 10.0;
            rationale.push(format!(
                "Buried stem target site ({unpaired_pct:.1}% unpaired)"
            ));
        }

        // Off-target seed (guide nt 2..=8 -> complement is target positions win_len-8..win_len-1)
        let seed_2to8: String = guide.chars().skip(1).take(7).collect();
        let seed_target_rc = reverse_complement_rna(&seed_2to8);
        let near_core: String = site
            .chars()
            .skip(1)
            .take(win_len.saturating_sub(2))
            .collect();
        let mut seed_offtarget_hits = 0usize;
        let mut near_match_offtarget_hits = 0usize;
        for ot in &clean_offtargets {
            if ot.contains(&seed_target_rc) {
                seed_offtarget_hits += 1;
            }
            if !near_core.is_empty() && ot.contains(&near_core) {
                near_match_offtarget_hits += 1;
            }
        }
        if near_match_offtarget_hits > 0 {
            score -= 30.0 * (near_match_offtarget_hits as f64).min(3.0);
            rationale.push(format!(
                "WARNING: {near_match_offtarget_hits} near-exact off-target transcript hit(s)"
            ));
        }
        if seed_offtarget_hits > 0 {
            score -= 4.0 * (seed_offtarget_hits as f64).min(5.0);
        }

        let chem_pattern = match modality {
            OligoModality::SiRna => format_sirna_esc_chemistry(&guide),
            OligoModality::AsoGapmer => format_aso_gapmer_chemistry(&guide),
        };

        scored.push(OligoCandidate {
            rank: 0,
            mrna_start_1based: i + 1,
            mrna_end_1based: i + win_len,
            modality,
            target_site_5to3: site,
            antisense_guide_5to3: guide,
            sense_passenger_5to3: sense,
            seed_2to8,
            design_score: (score.clamp(0.0, 100.0) * 10.0).round() / 10.0,
            gc_percent: gc_pct,
            guide_self_mfe_kcal_mol: guide_fold.mfe_kcal_mol,
            target_local_unpaired_pct: unpaired_pct,
            five_prime_asymmetry_ok,
            homopolymer_flag,
            tlr7_8_flag,
            g4_flag,
            seed_offtarget_hits,
            near_match_offtarget_hits,
            chemical_modification_pattern: chem_pattern,
            delivery_recommendation: delivery_recommendation.clone(),
            rationale,
        });
        i += step;
    }

    scored.sort_by(|a, b| {
        b.design_score
            .total_cmp(&a.design_score)
            .then_with(|| {
                a.near_match_offtarget_hits
                    .cmp(&b.near_match_offtarget_hits)
            })
            .then_with(|| a.seed_offtarget_hits.cmp(&b.seed_offtarget_hits))
            .then_with(|| a.mrna_start_1based.cmp(&b.mrna_start_1based))
    });

    // Enforce spatial non-overlap (>= 6 nt spacing between top picks) so candidates target diverse sites
    let mut selected: Vec<OligoCandidate> = Vec::new();
    for cand in scored {
        if selected.len() >= top_n.max(1) {
            break;
        }
        if selected
            .iter()
            .all(|s| s.mrna_start_1based.abs_diff(cand.mrna_start_1based) >= 6)
        {
            selected.push(cand);
        }
    }
    for (idx, c) in selected.iter_mut().enumerate() {
        c.rank = idx + 1;
    }

    Ok(OligoDesignReport {
        target_name: target_name.to_string(),
        modality,
        mrna_length_nt: n,
        windows_evaluated,
        offtarget_transcripts_checked: clean_offtargets.len(),
        target_organ: organ.to_string(),
        candidates: selected,
        scientific_disclaimer: "In-silico oligonucleotide tiling (Reynolds/Ui-Tei asymmetry, in-house Zuker MFE accessibility, seed off-target audit). Verify transcriptome-wide off-targets (BLAST/GGGenome) and screen >=3–5 candidates experimentally (qPCR/Western).".to_string(),
    })
}

/// Render a bench-ready Markdown oligo design table & synthesis specification.
#[must_use]
pub fn render_oligo_design_markdown(r: &OligoDesignReport) -> String {
    let mut md = String::new();
    let _ = writeln!(
        md,
        "# Oligonucleotide Design Report: {} ({})\n",
        r.target_name,
        r.modality.label()
    );
    let _ = writeln!(
        md,
        "- **Target mRNA:** `{} nt` | **Windows Evaluated:** `{}` | **Off-Target Transcripts Checked:** `{}` | **Organ:** `{}`\n",
        r.mrna_length_nt, r.windows_evaluated, r.offtarget_transcripts_checked, r.target_organ
    );
    md.push_str("| Rank | Site (nt) | Score | GC% | Guide MFE | Target Open% | Seed OT | Antisense 5'→3' |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|---:|---|\n");
    for c in &r.candidates {
        let _ = writeln!(
            md,
            "| {} | {}–{} | **{:.1}** | {:.1}% | {:.1} | {:.1}% | {} | `{}` |",
            c.rank,
            c.mrna_start_1based,
            c.mrna_end_1based,
            c.design_score,
            c.gc_percent,
            c.guide_self_mfe_kcal_mol,
            c.target_local_unpaired_pct,
            c.seed_offtarget_hits,
            c.antisense_guide_5to3
        );
    }
    md.push_str("\n## Synthesis Chemistry & Delivery Specifications (Top 3)\n\n");
    for c in r.candidates.iter().take(3) {
        let _ = writeln!(
            md,
            "### Candidate #{} (mRNA {}–{}, Score {:.1})",
            c.rank, c.mrna_start_1based, c.mrna_end_1based, c.design_score
        );
        let _ = writeln!(
            md,
            "- **Modified Antisense (5'→3'):** `{}`",
            c.chemical_modification_pattern
        );
        if let Some(ref s) = c.sense_passenger_5to3 {
            let _ = writeln!(md, "- **Sense Passenger (5'→3'):** `{s}`");
        }
        let _ = writeln!(md, "- **Delivery:** {}", c.delivery_recommendation);
        let _ = writeln!(md, "- **Rationale:** {}\n", c.rationale.join("; "));
    }
    let _ = writeln!(md, "> {}", r.scientific_disclaimer);
    md
}

/// Render CSV suitable for synthesis ordering / downstream tracking.
#[must_use]
pub fn render_oligo_design_csv(r: &OligoDesignReport) -> String {
    let mut out = String::from(
        "rank,mrna_start,mrna_end,modality,score,gc_pct,guide_mfe,target_unpaired_pct,seed_offtargets,near_match_offtargets,antisense_5to3,sense_5to3,modified_chemistry,delivery\n",
    );
    for c in &r.candidates {
        let _ = writeln!(
            out,
            "{},{},{},{:?},{:.1},{:.1},{:.2},{:.1},{},{},\"{}\",\"{}\",\"{}\",\"{}\"",
            c.rank,
            c.mrna_start_1based,
            c.mrna_end_1based,
            c.modality,
            c.design_score,
            c.gc_percent,
            c.guide_self_mfe_kcal_mol,
            c.target_local_unpaired_pct,
            c.seed_offtarget_hits,
            c.near_match_offtarget_hits,
            c.antisense_guide_5to3,
            c.sense_passenger_5to3.as_deref().unwrap_or(""),
            c.chemical_modification_pattern,
            c.delivery_recommendation.replace('"', "'")
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn designs_ranked_sirna_and_aso_gapmers_with_offtarget_penalties_and_chemistry()
    -> Result<(), RnaError> {
        let mrna = ">MYC_CDS_excerpt\n\
            AUGCCCCUCAACGUAAGCUUCACCAACAGGAACUAUGACCUCGACUACGACUCGGUGCAG\
            CCGUAUUUCUACUGCGACGAGGAGGAGAACUUCUACCAGCAGCAGCAGCAGAGCGAGCUG\
            CAGCCCCCGGCGCCCAGCGAGGAUAUCUGGAAGAAAUUCGAGCUGCUGCCCACCCCGCUC";
        let records = parse_fasta_transcripts(mrna)?;
        assert_eq!(records.len(), 1);
        let (name, seq) = &records[0];

        let offtargets = vec![(
            "OFF_GENE_1".to_string(),
            "AUGCCCCUCAACGUAAGCUUCACCAACAGGAACUAUGACCUC".to_string(),
        )];
        let sirna =
            design_oligos_from_mrna(name, seq, OligoModality::SiRna, &offtargets, "liver", 5)?;
        assert_eq!(sirna.candidates.len(), 5);
        assert_eq!(sirna.candidates[0].antisense_guide_5to3.len(), 21);
        assert!(
            sirna.candidates[0]
                .chemical_modification_pattern
                .starts_with("5VP-")
        );
        assert!(
            sirna.candidates[0]
                .delivery_recommendation
                .contains("GalNAc")
        );

        let aso =
            design_oligos_from_mrna(name, seq, OligoModality::AsoGapmer, &offtargets, "brain", 5)?;
        assert_eq!(aso.candidates.len(), 5);
        assert_eq!(aso.candidates[0].antisense_guide_5to3.len(), 20);
        assert!(
            aso.candidates[0]
                .chemical_modification_pattern
                .contains("[MOE-")
        );
        assert!(
            aso.candidates[0]
                .delivery_recommendation
                .contains("Intrathecal")
        );
        assert!(render_oligo_design_csv(&sirna).contains("5VP-"));
        Ok(())
    }
}
