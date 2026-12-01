#![forbid(unsafe_code)]

//! `biomolcraft` — Flagship Pure-Rust `wgpu 30 + egui 0.37` Multi-Model Biomolecular 3D Studio,
//! Unified Typed Command Palette (`Ctrl+K` & `[TAB]` Autocomplete), Verified `.biomol.zip`
//! Sessions, Live ArtCraft Suite Push, Interactive Modeling & Sculpting Workbench,
//! Native **`ViewDockX`**, Crystallographic Symmetry, 3D SNFG Glycans, Cryo-EM `vop`/Orthoplanes,
//! Chemical Measurements, MSA/PAE, Conformational Morphing & Movie Maker (`v1.0.0`).

mod miniapps;
mod tutorials;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use bio_interface::{
    PpiDockConfig, PpiDockReport, ToolAvailability, probe_denovo_toolchain,
    render_ppi_dock_markdown, run_ppi_docking, write_ppi_dock_multimodel_pdb,
};
use biomol_enzyme::{AA20, DmsScanReport, render_dms_markdown, run_dms_scan_rust};
use biomol_model::{RamaRegion, RamaResidueKind, classify_ramachandran, tug_atom_with_sculpting};
use biomol_modules::{
    ProteinDesignGoal, ProteinDesignRequest, ProteinDesignStrategy, discover_installed_plugins,
    run_adc_module, run_antibody_module, run_enzyme_module, run_ncrna_module, run_pk_tmdd_module,
    run_protein_design_module, write_protein_design_bundle,
};
use biomol_physics::{
    MdTrajectoryAnalysis, OpenMmEnvStatus, analyze_md_trajectory, apply_rmsf_to_bfactors,
    check_openmm_biomol_env, render_md_analytics_markdown,
};
use biomol_rna::{
    NcRnaAnalysisReport, OligoDesignReport, OligoModality, analyze_ncrna_mrna,
    design_oligos_from_mrna, find_rna_preset, rna_presets,
};
use biomol_script::{BiomolSession, PoseStatusTag, autocomplete_dsl, filter_command_palette};
use craftbio_kb::kb_structure_target_dossier;
use craftbio_scene::{
    ColorScheme, CraftBioLinkServer, DockCraftSceneBundle, GridBox3D, InboundLinkCommand,
    LightingPreset, RepresentationKind, discover_craft_instances,
};
use craftbio_struct::{ResidueClass, write_pdb};
use craftbio_ui::craft_dialogs::{Answer, Dialogs, FileDialog};
use craftbio_ui::craft_settings::{Location, Settings, SettingsStore};
use craftbio_ui::{
    AppAccent, CommonUiPrefs, CraftBioTheme, KbRuntimeCache, ThemeMode, WindowConfig,
    build_viewport, dialogs_for_egui, launch_suite_tool, open_settings, open_structure_file,
    render_kb_structure_dossier, render_suite_ribbon_with_actions, save_file, theme_toggle_button,
    titlebar_pref,
};
use craftbio_viewport::{
    SharedViewportScene, pixels_per_angstrom_at_target, project_world_to_screen,
    show_biomol_viewport_ex,
};
use eframe::egui;
use serde::{Deserialize, Serialize};

use crate::miniapps::{
    ALL_MINI_APPS, CompoundSubTab, MiniAppId, WorkspaceWindows, mini_app_meta,
    render_mini_app_header,
};
use crate::tutorials::{TutorialAction, TutorialState, built_in_tutorials};

/// Path shown in the UI for the bundled pilot structures.
///
/// Rooted at the Craft data directory (`CRAFT_DATA_DIR`, else `$XDG_DATA_HOME/CraftBio`,
/// else `$HOME/.local/share/CraftBio`) so it means something on any machine.
fn example_structure_path(file_name: &str) -> String {
    let non_blank = |k: &str| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let base = if let Some(dir) = non_blank("CRAFT_DATA_DIR") {
        PathBuf::from(dir)
    } else if let Some(xdg) = non_blank("XDG_DATA_HOME") {
        PathBuf::from(xdg).join("CraftBio")
    } else if let Some(home) = non_blank("HOME") {
        PathBuf::from(home).join(".local/share/CraftBio")
    } else {
        PathBuf::from("CraftBio")
    };
    base.join("campaigns/biologics_pilot")
        .join(file_name)
        .to_string_lossy()
        .into_owned()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickMode {
    Inspect,
    Distance,
    Angle,
    Dihedral,
    SculptDrag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightModuleTab {
    ViewDockX,
    Measure,
    RamaAgg,
    MsaPae,
    MovieMorph,
    SymGlycans,
    Modeling,
    Physics,
    CryoEm,
    Antibodies,
    NcRnaMrna,
    Enzymes,
    AdcPk,
    DeNovo,
    ProteinDesign,
    SuitePlugins,
    Evidence,
}

#[derive(Debug, Clone, Default)]
struct StartupArgs {
    open_file: Option<PathBuf>,
    dock_bundle: Option<PathBuf>,
}

fn parse_startup_args() -> StartupArgs {
    let mut out = StartupArgs::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--dock-bundle" {
            if let Some(p) = args.next() {
                out.dock_bundle = Some(PathBuf::from(p));
            }
        } else if !arg.starts_with('-') && out.open_file.is_none() {
            out.open_file = Some(PathBuf::from(arg));
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct BiomolPrefs {
    ui: CommonUiPrefs,
    orthographic: bool,
    last_dir: String,
}

impl Default for BiomolPrefs {
    fn default() -> Self {
        Self {
            ui: CommonUiPrefs {
                dark_mode: true,
                ..CommonUiPrefs::default()
            },
            orthographic: false,
            last_dir: String::new(),
        }
    }
}

impl Settings for BiomolPrefs {
    const APP_ID: &'static str = "biomolcraft";
    const SCHEMA_VERSION: u32 = 1;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BiomolDialogAction {
    OpenStructure,
    LoadSessionZip,
    SaveSessionZip,
}

pub struct BiomolCraftApp {
    dark_mode: bool,
    use_system_titlebar: bool,
    applied_theme: Option<ThemeMode>,
    last_dir: String,
    settings: SettingsStore<BiomolPrefs>,
    dialogs: Dialogs<BiomolDialogAction>,
    session: BiomolSession,
    viewport_scene: SharedViewportScene,
    link_server: Option<CraftBioLinkServer>,

    // UI state
    right_tab: RightModuleTab,
    open_path_input: String,
    fetch_id_input: String,
    console_input: String,
    console_log: Vec<String>,
    picked_atom_info: String,
    status_line: String,

    // Trajectory playback state
    playing_trajectory: bool,
    traj_fps: f32,
    last_frame_tick: Instant,

    // Physics & Cryo-EM / De Novo state
    anm_mode_sel: usize,
    anm_amp_a: f64,
    openmm_status: OpenMmEnvStatus,
    cryoem_res_a: f64,
    cryoem_sigma: f64,
    denovo_chain: String,
    denovo_hotspots: String,
    protein_design_goal: String,
    protein_design_strategy: String,
    protein_design_chains: String,
    protein_design_hotspots: String,
    protein_design_out_dir: String,
    protein_design_campaign: Option<biomol_modules::ProteinDesignCampaign>,
    protein_design_status: String,
    live_peers_summary: String,

    // ViewDockX ligand path for "Dock Here in DockCraft"
    dock_ligand_input: String,

    // Mutagenesis wizard state
    mut_chain: String,
    mut_res_seq: i32,
    mut_target_aa: char,
    mut_rotamer: usize,

    // ncRNA / mRNA module state
    rna_name: String,
    rna_seq: String,
    rna_report: Option<NcRnaAnalysisReport>,

    // ADC / PK module state
    adc_linker: String,
    adc_payload: String,
    adc_dar: f64,

    // Wave 5: Interactive 3D Measurement Wizard, Overlays, PAE & Movie/Morph state
    pick_mode: PickMode,
    pick_buffer: Vec<usize>,
    label2d_input: String,
    scalebar_len_a: f32,
    pae_json_input: String,
    morph_frames: usize,
    movie_mode: String,
    movie_out_path: String,
    movie_frames: usize,
    movie_width: u32,
    movie_height: u32,
    movie_fps: u16,

    // Wave 6: swapna, bond_rot, tug/sculpting, 3D Builder, Symmetry/SNFG & vop state
    swapna_base: char,
    bond_rot_atom_a: String,
    bond_rot_atom_b: String,
    bond_rot_deg: f64,
    tug_atom_spec: String,
    tug_shift: [f64; 3],
    build_kind: String,
    build_seq: String,
    sym_cutoff_a: f64,
    vop_zone_rad: f64,

    // Wave 7: Unified Command Palette (Ctrl+K), Console History, & Portable .biomol.zip Sessions
    history_cursor: Option<usize>,
    palette_open: bool,
    palette_query: String,
    session_zip_path: String,

    // Wave 8 (v1.1.0): Live Mouse Drag-to-Sculpt & GROMACS .xtc loader state
    sculpt_drag_atom: Option<usize>,
    sculpt_last_feedback: String,
    xtc_path_input: String,

    // Wave 9 (v1.2.0): Interactive Ramachandran Plot & 3D Aggregation / Solubility Rescue state
    rama_contour_kind: RamaResidueKind,
    agg_dynamic_mode: bool,
    agg_rescue_chain: String,
    agg_rescue_res: i32,
    agg_rescue_aa: char,

    // Wave 10 (v1.3.0 — Horizonte 2): 20xL DMS ΔΔG_fold, MD Analytics (RMSD/RMSF/H-bonds),
    // ProteinDesign GPU probe & Pure-Rust PPI Rigid-Body Docking
    dms_chain: String,
    dms_report: Option<DmsScanReport>,
    md_analysis: Option<MdTrajectoryAnalysis>,
    pd_toolchain: ToolAvailability,
    ppi_partner_path: String,
    ppi_rec_hotspots: String,
    ppi_lig_hotspots: String,
    ppi_report: Option<PpiDockReport>,

    // Floating Mini-Apps, Interactive Tutorials, Clickable 3D Docking Box & siRNA/ASO Designer
    workspace: WorkspaceWindows,
    tutorial_state: TutorialState,
    show_gridbox_3d: bool,
    click_box_opens_dockcraft: bool,
    oligo_target_name: String,
    oligo_mrna_seq: String,
    oligo_modality: OligoModality,
    oligo_organ: String,
    oligo_report: Option<OligoDesignReport>,
    kb_cache: KbRuntimeCache,
    kb_target_query: String,
}

impl Default for BiomolCraftApp {
    fn default() -> Self {
        let ctx = egui::Context::default();
        let (settings, _report) = SettingsStore::<BiomolPrefs>::open(Location::Memory);
        Self::with_context(&ctx, settings, StartupArgs::default())
    }
}

impl BiomolCraftApp {
    fn with_context(
        ctx: &egui::Context,
        settings: SettingsStore<BiomolPrefs>,
        startup: StartupArgs,
    ) -> Self {
        let saved = settings.get().clone();
        let initial_mode = ThemeMode::from_dark(saved.ui.dark_mode);
        CraftBioTheme::new(initial_mode, AppAccent::BIOMOL_CYAN).apply(ctx);

        let link_server =
            CraftBioLinkServer::start("biomolcraft", env!("CARGO_PKG_VERSION"), None).ok();
        let link_status = if link_server.is_some() {
            "Craft Link v1 socket active (bidirectional DockCraft/ChemCraft/AdmetCraft/ArtCraft)."
        } else {
            "Local standalone session."
        };

        let mut session = BiomolSession::default();
        session.camera.orthographic = saved.orthographic;

        let mut app = Self {
            dark_mode: saved.ui.dark_mode,
            use_system_titlebar: saved.ui.use_system_titlebar,
            applied_theme: Some(initial_mode),
            last_dir: saved.last_dir,
            settings,
            dialogs: dialogs_for_egui(ctx),
            session,
            viewport_scene: SharedViewportScene::default(),
            link_server,
            right_tab: RightModuleTab::Antibodies,
            open_path_input: example_structure_path("1N8Z.pdb"),
            fetch_id_input: "1CRN".to_string(),
            console_input: String::new(),
            console_log: vec![
                "BiomolCraft v1.3.0 — 20×L DMS ΔΔG_fold · Pure-Rust PPI Docking · MD Analytics (RMSD/RMSF/H-Bonds) · ProteinDesign GPU · Ramachandran · 3D Aggregation · ViewDockX. Type 'help'.".to_string(),
                link_status.to_string(),
            ],
            picked_atom_info: "Click any atom/residue in 3D or sequence strip to inspect".to_string(),
            status_line: link_status.to_string(),
            playing_trajectory: false,
            traj_fps: 12.0,
            last_frame_tick: Instant::now(),
            anm_mode_sel: 1,
            anm_amp_a: 2.2,
            openmm_status: check_openmm_biomol_env(),
            cryoem_res_a: 4.5,
            cryoem_sigma: 1.5,
            denovo_chain: "C".to_string(),
            denovo_hotspots: "C558 C560 C573".to_string(),
            protein_design_goal: "general".to_string(),
            protein_design_strategy: "redesign".to_string(),
            protein_design_chains: String::new(),
            protein_design_hotspots: String::new(),
            protein_design_out_dir: "./protein_design_out".to_string(),
            protein_design_campaign: None,
            protein_design_status: String::new(),
            live_peers_summary: "Click 'Scan Craft Link v1 Peers' to detect live CraftBio & ArtCraft apps.".to_string(),
            dock_ligand_input: String::new(),
            mut_chain: "B".to_string(),
            mut_res_seq: 105,
            mut_target_aa: 'A',
            mut_rotamer: 0,
            rna_name: "xpt-pbuX Guanine Riboswitch (1Y26)".to_string(),
            rna_seq: find_rna_preset("guanine_riboswitch")
                .map_or_else(String::new, |p| p.sequence.to_string()),
            rna_report: None,
            adc_linker: "ggfg".to_string(),
            adc_payload: "dxd".to_string(),
            adc_dar: 8.0,
            pick_mode: PickMode::Inspect,
            pick_buffer: Vec::new(),
            label2d_input: "BiomolCraft v1.1.0".to_string(),
            scalebar_len_a: 20.0,
            pae_json_input: String::new(),
            morph_frames: 20,
            movie_mode: "turn".to_string(),
            movie_out_path: "/tmp/biomolcraft_movie.gif".to_string(),
            movie_frames: 24,
            movie_width: 800,
            movie_height: 600,
            movie_fps: 12,
            swapna_base: 'A',
            bond_rot_atom_a: "B:105:CA".to_string(),
            bond_rot_atom_b: "B:105:CB".to_string(),
            bond_rot_deg: 30.0,
            tug_atom_spec: "B:105:CA".to_string(),
            tug_shift: [0.8, 0.0, 0.0],
            build_kind: "helix".to_string(),
            build_seq: "AKLTYWDSHEAA".to_string(),
            sym_cutoff_a: 5.0,
            vop_zone_rad: 5.0,
            history_cursor: None,
            palette_open: false,
            palette_query: String::new(),
            session_zip_path: "/tmp/biomolcraft_session.biomol.zip".to_string(),
            sculpt_drag_atom: None,
            sculpt_last_feedback: "Hold Shift + Left-Drag any atom (or select Sculpt Drag mode) to tug with live MM relaxation.".to_string(),
            xtc_path_input: String::new(),
            rama_contour_kind: RamaResidueKind::General,
            agg_dynamic_mode: false,
            agg_rescue_chain: "A".to_string(),
            agg_rescue_res: 10,
            agg_rescue_aa: 'D',
            dms_chain: "A".to_string(),
            dms_report: None,
            md_analysis: None,
            pd_toolchain: probe_denovo_toolchain(),
            ppi_partner_path: String::new(),
            ppi_rec_hotspots: String::new(),
            ppi_lig_hotspots: String::new(),
            ppi_report: None,
            workspace: WorkspaceWindows::default(),
            tutorial_state: TutorialState::default(),
            show_gridbox_3d: true,
            click_box_opens_dockcraft: true,
            oligo_target_name: "MYC_mRNA_demo".to_string(),
            oligo_mrna_seq: "ATGCCCCTCAACGTAAGCTTCACCAACAGGAACTATGACCTCGACTACGACTCGGTGCAGCCGTATTTCTACTGCGACGAGGAGGAGAACTTCTACCAGCAGCAGCAGCAGAGCGAGCTGCAGCCCCCGGCGCCCAGCGAGGATATCTGGAAGAAATTCGAGCTGCTGCCCACCCCGCTC".to_string(),
            oligo_modality: OligoModality::SiRna,
            oligo_organ: "liver".to_string(),
            oligo_report: None,
            kb_cache: KbRuntimeCache::load_local(),
            kb_target_query: "KL".to_string(),
        };
        if let Some(tgt) = app
            .kb_cache
            .shared_context
            .as_ref()
            .and_then(|s| s.active_target.clone())
        {
            app.kb_target_query = tgt;
        }

        if let Some(bundle_path) = startup.dock_bundle {
            if let Ok(raw) = std::fs::read_to_string(&bundle_path)
                && let Ok(bundle) = serde_json::from_str::<DockCraftSceneBundle>(&raw)
                && let Ok(msg) = app.session.load_dockcraft_bundle(bundle)
            {
                app.right_tab = RightModuleTab::ViewDockX;
                app.console_log.push(msg.clone());
                app.status_line = msg;
            }
        } else if let Some(open_p) = startup.open_file {
            app.open_path_input = open_p.display().to_string();
            let low = open_p.to_string_lossy().to_ascii_lowercase();
            if low.ends_with(".biomol.zip") {
                if let Ok((restored, sum)) = biomol_script::load_session_zip(&open_p) {
                    app.session = restored;
                    app.session_zip_path = open_p.display().to_string();
                    if sum.has_viewdock {
                        app.right_tab = RightModuleTab::ViewDockX;
                    }
                    let msg = format!(
                        "Loaded verified portable session '{}' ({} models, {} scenes, ViewDockX={}).",
                        open_p.display(),
                        sum.model_count,
                        sum.scene_count,
                        sum.has_viewdock
                    );
                    app.console_log.push(msg.clone());
                    app.status_line = msg;
                }
            } else if low.ends_with(".dockbundle.json") {
                if let Ok(raw) = std::fs::read_to_string(&open_p)
                    && let Ok(bundle) = serde_json::from_str::<DockCraftSceneBundle>(&raw)
                    && let Ok(msg) = app.session.load_dockcraft_bundle(bundle)
                {
                    app.right_tab = RightModuleTab::ViewDockX;
                    app.console_log.push(msg.clone());
                    app.status_line = msg;
                }
            } else if let Ok(msg) = app.session.load_structure_file(&open_p) {
                app.console_log.push(msg.clone());
                app.status_line = msg;
            }
        } else {
            let default_pdb = PathBuf::from(&app.open_path_input);
            if default_pdb.is_file()
                && let Ok(msg) = app.session.load_structure_file(&default_pdb)
            {
                app.console_log.push(msg.clone());
                app.status_line = msg;
            }
        }
        if let Ok(r) = analyze_ncrna_mrna(&app.rna_name, "ncRNA — Riboswitch", &app.rna_seq, None)
        {
            app.rna_report = Some(r);
        }
        app.sync_viewport_scene();
        app
    }

    fn sync_viewport_scene(&mut self) {
        if self.session.dirty_geometry {
            self.session.sync_active_render_opts();
            let data = self.session.build_viewport_scene();
            self.viewport_scene.update(data);
            self.session.dirty_geometry = false;
        }
        // Always keep synchronous `biomol.get_selection_box` snapshot fresh for DockCraft!
        if let Some(ref srv) = self.link_server {
            srv.set_selection_box(self.session.current_selection_box_snapshot(5.0));
        }
    }

    fn run_dsl(&mut self, cmd: &str) {
        match self.session.execute_dsl(cmd) {
            Ok(out) => {
                self.console_log.push(format!("> {cmd}"));
                for line in out.lines() {
                    self.console_log.push(line.to_string());
                }
                self.status_line = out.lines().last().unwrap_or("OK").to_string();
            }
            Err(e) => {
                self.console_log.push(format!("> {cmd}"));
                self.console_log.push(format!("ERROR: {e}"));
                self.status_line = format!("Error: {e}");
            }
        }
        if self.console_log.len() > 200 {
            let drain = self.console_log.len() - 200;
            self.console_log.drain(..drain);
        }
        self.sync_viewport_scene();
    }

    fn poll_craft_link_inbox(&mut self) {
        let cmds: Vec<InboundLinkCommand> = self
            .link_server
            .as_ref()
            .map(CraftBioLinkServer::drain_inbox)
            .unwrap_or_default();
        for cmd in cmds {
            match cmd {
                InboundLinkCommand::OpenPdb {
                    path,
                    source_app,
                    module_hint,
                } => match validate_craft_link_input_path(&path, CRAFT_LINK_STRUCT_EXTS) {
                    Ok(safe_path) => {
                        self.open_path_input = safe_path.display().to_string();
                        match self.session.load_structure_file(&safe_path) {
                            Ok(msg) => {
                                self.console_log
                                    .push(format!("[Craft Link ← {source_app}] {msg}"));
                                self.status_line = msg;
                                if let Some(m) = module_hint {
                                    if is_safe_craft_link_module_hint(&m) {
                                        self.run_dsl(&format!("module {m}"));
                                    } else {
                                        self.console_log.push(format!(
                                            "[Craft Link BLOCKED ← {source_app}] rejected unsafe module_hint '{m}'"
                                        ));
                                    }
                                }
                            }
                            Err(e) => self.console_log.push(format!("[Craft Link ERROR] {e}")),
                        }
                    }
                    Err(reason) => {
                        self.console_log.push(format!(
                            "[Craft Link BLOCKED ← {source_app}] OpenPdb rejected: {reason}"
                        ));
                    }
                },
                InboundLinkCommand::LoadTrajectory {
                    pdb_path,
                    dcd_path,
                    source_app,
                } => {
                    let safe_pdb =
                        validate_craft_link_input_path(&pdb_path, CRAFT_LINK_STRUCT_EXTS);
                    let safe_traj = validate_craft_link_input_path(&dcd_path, CRAFT_LINK_TRAJ_EXTS);
                    match (safe_pdb, safe_traj) {
                        (Ok(pdb_p), Ok(traj_p)) => {
                            let traj_str = traj_p.display().to_string();
                            if traj_str.contains([';', '\n', '\r', '"']) {
                                self.console_log.push(format!(
                                    "[Craft Link BLOCKED ← {source_app}] rejected trajectory path with control/separator chars"
                                ));
                            } else {
                                self.open_path_input = pdb_p.display().to_string();
                                if let Ok(msg) = self.session.load_structure_file(&pdb_p) {
                                    self.console_log
                                        .push(format!("[Craft Link ← {source_app}] {msg}"));
                                    self.run_dsl(&format!("load_dcd \"{traj_str}\""));
                                    self.playing_trajectory = true;
                                }
                            }
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            self.console_log.push(format!(
                                "[Craft Link BLOCKED ← {source_app}] LoadTrajectory rejected: {e}"
                            ));
                        }
                    }
                }
                InboundLinkCommand::LoadScene(doc) => {
                    if let Some(ref raw) = doc.inline_pdb {
                        let _ =
                            self.session
                                .load_structure_text(&doc.title, raw, doc.pdb_path.clone());
                    } else if let Some(ref p) = doc.pdb_path {
                        match validate_craft_link_input_path(p, CRAFT_LINK_STRUCT_EXTS) {
                            Ok(safe_p) => {
                                let _ = self.session.load_structure_file(&safe_p);
                            }
                            Err(reason) => {
                                self.console_log.push(format!(
                                    "[Craft Link BLOCKED ← {}] LoadScene pdb_path rejected: {reason}",
                                    doc.source_app
                                ));
                                continue;
                            }
                        }
                    }
                    self.session.render_opts.representation = doc.representation;
                    self.session.render_opts.color_scheme = doc.color_scheme;
                    self.session.render_opts.sphere_overlays = doc.sphere_overlays;
                    self.session.render_opts.line_overlays = doc.line_overlays;
                    self.session.sync_active_render_opts();
                    self.session.dirty_geometry = true;
                    self.console_log.push(format!(
                        "[Craft Link ← {}] Loaded scene '{}'",
                        doc.source_app, doc.title
                    ));
                }
                InboundLinkCommand::LoadDockCraftBundle(bundle) => {
                    let src = bundle.source_app.clone();
                    match self.session.load_dockcraft_bundle(*bundle) {
                        Ok(msg) => {
                            self.right_tab = RightModuleTab::ViewDockX;
                            self.console_log.push(format!("[Craft Link ← {src}] {msg}"));
                            self.status_line = msg;
                        }
                        Err(e) => {
                            self.console_log
                                .push(format!("[Craft Link ← {src} ERROR] {e}"));
                        }
                    }
                }
                InboundLinkCommand::ImportArtCraftBundle(payload) => {
                    let msg = format!(
                        "[Craft Link ← {}] ArtCraft bundle '{}' staged at {}",
                        payload.source_app, payload.title, payload.bundle_dir
                    );
                    self.console_log.push(msg.clone());
                    self.status_line = msg;
                }
                InboundLinkCommand::RunDsl {
                    command,
                    source_app,
                } => {
                    // Audit F3-05 / B1: external Craft Link peers may only execute sandbox-vetted
                    // visualization/analysis DSL verbs — never filesystem/export/movie verbs.
                    if let Err(why) = biomol_script::vet_dsl_for_sandbox(&command) {
                        self.console_log.push(format!(
                            "[Craft Link BLOCKED ← {source_app}] DSL rejected: {why}"
                        ));
                    } else {
                        self.console_log
                            .push(format!("[Craft Link ← {source_app}] DSL: {command}"));
                        self.run_dsl(&command);
                    }
                }
            }
        }
        self.sync_viewport_scene();
    }

    fn spawn_sibling(&mut self, bin: &str) {
        match Command::new(bin).spawn() {
            Ok(_) => self.status_line = format!("Launched {bin}"),
            Err(e) => self.status_line = format!("Could not launch {bin}: {e}"),
        }
    }

    fn active_grid_box(&self) -> Option<GridBox3D> {
        if let Some(ref vd) = self.session.viewdock
            && vd.show_grid_box
            && let Some(gb) = vd.editable_grid_box
        {
            return Some(gb);
        }
        if self.show_gridbox_3d {
            return self.session.render_opts.grid_box;
        }
        None
    }

    fn ensure_grid_box_visible(&mut self) {
        self.show_gridbox_3d = true;
        if self.active_grid_box().is_some() {
            return;
        }
        if let Some(first_pocket) = self.session.binding_pockets.first() {
            let pid = first_pocket.pocket_id;
            self.run_dsl(&format!("pocket_box {pid}"));
            return;
        }
        if let Some(snap) = self.session.current_selection_box_snapshot(5.0) {
            self.session.render_opts.grid_box = Some(snap.grid_box);
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
            return;
        }
        if let Some(mol) = self.session.active_molecule()
            && !mol.atoms.is_empty()
        {
            let n = mol.atoms.len() as f64;
            let mut sum = [0.0_f64; 3];
            for a in &mol.atoms {
                sum[0] += a.coords[0];
                sum[1] += a.coords[1];
                sum[2] += a.coords[2];
            }
            self.session.render_opts.grid_box = Some(GridBox3D {
                center: [sum[0] / n, sum[1] / n, sum[2] / n],
                size: [22.0, 22.0, 22.0],
                spacing: 0.375,
            });
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
    }

    fn open_dockcraft_gui_with_box(&mut self) {
        let Some(mol) = self.session.active_molecule().cloned() else {
            self.status_line = "Carga primero una estructura receptora.".to_string();
            return;
        };
        self.ensure_grid_box_visible();
        let gb = self
            .active_grid_box()
            .or_else(|| {
                self.session
                    .current_selection_box_snapshot(5.0)
                    .map(|s| s.grid_box)
            })
            .unwrap_or(GridBox3D {
                center: [0.0, 0.0, 0.0],
                size: [22.0, 22.0, 22.0],
                spacing: 0.375,
            });
        let tmp_dir = std::env::temp_dir().join("biomolcraft_dock_handoff");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let rec_path = tmp_dir.join("receptor.pdb");
        if let Err(e) = std::fs::write(&rec_path, write_pdb(&mol)) {
            self.status_line = format!("No se pudo escribir receptor temporal: {e}");
            return;
        }
        let box_json = serde_json::json!({
            "center": gb.center,
            "size": gb.size,
            "source": "biomolcraft",
            "receptor_pdb": rec_path.display().to_string(),
        });
        let _ = std::fs::write(
            tmp_dir.join("gridbox.json"),
            serde_json::to_string_pretty(&box_json).unwrap_or_default(),
        );
        let center_s = format!(
            "{:.3},{:.3},{:.3}",
            gb.center[0], gb.center[1], gb.center[2]
        );
        let size_s = format!("{:.2},{:.2},{:.2}", gb.size[0], gb.size[1], gb.size[2]);
        match Command::new("dockcraft")
            .arg(&rec_path)
            .args(["--box-center", &center_s, "--box-size", &size_s])
            .spawn()
        {
            Ok(_) => {
                let msg = format!(
                    "Abierto DockCraft con receptor + Caja 3D ({:.1},{:.1},{:.1} | {:.0}×{:.0}×{:.0} Å)",
                    gb.center[0], gb.center[1], gb.center[2], gb.size[0], gb.size[1], gb.size[2]
                );
                self.status_line = msg.clone();
                self.console_log.push(msg);
            }
            Err(e) => {
                self.status_line = format!("No se pudo abrir la ventana de dockcraft: {e}");
            }
        }
    }

    fn dock_here_in_dockcraft(&mut self) {
        let lig_path_str = self.dock_ligand_input.trim().to_string();
        if lig_path_str.is_empty() {
            self.open_dockcraft_gui_with_box();
            return;
        }
        let Some(mol) = self.session.active_molecule().cloned() else {
            self.status_line = "Carga primero una estructura receptora.".to_string();
            return;
        };
        self.ensure_grid_box_visible();
        let Some(gb) = self.active_grid_box().or_else(|| {
            self.session
                .current_selection_box_snapshot(5.0)
                .map(|s| s.grid_box)
        }) else {
            self.status_line = "Activa o ajusta la Caja de Selección 3D primero.".to_string();
            return;
        };
        let tmp_dir = std::env::temp_dir().join("biomolcraft_dock_handoff");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let rec_path = tmp_dir.join("receptor.pdb");
        if let Err(e) = std::fs::write(&rec_path, write_pdb(&mol)) {
            self.status_line = format!("Failed to write temp receptor: {e}");
            return;
        }
        let out_bundle = tmp_dir.join("viewdock_result.dockbundle.json");
        let out_sdf = tmp_dir.join("docked_poses.sdf");
        let center_s = format!(
            "{:.3},{:.3},{:.3}",
            gb.center[0], gb.center[1], gb.center[2]
        );
        let size_s = format!("{:.2},{:.2},{:.2}", gb.size[0], gb.size[1], gb.size[2]);
        let res = Command::new("dockcraft-cli")
            .args([
                "dock",
                "--receptor",
                &rec_path.display().to_string(),
                "--ligand",
                &lig_path_str,
                "--center",
                &center_s,
                "--size",
                &size_s,
                "--rerank-hyde",
                "--out-sdf",
                &out_sdf.display().to_string(),
                "--out-dock-bundle",
                &out_bundle.display().to_string(),
            ])
            .output();
        match res {
            Ok(out) if out.status.success() && out_bundle.is_file() => {
                self.run_dsl(&format!("load_dock {}", out_bundle.display()));
                self.workspace.open(MiniAppId::DockingPockets);
            }
            Ok(out) => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                self.status_line = format!("dockcraft-cli dock failed: {err}");
                self.console_log.push(self.status_line.clone());
            }
            Err(e) => self.status_line = format!("Could not invoke dockcraft-cli: {e}"),
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Ctrl+K toggles the unified Command Palette anytime (even while editing text!)
        if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::K)) {
            self.palette_open = !self.palette_open;
            if self.palette_open {
                self.palette_query.clear();
            }
            return;
        }
        if self.palette_open && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.palette_open = false;
            return;
        }
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        let fkeys = [
            (egui::Key::F1, "f1"),
            (egui::Key::F2, "f2"),
            (egui::Key::F3, "f3"),
            (egui::Key::F4, "f4"),
            (egui::Key::F5, "f5"),
            (egui::Key::F6, "f6"),
            (egui::Key::F7, "f7"),
            (egui::Key::F8, "f8"),
            (egui::Key::F9, "f9"),
            (egui::Key::F10, "f10"),
            (egui::Key::F11, "f11"),
            (egui::Key::F12, "f12"),
        ];
        for (k, name) in fkeys {
            if ctx.input(|i| i.key_pressed(k)) {
                if shift {
                    self.run_dsl(&format!("scene save {name}"));
                } else {
                    self.run_dsl(&format!("scene recall {name}"));
                }
            }
        }
        // Instant ViewDockX pose scrubbing with Up / Down arrow keys!
        if let Some(ref vd) = self.session.viewdock
            && !vd.bundle.poses.is_empty()
        {
            let cur = vd.active_pose_idx;
            let len = vd.bundle.poses.len();
            if ctx.input(|i| i.key_pressed(egui::Key::ArrowDown)) {
                let next = (cur + 1) % len;
                let _ = self.session.select_dock_pose(next);
                self.sync_viewport_scene();
            } else if ctx.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                let prev = if cur == 0 { len - 1 } else { cur - 1 };
                let _ = self.session.select_dock_pose(prev);
                self.sync_viewport_scene();
            }
        }
    }
    fn start_dir(&self) -> Option<&Path> {
        let trimmed = self.last_dir.trim();
        (!trimmed.is_empty()).then(|| Path::new(trimmed))
    }

    fn browse_open_structure(&mut self) {
        self.dialogs.ask(
            open_structure_file(self.start_dir()),
            BiomolDialogAction::OpenStructure,
        );
    }

    fn browse_load_session(&mut self) {
        let mut dlg = FileDialog::open()
            .title("Load BiomolCraft Portable Session (.biomol.zip)")
            .filter("BiomolCraft Session", &["zip"]);
        if let Some(dir) = self.start_dir().filter(|p| p.is_dir()) {
            dlg = dlg.directory(dir);
        }
        self.dialogs.ask(dlg, BiomolDialogAction::LoadSessionZip);
    }

    fn browse_save_session(&mut self) {
        self.dialogs.ask(
            save_file(
                "Save BiomolCraft Portable Session (.biomol.zip)",
                "biomolcraft_session.biomol.zip",
                "BiomolCraft Session",
                &["zip"],
                self.start_dir(),
            ),
            BiomolDialogAction::SaveSessionZip,
        );
    }

    fn process_dialog_answers(&mut self) {
        for (action, answer) in self.dialogs.take_answers() {
            match (action, answer) {
                (BiomolDialogAction::OpenStructure, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                            self.last_dir = parent.display().to_string();
                        }
                        self.open_path_input = p.display().to_string();
                        let cmd = format!("open {} replace", self.open_path_input);
                        self.run_dsl(&cmd);
                    }
                }
                (BiomolDialogAction::LoadSessionZip, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                            self.last_dir = parent.display().to_string();
                        }
                        self.session_zip_path = p.display().to_string();
                        let cmd = format!("load_session {}", self.session_zip_path);
                        self.run_dsl(&cmd);
                    }
                }
                (BiomolDialogAction::SaveSessionZip, Answer::Saved { path, .. }) => {
                    if let Some(parent) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                        self.last_dir = parent.display().to_string();
                    }
                    self.session_zip_path = path.display().to_string();
                    let cmd = format!("save_session {}", self.session_zip_path);
                    self.run_dsl(&cmd);
                }
                (BiomolDialogAction::SaveSessionZip, Answer::Paths(paths)) => {
                    if let Some(p) = paths.into_iter().next() {
                        if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                            self.last_dir = parent.display().to_string();
                        }
                        self.session_zip_path = p.display().to_string();
                        let cmd = format!("save_session {}", self.session_zip_path);
                        self.run_dsl(&cmd);
                    }
                }
                (_, Answer::Cancelled) => {
                    self.status_line = "File dialog cancelled.".to_string();
                }
                (_, Answer::Unavailable(why)) => {
                    self.status_line = format!("Native dialog unavailable: {why}");
                }
                (_, Answer::Message(_) | Answer::Saved { .. }) => {}
            }
        }
    }

    fn sync_theme_and_prefs(&mut self, ctx: &egui::Context) {
        let mode = ThemeMode::from_dark(self.dark_mode);
        if self.applied_theme != Some(mode) {
            CraftBioTheme::new(mode, AppAccent::BIOMOL_CYAN).apply(ctx);
            self.applied_theme = Some(mode);
        }
        self.settings.update(|prefs| {
            prefs.ui.dark_mode = self.dark_mode;
            prefs.ui.use_system_titlebar = self.use_system_titlebar;
            prefs.orthographic = self.session.camera.orthographic;
            prefs.last_dir.clone_from(&self.last_dir);
        });
        let now = Instant::now();
        let tick = self.settings.tick(now);
        if let Some(due) = tick.next_deadline {
            ctx.request_repaint_after(due.saturating_duration_since(now));
        }
    }
}

impl eframe::App for BiomolCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_craft_link_inbox();
        self.process_dialog_answers();
        self.sync_theme_and_prefs(&ctx);
        self.handle_shortcuts(&ctx);

        // Smooth trajectory animation playback for ANM modes, Rust MD, and OpenMM DCD trajectories
        if self.playing_trajectory {
            let interval =
                Duration::from_secs_f32((1.0 / self.traj_fps.clamp(1.0, 60.0)).max(0.016));
            if self.last_frame_tick.elapsed() >= interval {
                if let Some(mol) = self.session.active_molecule_mut()
                    && mol.frames.len() > 1
                {
                    let next = (mol.active_frame + 1) % mol.frames.len();
                    mol.set_active_frame(next);
                    self.session.dirty_geometry = true;
                    self.last_frame_tick = Instant::now();
                } else {
                    self.playing_trajectory = false;
                }
                self.sync_viewport_scene();
            }
            ctx.request_repaint_after(interval);
        }

        // Dynamic CraftBio Suite Ribbon
        egui::Panel::top("craftbio_suite_ribbon").show(ui, |ui| {
            let act = render_suite_ribbon_with_actions(ui, "biomolcraft", &self.kb_cache.ribbon);
            if act.refresh_requested {
                self.kb_cache.reload();
                self.status_line = "Reloaded CraftBio Suite registry & KB overlays.".to_string();
            }
            if let Some(tool_id) = act.clicked_tool {
                match launch_suite_tool(&tool_id) {
                    Ok(msg) => self.status_line = msg,
                    Err(err) => self.status_line = format!("Suite launcher: {err}"),
                }
            }
        });

        // Top Maestro-style Menu Bar (`File | View | Modeling | Modules | Suite`)
        egui::Panel::top("biomol_menu").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Open Structure (.pdb / .cif)...").clicked() {
                        self.browse_open_structure();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Load Pilot: 1N8Z (Trastuzumab – HER2)").clicked() {
                        self.open_path_input = example_structure_path("1N8Z.pdb");
                        self.run_dsl(&format!("open {} replace", self.open_path_input));
                        ui.close();
                    }
                    if ui
                        .button("Load Pilot: 5JDS (Envafolimab VHH – PD-L1)")
                        .clicked()
                    {
                        self.open_path_input = example_structure_path("5JDS.pdb");
                        self.run_dsl(&format!("open {} replace", self.open_path_input));
                        ui.close();
                    }
                    if ui
                        .button("Load Pilot: 1Y26 (Guanine Riboswitch ncRNA)")
                        .clicked()
                    {
                        self.open_path_input = example_structure_path("1Y26.pdb");
                        self.run_dsl(&format!("open {} replace", self.open_path_input));
                        ui.close();
                    }
                    ui.separator();
                    if ui
                        .button("Render 4K PNG (/tmp/biomolcraft_4k.png)")
                        .clicked()
                    {
                        self.run_dsl("png /tmp/biomolcraft_4k.png 3840 2160");
                        ui.close();
                    }
                    if ui
                        .button("Export Binary glTF 2.0 (/tmp/biomolcraft.glb)")
                        .clicked()
                    {
                        self.run_dsl("export_mesh /tmp/biomolcraft.glb");
                        ui.close();
                    }
                    if ui
                        .button("Export Wavefront OBJ (/tmp/biomolcraft.obj)")
                        .clicked()
                    {
                        self.run_dsl("export_mesh /tmp/biomolcraft.obj");
                        ui.close();
                    }
                    if ui
                        .button("Save CraftScene (/tmp/biomolcraft.craftscene.json)")
                        .clicked()
                    {
                        self.run_dsl("save /tmp/biomolcraft.craftscene.json");
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Save Portable Session (.biomol.zip)...").clicked() {
                        self.browse_save_session();
                        ui.close();
                    }
                    if ui.button("Load Portable Session (.biomol.zip)...").clicked() {
                        self.browse_load_session();
                        ui.close();
                    }
                    if ui.button("Command Palette (Ctrl+K)").clicked() {
                        self.palette_open = true;
                        self.palette_query.clear();
                        ui.close();
                    }
                });
                ui.menu_button("View", |ui| {
                    if ui.button("Preset: ChimeraX Soft (White + SSAO)").clicked() {
                        self.run_dsl("preset chimerax_soft");
                        ui.close();
                    }
                    if ui.button("Preset: PyMOL Publication White").clicked() {
                        self.run_dsl("preset pub_white");
                        ui.close();
                    }
                    if ui.button("Preset: Dark Studio Rim").clicked() {
                        self.run_dsl("preset pub_dark");
                        ui.close();
                    }
                    ui.separator();
                    if ui
                        .button(if self.dark_mode {
                            "Light UI Chrome"
                        } else {
                            "Dark UI Chrome"
                        })
                        .clicked()
                    {
                        self.dark_mode = !self.dark_mode;
                        ui.close();
                    }
                    if ui.button("Center / Reset Camera").clicked() {
                        self.run_dsl("reset");
                        ui.close();
                    }
                    if ui
                        .checkbox(&mut self.session.camera.orthographic, "Orthographic Camera")
                        .changed()
                    {
                        ui.close();
                    }
                    if ui
                        .checkbox(
                            &mut self.use_system_titlebar,
                            "Use System Titlebar (restart)",
                        )
                        .changed()
                    {
                        self.status_line =
                            "Window frame preference saved (restart to apply).".to_string();
                        ui.close();
                    }
                });
                ui.menu_button("Modeling", |ui| {
                    if ui.button("Undo Last 3D Edit").clicked() {
                        self.run_dsl("undo");
                        ui.close();
                    }
                    if ui.button("Redo 3D Edit").clicked() {
                        self.run_dsl("redo");
                        ui.close();
                    }
                    if ui.button("Minimize Local MM (80 steps)").clicked() {
                        self.run_dsl("minimize 80");
                        ui.close();
                    }
                });
                ui.menu_button("Mini-Apps", |ui| {
                    for meta in ALL_MINI_APPS {
                        let open = self.workspace.open_apps.contains(&meta.id);
                        let lbl = if open {
                            format!("✓ {}", meta.short_label)
                        } else {
                            meta.short_label.to_string()
                        };
                        if ui
                            .button(lbl)
                            .on_hover_text(meta.what_it_does)
                            .clicked()
                        {
                            self.workspace.toggle(meta.id);
                            if meta.id == MiniAppId::DockingPockets {
                                self.ensure_grid_box_visible();
                            }
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui
                        .checkbox(
                            &mut self.workspace.show_classic_right_panel,
                            "Mostrar panel lateral derecho clásico",
                        )
                        .changed()
                    {
                        ui.close();
                    }
                    if ui
                        .checkbox(
                            &mut self.workspace.left_panel_floating,
                            "Panel Modelos/Estilos como ventana flotante móvil",
                        )
                        .changed()
                    {
                        ui.close();
                    }
                    if ui
                        .checkbox(
                            &mut self.workspace.console_panel_floating,
                            "Panel Secuencia/Consola como ventana flotante móvil",
                        )
                        .changed()
                    {
                        ui.close();
                    }
                });
                ui.menu_button("Suite (CraftBio & ArtCraft)", |ui| {
                    for (lbl, bin) in [
                        ("DockCraft (SBDD Docking & FEP)", "dockcraft"),
                        ("ChemCraft (Small-Mol, Synthesis & NRPs)", "chemcraft"),
                        ("AdmetCraft (ADMET & PBPK)", "admetcraft"),
                    ] {
                        if ui.button(lbl).clicked() {
                            if bin == "dockcraft" {
                                self.open_dockcraft_gui_with_box();
                            } else {
                                self.spawn_sibling(bin);
                            }
                            ui.close();
                        }
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("⌘ Ctrl+K Palette")
                        .on_hover_text("Open Unified BiomolCraft Command Palette (Ctrl+K)")
                        .clicked()
                    {
                        self.palette_open = !self.palette_open;
                        self.palette_query.clear();
                    }
                    let mut mode = ThemeMode::from_dark(self.dark_mode);
                    if theme_toggle_button(ui, &mut mode) {
                        self.dark_mode = mode.is_dark();
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "BiomolCraft v{} · Tutoriales · Mini-Apps Móviles · Caja Docking 3D → DockCraft",
                            env!("CARGO_PKG_VERSION")
                        ))
                        .strong()
                        .color(AppAccent::BIOMOL_CYAN.color32()),
                    );
                });
            });
        });

        // Floating Mini-Application Launcher Bar (1-click movable & expandable windows)
        egui::Panel::top("biomol_miniapp_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Mini-Apps:");
                for meta in ALL_MINI_APPS {
                    let is_open = self.workspace.open_apps.contains(&meta.id);
                    let [r, g, b] = meta.accent_rgb;
                    let text = if is_open {
                        egui::RichText::new(meta.short_label)
                            .strong()
                            .color(egui::Color32::WHITE)
                    } else {
                        egui::RichText::new(meta.short_label)
                    };
                    let btn = egui::Button::new(text).fill(if is_open {
                        egui::Color32::from_rgb(r, g, b)
                    } else {
                        ui.visuals().widgets.inactive.weak_bg_fill
                    });
                    if ui
                        .add(btn)
                        .on_hover_text(format!(
                            "{}\n\nCuándo usarla: {}\nFlujo: {}",
                            meta.what_it_does, meta.when_to_use, meta.io_summary
                        ))
                        .clicked()
                    {
                        self.workspace.toggle(meta.id);
                        if meta.id == MiniAppId::DockingPockets
                            && self.workspace.open_apps.contains(&MiniAppId::DockingPockets)
                        {
                            self.ensure_grid_box_visible();
                        }
                    }
                }
                ui.separator();
                let box_active = self.active_grid_box().is_some();
                if ui
                    .small_button(if box_active {
                        "📦 Caja 3D: ON"
                    } else {
                        "📦 Mostrar Caja 3D"
                    })
                    .on_hover_text(
                        "Muestra/oculta la Caja de Selección 3D de Docking en el visor (clic sobre la caja abre DockCraft)",
                    )
                    .clicked()
                {
                    if box_active {
                        self.show_gridbox_3d = false;
                        if let Some(ref mut vd) = self.session.viewdock {
                            vd.show_grid_box = false;
                        }
                    } else {
                        self.ensure_grid_box_visible();
                    }
                }
                if ui
                    .small_button(if self.workspace.left_panel_floating {
                        "📌 Modelos"
                    } else {
                        "🪟 Flotar Modelos"
                    })
                    .on_hover_text("Alterna el panel de Modelos y Estilos entre acoplado o ventana flotante móvil")
                    .clicked()
                {
                    self.workspace.left_panel_floating = !self.workspace.left_panel_floating;
                    self.workspace.show_left_panel = true;
                }
                if ui
                    .small_button(if self.workspace.console_panel_floating {
                        "📌 Consola"
                    } else {
                        "🪟 Flotar Consola"
                    })
                    .on_hover_text("Alterna la barra de Secuencia y Consola entre acoplada o ventana flotante móvil")
                    .clicked()
                {
                    self.workspace.console_panel_floating = !self.workspace.console_panel_floating;
                    self.workspace.show_console_panel = true;
                }
            });
        });

        // Bottom Dock (or Detachable Movable Window): Sequence Strip + Trajectory Scrubber + Command Console
        if self.workspace.show_console_panel {
            if self.workspace.console_panel_floating {
                let mut open = self.workspace.show_console_panel;
                egui::Window::new("⌨ Secuencia, Trayectoria y Consola DSL")
                    .open(&mut open)
                    .movable(true)
                    .resizable(true)
                    .collapsible(true)
                    .default_size([760.0, 230.0])
                    .min_size([380.0, 150.0])
                    .show(&ctx, |ui| self.ui_bottom_console_contents(ui));
                self.workspace.show_console_panel = open;
            } else {
                egui::Panel::bottom("biomol_bottom")
                    .resizable(true)
                    .default_size(145.0)
                    .max_size(460.0)
                    .show(ui, |ui| self.ui_bottom_console_contents(ui));
            }
        }

        // Unified `Ctrl+K` Command Palette Modal (driven by `biomol_script::COMMAND_REGISTRY`)
        if self.palette_open {
            let mut close_pal = false;
            let mut chosen_cmd: Option<(String, bool)> = None;
            egui::Window::new("BiomolCraft Command Palette (Ctrl+K)")
                .collapsible(false)
                .resizable(true)
                .default_width(580.0)
                .default_height(380.0)
                .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
                .show(&ctx, |ui| {
                    ui.horizontal(|ui| {
                        let r = ui.add(
                            egui::TextEdit::singleline(&mut self.palette_query)
                                .desired_width(ui.available_width() - 62.0)
                                .hint_text("Type command, category, or keyword (e.g. session, glycan, vop, push, morph)..."),
                        );
                        r.request_focus();
                        if ui.button("Close").clicked() {
                            close_pal = true;
                        }
                    });
                    ui.separator();
                    let matches = filter_command_palette(&self.palette_query);
                    if ui.input(|i| i.key_pressed(egui::Key::Enter))
                        && let Some(first) = matches.first()
                    {
                        let run_direct = !first.syntax.contains('<') && !first.syntax.contains('[');
                        chosen_cmd = Some((
                            if run_direct {
                                first.name.to_string()
                            } else {
                                format!("{} ", first.name)
                            },
                            run_direct,
                        ));
                    }
                    ui.small(format!(
                        "{} matching command(s) — click to insert/run, Esc to close",
                        matches.len()
                    ));
                    egui::ScrollArea::vertical()
                        .max_height(300.0)
                        .show(ui, |ui| {
                            for spec in matches.iter().take(40) {
                                let run_direct =
                                    !spec.syntax.contains('<') && !spec.syntax.contains('[');
                                ui.horizontal(|ui| {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(56, 189, 248),
                                        format!("[{}]", spec.category),
                                    );
                                    if ui.button(spec.syntax).clicked() {
                                        chosen_cmd = Some((
                                            if run_direct {
                                                spec.name.to_string()
                                            } else {
                                                format!("{} ", spec.name)
                                            },
                                            run_direct,
                                        ));
                                    }
                                });
                                ui.small(spec.description);
                                ui.separator();
                            }
                        });
                });
            if close_pal {
                self.palette_open = false;
            }
            if let Some((txt, run_direct)) = chosen_cmd {
                self.palette_open = false;
                if run_direct {
                    self.run_dsl(&txt);
                } else {
                    self.console_input = txt;
                }
            }
        }

        // Left Panel (or Detachable Movable Window): Multi-Model Panel, Fetch, Styles & Scenes
        if self.workspace.show_left_panel {
            if self.workspace.left_panel_floating {
                let mut open = self.workspace.show_left_panel;
                egui::Window::new("🧩 Modelos, Estilos y Escenas")
                    .open(&mut open)
                    .movable(true)
                    .resizable(true)
                    .collapsible(true)
                    .default_size([320.0, 620.0])
                    .min_size([250.0, 280.0])
                    .show(&ctx, |ui| self.ui_left_scene_panel(ui));
                self.workspace.show_left_panel = open;
            } else {
                egui::Panel::left("biomol_scene_tree")
                    .resizable(true)
                    .default_size(265.0)
                    .max_size(540.0)
                    .show(ui, |ui| self.ui_left_scene_panel(ui));
            }
        }

        // Optional Classic Right Dockable Panel (hidden by default so floating Mini-Apps shine)
        if self.workspace.show_classic_right_panel {
            egui::Panel::right("biomol_modules_panel")
                .resizable(true)
                .default_size(420.0)
                .max_size(900.0)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for (t, lbl) in [
                            (RightModuleTab::ViewDockX, "ViewDockX"),
                            (RightModuleTab::Measure, "Measure"),
                            (RightModuleTab::RamaAgg, "Rama / Agg"),
                            (RightModuleTab::MsaPae, "MSA / PAE"),
                            (RightModuleTab::MovieMorph, "Movie / Morph"),
                            (RightModuleTab::SymGlycans, "Sym / SNFG"),
                            (RightModuleTab::Modeling, "Model 3D"),
                            (RightModuleTab::Physics, "Physics"),
                            (RightModuleTab::CryoEm, "Cryo-EM"),
                            (RightModuleTab::Antibodies, "Ab / VHH"),
                            (RightModuleTab::NcRnaMrna, "ncRNA/mRNA"),
                            (RightModuleTab::Enzymes, "Enzymes"),
                            (RightModuleTab::AdcPk, "ADC / PK"),
                            (RightModuleTab::DeNovo, "De Novo"),
                            (RightModuleTab::ProteinDesign, "ProteinDesign"),
                            (RightModuleTab::SuitePlugins, "Suite/Plugins"),
                            (RightModuleTab::Evidence, "Evidence"),
                        ] {
                            ui.selectable_value(&mut self.right_tab, t, lbl);
                        }
                    });
                    ui.separator();
                    egui::ScrollArea::vertical().show(ui, |ui| match self.right_tab {
                        RightModuleTab::ViewDockX => self.ui_viewdockx_module(ui),
                        RightModuleTab::Measure => self.ui_measure_module(ui),
                        RightModuleTab::RamaAgg => self.ui_rama_agg_module(ui),
                        RightModuleTab::MsaPae => self.ui_msa_pae_module(ui),
                        RightModuleTab::MovieMorph => self.ui_movie_morph_module(ui),
                        RightModuleTab::SymGlycans => self.ui_sym_glycans_module(ui),
                        RightModuleTab::Modeling => self.ui_modeling_module(ui),
                        RightModuleTab::Physics => self.ui_physics_module(ui),
                        RightModuleTab::CryoEm => self.ui_cryoem_module(ui),
                        RightModuleTab::Antibodies => self.ui_antibody_module(ui),
                        RightModuleTab::NcRnaMrna => self.ui_ncrna_module(ui),
                        RightModuleTab::Enzymes => self.ui_enzyme_module(ui),
                        RightModuleTab::AdcPk => self.ui_adc_pk_module(ui),
                        RightModuleTab::DeNovo => self.ui_denovo_module(ui),
                        RightModuleTab::ProteinDesign => self.ui_protein_design_module(ui),
                        RightModuleTab::SuitePlugins => self.ui_suite_plugins_module(ui),
                        RightModuleTab::Evidence => self.ui_evidence_panel(ui),
                    });
                });
        }

        // Center Primary 3D GPU Biomolecular Viewport (PCF Soft Shadows + SSAO + Drag-to-Sculpt + Clickable 3D Docking GridBox + HUD)
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let sculpt_drag_active = self.pick_mode == PickMode::SculptDrag
                    || ctx.input(|i| i.modifiers.shift)
                    || self.sculpt_drag_atom.is_some();
                let resp = show_biomol_viewport_ex(
                    ui,
                    &mut self.session.camera,
                    &self.viewport_scene,
                    self.session.render_opts.show_silhouettes,
                    true,
                    sculpt_drag_active,
                );
                // Paint live 3D/2D Labels, Color Key Legend & Calibrated Scale Bar directly over GPU viewport!
                self.paint_viewport_hud(ui, resp.rect);

                // Paint glowing 3D Docking GridBox wireframe & handle direct click -> open DockCraft window!
                let clicked_pos = if resp.clicked() && self.pick_mode == PickMode::Inspect {
                    resp.interact_pointer_pos()
                } else {
                    None
                };
                let opened_dockcraft_from_box =
                    self.paint_docking_gridbox_overlay(ui, resp.rect, clicked_pos);
                if opened_dockcraft_from_box {
                    self.open_dockcraft_gui_with_box();
                }

                // Interactive Mouse 3D Drag-to-Sculpt (Shift + Left-Drag or SculptDrag mode)
                if sculpt_drag_active
                    && resp.drag_started_by(egui::PointerButton::Primary)
                    && let Some(pos) = resp.interact_pointer_pos()
                    && let Some(mol) = self.session.active_molecule()
                {
                    let rect = resp.rect;
                    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
                    let ny = 1.0 - ((pos.y - rect.top()) / rect.height().max(1.0)) * 2.0;
                    let aspect = rect.width() / rect.height().max(1.0);
                    if let Some(ai) = self.session.camera.pick_atom(mol, nx, ny, aspect) {
                        let a = &mol.atoms[ai];
                        let lbl = format!("{}:{}{}.{}", a.chain, a.res_name, a.res_seq, a.name);
                        self.session.push_undo_snapshot();
                        self.sculpt_drag_atom = Some(ai);
                        self.picked_atom_info = format!("Dragging {lbl} (live MM sculpting)...");
                    }
                }
                if let Some(ai) = self.sculpt_drag_atom
                    && resp.dragged_by(egui::PointerButton::Primary)
                {
                    let d = resp.drag_delta();
                    if d.x * d.x + d.y * d.y > 0.25 {
                        let cam = self.session.camera.clone();
                        let h_px = resp.rect.height().max(1.0);
                        if let Some(mol) = self.session.active_molecule_mut()
                            && let Some(atom) = mol.atoms.get(ai)
                        {
                            let raw_disp =
                                cam.unproject_screen_delta_at_point(atom.coords, d.x, d.y, h_px);
                            let len = (raw_disp[0].powi(2)
                                + raw_disp[1].powi(2)
                                + raw_disp[2].powi(2))
                            .sqrt();
                            let disp = if len > 1.1 {
                                let k = 1.1 / len;
                                [raw_disp[0] * k, raw_disp[1] * k, raw_disp[2] * k]
                            } else {
                                raw_disp
                            };
                            if let Ok(rep) = tug_atom_with_sculpting(mol, ai, disp, 5.5, 22) {
                                let fb = format!(
                                    "Sculpt {} | {} atoms | MM E: {:.1}->{:.1} kcal/mol | ΔΔG_local: {:+.2}",
                                    rep.atom_label,
                                    rep.atoms_sculpted,
                                    rep.energy_before_kcal,
                                    rep.energy_after_kcal,
                                    rep.local_ddg_kcal
                                );
                                self.picked_atom_info = fb.clone();
                                self.sculpt_last_feedback = fb.clone();
                                self.status_line = fb;
                                self.session.dirty_geometry = true;
                                self.sync_viewport_scene();
                            }
                        }
                    }
                }
                if self.sculpt_drag_atom.is_some()
                    && (resp.drag_stopped_by(egui::PointerButton::Primary)
                        || !ctx.input(|i| i.pointer.primary_down()))
                {
                    self.sculpt_drag_atom = None;
                    self.console_log.push(self.sculpt_last_feedback.clone());
                }

                if !opened_dockcraft_from_box
                    && resp.clicked()
                    && let Some(pos) = resp.interact_pointer_pos()
                    && let Some(mol) = self.session.active_molecule()
                {
                    let rect = resp.rect;
                    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
                    let ny = 1.0 - ((pos.y - rect.top()) / rect.height().max(1.0)) * 2.0;
                    let aspect = rect.width() / rect.height().max(1.0);
                    if let Some(ai) = self.session.camera.pick_atom(mol, nx, ny, aspect) {
                        let a = &mol.atoms[ai];
                        self.mut_chain = a.chain.to_string();
                        self.mut_res_seq = a.res_seq;
                        self.tug_atom_spec = format!("{}:{}:{}", a.chain, a.res_seq, a.name);
                        self.picked_atom_info = format!(
                            "Picked {}:{}{}.{} ({}, B={:.1})",
                            a.chain, a.res_name, a.res_seq, a.name, a.element, a.b_factor
                        );
                        match self.pick_mode {
                            PickMode::Inspect | PickMode::SculptDrag => {}
                            PickMode::Distance => {
                                self.pick_buffer.push(ai);
                                if self.pick_buffer.len() >= 2 {
                                    let (p0, p1) = (self.pick_buffer[0], self.pick_buffer[1]);
                                    self.pick_buffer.clear();
                                    if let Ok(msg) = self.session.add_distance_measurement(p0, p1) {
                                        self.console_log.push(msg.clone());
                                        self.status_line = msg;
                                        self.sync_viewport_scene();
                                    }
                                }
                            }
                            PickMode::Angle => {
                                self.pick_buffer.push(ai);
                                if self.pick_buffer.len() >= 3 {
                                    let (p0, p1, p2) = (
                                        self.pick_buffer[0],
                                        self.pick_buffer[1],
                                        self.pick_buffer[2],
                                    );
                                    self.pick_buffer.clear();
                                    if let Ok(msg) = self.session.add_angle_measurement(p0, p1, p2)
                                    {
                                        self.console_log.push(msg.clone());
                                        self.status_line = msg;
                                        self.sync_viewport_scene();
                                    }
                                }
                            }
                            PickMode::Dihedral => {
                                self.pick_buffer.push(ai);
                                if self.pick_buffer.len() >= 4 {
                                    let (p0, p1, p2, p3) = (
                                        self.pick_buffer[0],
                                        self.pick_buffer[1],
                                        self.pick_buffer[2],
                                        self.pick_buffer[3],
                                    );
                                    self.pick_buffer.clear();
                                    if let Ok(msg) =
                                        self.session.add_dihedral_measurement(p0, p1, p2, p3)
                                    {
                                        self.console_log.push(msg.clone());
                                        self.status_line = msg;
                                        self.sync_viewport_scene();
                                    }
                                }
                            }
                        }
                    }
                }
            });

        // Render all open movable, resizable & expandable Floating Mini-Applications above the 3D canvas!
        self.render_floating_mini_apps(&ctx);
        self.dialogs.show_pending(Some(frame));
    }

    fn on_exit(&mut self) {
        let _ = self.settings.flush();
    }
}

impl BiomolCraftApp {
    fn ui_left_scene_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Modelos y Carga");
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.open_path_input)
                        .desired_width((ui.available_width() - 126.0).max(90.0)),
                );
                if ui.small_button("Open").clicked() {
                    let p = self.open_path_input.clone();
                    self.run_dsl(&format!("open {p} replace"));
                }
                if ui.small_button("+Add").clicked() {
                    let p = self.open_path_input.clone();
                    self.run_dsl(&format!("open {p} add"));
                }
                if ui
                    .small_button("...")
                    .on_hover_text("Browse PDB / mmCIF")
                    .clicked()
                {
                    self.browse_open_structure();
                }
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.fetch_id_input)
                        .desired_width((ui.available_width() - 56.0).max(130.0))
                        .hint_text("1N8Z | af:P04626 | pubchem:2244"),
                );
                if ui.small_button("Fetch").clicked() {
                    let id = self.fetch_id_input.clone();
                    self.run_dsl(&format!("fetch {id}"));
                }
            });

            ui.separator();
            ui.strong(format!("Modelos activos ({})", self.session.models.len()));
            let mut toggle_vis: Option<(usize, bool)> = None;
            let mut set_active: Option<usize> = None;
            let mut focus_idx: Option<usize> = None;
            let mut close_id: Option<u32> = None;
            for (idx, m) in self.session.models.iter().enumerate() {
                ui.horizontal(|ui| {
                    let mut v = m.visible;
                    if ui.checkbox(&mut v, "").changed() {
                        toggle_vis = Some((idx, v));
                    }
                    let is_act = idx == self.session.active_model_idx;
                    if ui
                        .selectable_label(is_act, format!("#{} {}", m.model_id, m.name))
                        .clicked()
                    {
                        set_active = Some(idx);
                    }
                    if ui
                        .small_button("◎")
                        .on_hover_text("Enfocar cámara")
                        .clicked()
                    {
                        focus_idx = Some(idx);
                    }
                    if ui
                        .small_button("×")
                        .on_hover_text("Cerrar modelo")
                        .clicked()
                    {
                        close_id = Some(m.model_id);
                    }
                });
            }
            if let Some((i, v)) = toggle_vis
                && let Some(m) = self.session.models.get_mut(i)
            {
                m.visible = v;
                self.session.dirty_geometry = true;
                self.sync_viewport_scene();
            }
            if let Some(i) = set_active
                && let Some(m) = self.session.models.get(i)
            {
                let mid = m.model_id;
                self.run_dsl(&format!("active #{mid}"));
            }
            if let Some(i) = focus_idx
                && let Some(m) = self.session.models.get(i)
            {
                let mol_clone = m.molecule.clone();
                self.session.camera.focus_on_biomolecule(&mol_clone);
            }
            if let Some(mid) = close_id {
                self.run_dsl(&format!("close #{mid}"));
            }

            ui.separator();
            ui.strong("Representación 3D");
            for r in [
                RepresentationKind::Cartoon,
                RepresentationKind::Putty,
                RepresentationKind::NucleicLadder,
                RepresentationKind::Sticks,
                RepresentationKind::Spheres,
                RepresentationKind::Surface,
            ] {
                if ui
                    .selectable_value(&mut self.session.render_opts.representation, r, r.label())
                    .clicked()
                {
                    self.session.dirty_geometry = true;
                    self.sync_viewport_scene();
                }
            }

            ui.separator();
            ui.strong("Colorear por");
            for c in [
                ColorScheme::Chain,
                ColorScheme::SecondaryStructure,
                ColorScheme::Rainbow,
                ColorScheme::Nucleotide,
                ColorScheme::ElementCpk,
                ColorScheme::CrystallographicBfactor,
                ColorScheme::BfactorPlddt,
                ColorScheme::Sap3D,
                ColorScheme::ElectrostaticEsp,
                ColorScheme::LipophilicityMlp,
            ] {
                if ui
                    .selectable_value(&mut self.session.render_opts.color_scheme, c, c.label())
                    .clicked()
                {
                    self.session.render_opts.residue_colors.clear();
                    self.session.dirty_geometry = true;
                    self.sync_viewport_scene();
                }
            }
            ui.add_space(4.0);
            if ui
                .checkbox(
                    &mut self.session.render_opts.show_surface_shell,
                    "Superficie SES suave",
                )
                .changed()
                || ui
                    .checkbox(
                        &mut self.session.render_opts.surface_wireframe,
                        "Malla Wireframe (isomesh)",
                    )
                    .changed()
                || ui
                    .checkbox(
                        &mut self.session.render_opts.show_rna_base_pairs,
                        "Pares de bases RNA 3D",
                    )
                    .changed()
                || ui
                    .checkbox(
                        &mut self.session.render_opts.show_silhouettes,
                        "Siluetas ChimeraX",
                    )
                    .changed()
                || ui
                    .checkbox(
                        &mut self.session.render_opts.show_snfg_glycans,
                        "Glicanos 3D SNFG",
                    )
                    .changed()
                || ui
                    .checkbox(
                        &mut self.session.render_opts.show_unit_cell,
                        "Celda unidad (CRYST1)",
                    )
                    .changed()
            {
                self.session.dirty_geometry = true;
                self.sync_viewport_scene();
            }

            ui.separator();
            egui::CollapsingHeader::new("Iluminación, Sombras y Planos")
                .default_open(false)
                .show(ui, |ui| {
                    let mut changed = false;
                    ui.horizontal(|ui| {
                        ui.label("Luz:");
                        egui::ComboBox::from_id_salt("lighting_preset_cb")
                            .selected_text(self.session.render_opts.lighting.label())
                            .show_ui(ui, |ui| {
                                for lp in [
                                    LightingPreset::Soft,
                                    LightingPreset::PublicationWhite,
                                    LightingPreset::Studio,
                                    LightingPreset::Full,
                                    LightingPreset::Flat,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut self.session.render_opts.lighting,
                                            lp,
                                            lp.label(),
                                        )
                                        .clicked()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });
                    changed |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.session.render_opts.ssao_strength,
                                0.0..=1.0,
                            )
                            .text("SSAO"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.session.render_opts.shadow_strength,
                                0.0..=1.0,
                            )
                            .text("Sombras"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.session.render_opts.surface_alpha,
                                0.2..=1.0,
                            )
                            .text("Surf α"),
                        )
                        .changed();
                    ui.checkbox(
                        &mut self.session.camera.clip_slab_enabled,
                        "Planos Near/Far",
                    );
                    if self.session.camera.clip_slab_enabled {
                        ui.add(
                            egui::Slider::new(&mut self.session.camera.clip_near_a, 1.0..=100.0)
                                .text("Front Å"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.session.camera.clip_far_a, 1.0..=120.0)
                                .text("Back Å"),
                        );
                    }
                    if changed {
                        self.session.dirty_geometry = true;
                        self.sync_viewport_scene();
                    }
                });

            ui.separator();
            egui::CollapsingHeader::new("Escenas guardadas (F1–F6)")
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for s in ["f1", "f2", "f3", "f4", "f5", "f6"] {
                            let exists = self.session.scenes.contains_key(s);
                            let lbl = if exists {
                                format!("● {}", s.to_uppercase())
                            } else {
                                s.to_uppercase()
                            };
                            if ui.small_button(lbl).clicked() {
                                if exists {
                                    self.run_dsl(&format!("scene recall {s}"));
                                } else {
                                    self.run_dsl(&format!("scene save {s}"));
                                }
                            }
                        }
                    });
                });

            ui.separator();
            if let Some(mol) = self.session.active_molecule() {
                ui.strong(format!("Cadenas ({})", mol.chains.len()));
                for ch in &mol.chains {
                    let badge = match ch.dominant_class {
                        ResidueClass::Protein => "[PROT]",
                        ResidueClass::Rna => "[RNA]",
                        ResidueClass::Dna => "[DNA]",
                        ResidueClass::Ligand => "[LIG]",
                        ResidueClass::Ion => "[ION]",
                        ResidueClass::Water => "[WAT]",
                    };
                    ui.small(format!(
                        "{badge} Chain {} — {} res",
                        ch.id,
                        ch.residues.len()
                    ));
                }
            }
        });
    }

    fn ui_bottom_console_contents(&mut self, ui: &mut egui::Ui) {
        let mut click_target: Option<(char, i32, char)> = None;
        let mut requested_frame: Option<usize> = None;
        if let Some(mol) = self.session.active_molecule() {
            ui.horizontal(|ui| {
                ui.strong("Secuencia:");
                if mol.frames.len() > 1 {
                    let play_lbl = if self.playing_trajectory {
                        "⏸ Pausa"
                    } else {
                        "▶ Play"
                    };
                    if ui.small_button(play_lbl).clicked() {
                        self.playing_trajectory = !self.playing_trajectory;
                        self.last_frame_tick = Instant::now();
                    }
                    let mut cur = mol.active_frame;
                    let max_f = mol.frames.len().saturating_sub(1);
                    if ui
                        .add(egui::Slider::new(&mut cur, 0..=max_f).text("Frame"))
                        .changed()
                    {
                        requested_frame = Some(cur);
                    }
                    ui.label(format!("({}/{})", cur + 1, mol.frames.len()));
                }
                ui.small(&self.picked_atom_info);
            });
            egui::ScrollArea::horizontal()
                .max_height(32.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for ch in &mol.chains {
                            if !matches!(
                                ch.dominant_class,
                                ResidueClass::Protein | ResidueClass::Rna | ResidueClass::Dna
                            ) {
                                continue;
                            }
                            ui.colored_label(
                                egui::Color32::from_rgb(56, 189, 248),
                                format!("[{}]", ch.id),
                            );
                            for r in ch.residues.iter().take(140) {
                                if matches!(
                                    r.class,
                                    ResidueClass::Protein | ResidueClass::Rna | ResidueClass::Dna
                                ) && ui
                                    .small_button(format!("{}", r.code))
                                    .on_hover_text(format!(
                                        "{}:{}{}",
                                        r.chain, r.res_name, r.res_seq
                                    ))
                                    .clicked()
                                {
                                    click_target = Some((r.chain, r.res_seq, r.code));
                                }
                            }
                        }
                    });
                });
        }
        if let Some(f_idx) = requested_frame
            && let Some(mol) = self.session.active_molecule_mut()
        {
            mol.set_active_frame(f_idx);
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
        if let Some((c, rseq, code)) = click_target {
            self.mut_chain = c.to_string();
            self.mut_res_seq = rseq;
            self.picked_atom_info = format!("Seleccionado {c}:{code}{rseq}");
            self.run_dsl(&format!("select clicked, chain {c} and resi {rseq}"));
        }

        ui.separator();
        egui::ScrollArea::vertical()
            .max_height(60.0)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in self.console_log.iter().rev().take(12).rev() {
                    ui.monospace(line);
                }
            });
        let mut execute_now: Option<String> = None;
        let suggestions = if self.console_input.trim().is_empty() {
            Vec::new()
        } else {
            autocomplete_dsl(&self.console_input)
        };
        ui.horizontal(|ui| {
            ui.strong("DSL>");
            let resp = ui.add(
                egui::TextEdit::singleline(&mut self.console_input)
                    .desired_width((ui.available_width() - 125.0).max(160.0))
                    .hint_text("[TAB] autocompletar · ↑/↓ historial · Ctrl+K paleta"),
            );
            if resp.has_focus() {
                if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Tab))
                    && let Some(first) = suggestions.first()
                {
                    self.console_input = first.insert_text.clone();
                }
                let hlen = self.session.command_history.len();
                if hlen > 0 {
                    if ui.input(|i| i.key_pressed(egui::Key::ArrowUp)) {
                        let next = match self.history_cursor {
                            None => hlen - 1,
                            Some(0) => 0,
                            Some(idx) => idx - 1,
                        };
                        self.history_cursor = Some(next);
                        self.console_input = self.session.command_history[next].clone();
                    } else if ui.input(|i| i.key_pressed(egui::Key::ArrowDown))
                        && let Some(idx) = self.history_cursor
                    {
                        if idx + 1 < hlen {
                            self.history_cursor = Some(idx + 1);
                            self.console_input = self.session.command_history[idx + 1].clone();
                        } else {
                            self.history_cursor = None;
                            self.console_input.clear();
                        }
                    }
                }
            }
            if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                || ui.button("Run").clicked()
            {
                let cmd = std::mem::take(&mut self.console_input);
                self.history_cursor = None;
                if !cmd.trim().is_empty() {
                    execute_now = Some(cmd);
                }
            }
            if ui.small_button("Ctrl+K").clicked() {
                self.palette_open = true;
                self.palette_query.clear();
            }
        });
        if !suggestions.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.small("[TAB]:");
                for item in suggestions.iter().take(5) {
                    if ui
                        .small_button(&item.display_label)
                        .on_hover_text(item.description)
                        .clicked()
                    {
                        self.console_input = item.insert_text.clone();
                    }
                }
            });
        }
        if let Some(cmd) = execute_now {
            self.run_dsl(&cmd);
        }
    }

    /// Paint the glowing 3D Docking Selection Box (GridBox wireframe, corner handles, center target,
    /// and clickable floating banner) directly on top of the 3D GPU viewport. Returns `true` if the
    /// user clicked on the 3D box or its banner to open the DockCraft desktop window.
    fn paint_docking_gridbox_overlay(
        &self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        clicked_pos: Option<egui::Pos2>,
    ) -> bool {
        let Some(gb) = self.active_grid_box() else {
            return false;
        };
        let painter = ui.painter_at(rect);
        let w = rect.width().max(1.0) as u32;
        let h = rect.height().max(1.0) as u32;
        let [cx, cy, cz] = gb.center;
        let [hx, hy, hz] = [gb.size[0] * 0.5, gb.size[1] * 0.5, gb.size[2] * 0.5];

        let world_corners: [[f32; 3]; 8] = [
            [(cx - hx) as f32, (cy - hy) as f32, (cz - hz) as f32],
            [(cx + hx) as f32, (cy - hy) as f32, (cz - hz) as f32],
            [(cx + hx) as f32, (cy + hy) as f32, (cz - hz) as f32],
            [(cx - hx) as f32, (cy + hy) as f32, (cz - hz) as f32],
            [(cx - hx) as f32, (cy - hy) as f32, (cz + hz) as f32],
            [(cx + hx) as f32, (cy - hy) as f32, (cz + hz) as f32],
            [(cx + hx) as f32, (cy + hy) as f32, (cz + hz) as f32],
            [(cx - hx) as f32, (cy + hy) as f32, (cz + hz) as f32],
        ];
        let mut pts: [Option<egui::Pos2>; 8] = [None; 8];
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (i, wc) in world_corners.iter().enumerate() {
            if let Some((sx, sy, _)) = project_world_to_screen(&self.session.camera, *wc, w, h) {
                let p = egui::pos2(rect.left() + sx, rect.top() + sy);
                pts[i] = Some(p);
                min_x = min_x.min(p.x);
                max_x = max_x.max(p.x);
                min_y = min_y.min(p.y);
                max_y = max_y.max(p.y);
            }
        }
        let center_2d = project_world_to_screen(
            &self.session.camera,
            [cx as f32, cy as f32, cz as f32],
            w,
            h,
        )
        .map(|(sx, sy, _)| egui::pos2(rect.left() + sx, rect.top() + sy));

        if !min_x.is_finite() || !max_x.is_finite() {
            return false;
        }
        let edges: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];

        let point_near_segment = |p: egui::Pos2, a: egui::Pos2, b: egui::Pos2| -> f32 {
            let ab = b - a;
            let len2 = ab.length_sq().max(1e-4);
            let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
            let proj = a + ab * t;
            p.distance(proj)
        };

        let hover_pos = ui.ctx().pointer_hover_pos();
        let mut hovered_box = false;
        if let Some(hp) = hover_pos {
            if let Some(c2) = center_2d
                && hp.distance(c2) <= 18.0
            {
                hovered_box = true;
            }
            for &(i, j) in &edges {
                if let (Some(a), Some(b)) = (pts[i], pts[j])
                    && point_near_segment(hp, a, b) <= 8.0
                {
                    hovered_box = true;
                    break;
                }
            }
        }

        // Translucent box fill across projected bounding area so the selection region stands out clearly
        let proj_rect = egui::Rect::from_min_max(
            egui::pos2(min_x.max(rect.left()), min_y.max(rect.top())),
            egui::pos2(max_x.min(rect.right()), max_y.min(rect.bottom())),
        );
        let fill_col = if hovered_box {
            egui::Color32::from_rgba_unmultiplied(251, 191, 36, 28)
        } else {
            egui::Color32::from_rgba_unmultiplied(34, 211, 238, 16)
        };
        painter.rect_filled(proj_rect, 4.0, fill_col);

        let halo_col = if hovered_box {
            egui::Color32::from_rgba_unmultiplied(251, 191, 36, 95)
        } else {
            egui::Color32::from_rgba_unmultiplied(6, 182, 212, 85)
        };
        let wire_col = if hovered_box {
            egui::Color32::from_rgb(253, 224, 71)
        } else {
            egui::Color32::from_rgb(34, 211, 238)
        };
        for &(i, j) in &edges {
            if let (Some(a), Some(b)) = (pts[i], pts[j]) {
                painter.line_segment([a, b], egui::Stroke::new(4.5_f32, halo_col));
                painter.line_segment([a, b], egui::Stroke::new(2.0_f32, wire_col));
            }
        }
        for p in pts.into_iter().flatten() {
            painter.circle_filled(p, 4.0, wire_col);
        }
        if let Some(c2) = center_2d {
            painter.circle_stroke(c2, 7.0, egui::Stroke::new(2.0_f32, wire_col));
            painter.line_segment(
                [egui::pos2(c2.x - 10.0, c2.y), egui::pos2(c2.x + 10.0, c2.y)],
                egui::Stroke::new(1.5_f32, wire_col),
            );
            painter.line_segment(
                [egui::pos2(c2.x, c2.y - 10.0), egui::pos2(c2.x, c2.y + 10.0)],
                egui::Stroke::new(1.5_f32, wire_col),
            );
        }

        // Clickable on-canvas floating action pill anchored right above the 3D GridBox
        let pill_txt = format!(
            "📦 Caja Docking ({:.0}×{:.0}×{:.0} Å) · Clic para abrir DockCraft",
            gb.size[0], gb.size[1], gb.size[2]
        );
        let galley = painter.layout_no_wrap(
            pill_txt,
            egui::FontId::proportional(12.0),
            egui::Color32::WHITE,
        );
        let pill_size = galley.size() + egui::vec2(18.0, 10.0);
        let pill_x = ((min_x + max_x) * 0.5 - pill_size.x * 0.5).clamp(
            rect.left() + 8.0,
            (rect.right() - pill_size.x - 8.0).max(rect.left() + 8.0),
        );
        let pill_y = (min_y - pill_size.y - 8.0).clamp(
            rect.top() + 8.0,
            (rect.bottom() - pill_size.y - 8.0).max(rect.top() + 8.0),
        );
        let pill_rect = egui::Rect::from_min_size(egui::pos2(pill_x, pill_y), pill_size);
        let pill_hovered = hover_pos.is_some_and(|hp| pill_rect.contains(hp));
        let pill_bg = if pill_hovered || hovered_box {
            egui::Color32::from_rgba_unmultiplied(180, 83, 9, 238)
        } else {
            egui::Color32::from_rgba_unmultiplied(14, 116, 144, 228)
        };
        painter.rect_filled(pill_rect, 7.0, pill_bg);
        painter.rect_stroke(
            pill_rect,
            7.0,
            egui::Stroke::new(1.4_f32, wire_col),
            egui::StrokeKind::Inside,
        );
        painter.galley(
            pill_rect.min + egui::vec2(9.0, 5.0),
            galley,
            egui::Color32::WHITE,
        );

        if pill_hovered || (self.click_box_opens_dockcraft && hovered_box) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        if let Some(cp) = clicked_pos {
            if pill_rect.contains(cp) {
                return true;
            }
            if self.click_box_opens_dockcraft {
                if let Some(c2) = center_2d
                    && cp.distance(c2) <= 20.0
                {
                    return true;
                }
                for &(i, j) in &edges {
                    if let (Some(a), Some(b)) = (pts[i], pts[j])
                        && point_near_segment(cp, a, b) <= 9.0
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn run_tutorial_action(&mut self, track_idx: usize, step_idx: usize, action: TutorialAction) {
        match action {
            TutorialAction::RunDsl(cmds) => {
                for c in cmds {
                    self.run_dsl(c);
                }
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Paso ejecutado en el visor 3D. Observa el resultado y pulsa 'Siguiente paso'."
                        .to_string(),
                );
            }
            TutorialAction::OpenMiniApp { app, dsl } => {
                self.workspace.open(app);
                for c in dsl {
                    self.run_dsl(c);
                }
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    format!(
                        "Abierta la mini-app '{}' (puedes arrastrarla y estirarla libremente).",
                        mini_app_meta(app).short_label
                    ),
                );
            }
            TutorialAction::ShowDockingBoxAndPockets => {
                self.workspace.open(MiniAppId::DockingPockets);
                self.run_dsl("pockets 6");
                self.ensure_grid_box_visible();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Bolsillos detectados y Caja de Selección 3D visible en el visor. Haz clic sobre la caja para abrir DockCraft.".to_string(),
                );
            }
            TutorialAction::RunDemoOligoDesign => {
                self.workspace.open(MiniAppId::RnaStudio);
                self.workspace
                    .set_sub_tab(MiniAppId::RnaStudio, CompoundSubTab::Secondary);
                if let Ok(rep) = design_oligos_from_mrna(
                    &self.oligo_target_name,
                    &self.oligo_mrna_seq,
                    self.oligo_modality,
                    &[],
                    &self.oligo_organ,
                    8,
                ) {
                    self.oligo_report = Some(rep);
                }
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Diseñados los top candidatos siRNA sobre el mRNA de MYC dentro de RNA Studio."
                        .to_string(),
                );
            }
            TutorialAction::LaunchDockCraftWithBox => {
                self.ensure_grid_box_visible();
                self.open_dockcraft_gui_with_box();
                self.tutorial_state.mark_completed(
                    track_idx,
                    step_idx,
                    "Lanzada la ventana de DockCraft con el receptor activo y la Caja 3D sincronizados.".to_string(),
                );
            }
        }
    }

    fn ui_tutorials_miniapp(&mut self, ui: &mut egui::Ui) {
        let tracks = built_in_tutorials();
        if tracks.is_empty() {
            return;
        }
        if self.tutorial_state.active_track_idx >= tracks.len() {
            self.tutorial_state.active_track_idx = 0;
        }
        let t_idx = self.tutorial_state.active_track_idx;

        ui.strong("Elige un tutorial interactivo:");
        ui.horizontal_wrapped(|ui| {
            for (idx, tr) in tracks.iter().enumerate() {
                let done = self.tutorial_state.completed_in_track(idx, tr.steps.len());
                let lbl = format!("{} ({}/{})", tr.title, done, tr.steps.len());
                if ui
                    .selectable_label(idx == t_idx, lbl)
                    .on_hover_text(format!("Tutorial [{}]: {}", tr.id, tr.summary))
                    .clicked()
                {
                    self.tutorial_state.active_track_idx = idx;
                    self.tutorial_state.active_step_idx = 0;
                }
            }
        });

        let track = &tracks[self.tutorial_state.active_track_idx];
        let total_steps = track.steps.len();
        if self.tutorial_state.active_step_idx >= total_steps {
            self.tutorial_state.active_step_idx = 0;
        }
        let s_idx = self.tutorial_state.active_step_idx;
        let done_count = self
            .tutorial_state
            .completed_in_track(self.tutorial_state.active_track_idx, total_steps);
        let progress = (done_count as f32) / (total_steps.max(1) as f32);

        ui.separator();
        ui.horizontal(|ui| {
            ui.strong(track.title);
            ui.small(format!("(~{} min)", track.duration_min));
        });
        ui.small(track.summary);
        ui.add(
            egui::ProgressBar::new(progress)
                .text(format!("Progreso: {done_count} / {total_steps} pasos")),
        );

        ui.add_space(6.0);
        // Step pills
        ui.horizontal_wrapped(|ui| {
            for (idx, st) in track.steps.iter().enumerate() {
                let is_done = self
                    .tutorial_state
                    .completed_steps
                    .contains(&(self.tutorial_state.active_track_idx, idx));
                let tag = if is_done { "✓" } else { "•" };
                if ui
                    .selectable_label(
                        idx == s_idx,
                        format!("{tag} Paso {}: {}", idx + 1, st.title),
                    )
                    .clicked()
                {
                    self.tutorial_state.active_step_idx = idx;
                }
            }
        });

        let step = track.steps[s_idx].clone();
        ui.add_space(6.0);
        egui::Frame::group(ui.style())
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.heading(format!(
                    "Paso {} de {}: {}",
                    s_idx + 1,
                    total_steps,
                    step.title
                ));
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Objetivo:").strong());
                ui.label(step.objective);
                ui.add_space(4.0);
                ui.label(egui::RichText::new("Qué observar en pantalla:").strong());
                ui.label(step.what_to_look_at);
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let run_btn = egui::Button::new(
                        egui::RichText::new(step.action_label)
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(egui::Color32::from_rgb(4, 120, 87));
                    if ui.add(run_btn).clicked() {
                        self.run_tutorial_action(
                            self.tutorial_state.active_track_idx,
                            s_idx,
                            step.action.clone(),
                        );
                    }
                    if let Some(app_id) = step.related_app
                        && ui
                            .button(format!("Abrir {}", mini_app_meta(app_id).short_label))
                            .clicked()
                    {
                        self.workspace.open(app_id);
                    }
                });
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(s_idx > 0, egui::Button::new("← Paso anterior"))
                .clicked()
            {
                self.tutorial_state.active_step_idx = s_idx.saturating_sub(1);
            }
            if ui
                .add_enabled(
                    s_idx + 1 < total_steps,
                    egui::Button::new("Siguiente paso →"),
                )
                .clicked()
            {
                self.tutorial_state.active_step_idx = (s_idx + 1).min(total_steps - 1);
            }
        });
        ui.add_space(4.0);
        ui.colored_label(
            egui::Color32::from_rgb(52, 211, 153),
            &self.tutorial_state.last_feedback,
        );
    }

    fn ui_oligo_designer_section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Diseñador siRNA / ASO Gapmer desde mRNA (Dianas 'Undruggable')");
        ui.small("Hace tiling automático del mRNA aplicando reglas Reynolds/Ui-Tei, accesibilidad Zuker MFE local y genera receta química lista para síntesis.");
        ui.horizontal_wrapped(|ui| {
            ui.label("Diana:");
            ui.add(egui::TextEdit::singleline(&mut self.oligo_target_name).desired_width(130.0));
            ui.label("Modalidad:");
            ui.selectable_value(
                &mut self.oligo_modality,
                OligoModality::SiRna,
                "siRNA (21 nt)",
            );
            ui.selectable_value(
                &mut self.oligo_modality,
                OligoModality::AsoGapmer,
                "ASO Gapmer (20 nt)",
            );
            ui.label("Órgano:");
            for org in ["liver", "brain", "systemic"] {
                if ui.selectable_label(self.oligo_organ == org, org).clicked() {
                    self.oligo_organ = org.to_string();
                }
            }
        });
        ui.add(
            egui::TextEdit::multiline(&mut self.oligo_mrna_seq)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );
        if ui
            .button(egui::RichText::new("▶ Diseñar candidatos siRNA / ASO ahora").strong())
            .clicked()
        {
            match design_oligos_from_mrna(
                &self.oligo_target_name,
                &self.oligo_mrna_seq,
                self.oligo_modality,
                &[],
                &self.oligo_organ,
                8,
            ) {
                Ok(rep) => {
                    self.status_line = format!(
                        "Diseñados {} candidatos ({}) para {}",
                        rep.candidates.len(),
                        rep.modality.label(),
                        rep.target_name
                    );
                    self.oligo_report = Some(rep);
                }
                Err(e) => {
                    self.status_line = format!("Error en design-oligo: {e}");
                }
            }
        }
        if let Some(ref rep) = self.oligo_report {
            ui.separator();
            ui.strong(format!(
                "{} — {} ventanas evaluadas · Top {} candidatos:",
                rep.modality.label(),
                rep.windows_evaluated,
                rep.candidates.len()
            ));
            for c in &rep.candidates {
                egui::Frame::group(ui.style())
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(format!(
                                "#{} · Score {:.1} · nt {}–{} · GC {:.1}% · Open {:.0}% · MFE {:.1}",
                                c.rank,
                                c.design_score,
                                c.mrna_start_1based,
                                c.mrna_end_1based,
                                c.gc_percent,
                                c.target_local_unpaired_pct,
                                c.guide_self_mfe_kcal_mol
                            ));
                        });
                        ui.monospace(format!("Antisentido 5'→3': {}", c.antisense_guide_5to3));
                        ui.small(format!("Química síntesis: {}", c.chemical_modification_pattern));
                        ui.small(format!("Entrega: {}", c.delivery_recommendation));
                    });
            }
        }
    }

    fn render_floating_mini_apps(&mut self, ctx: &egui::Context) {
        let open_list: Vec<MiniAppId> = self.workspace.open_apps.iter().copied().collect();
        let screen = ctx.content_rect();

        for id in open_list {
            let meta = mini_app_meta(id);
            let mut is_open = true;
            let is_expanded = self.workspace.expanded_apps.contains(&id);
            let mut toggle_expand = false;

            let default_x = (screen.left() + meta.default_offset[0]).clamp(
                screen.left() + 24.0,
                (screen.right() - 420.0).max(screen.left() + 24.0),
            );
            let default_y = (screen.top() + meta.default_offset[1]).clamp(
                screen.top() + 72.0,
                (screen.bottom() - 340.0).max(screen.top() + 72.0),
            );
            let mut win = egui::Window::new(meta.window_title)
                .id(egui::Id::unique(("miniapp_win", id)))
                .open(&mut is_open)
                .movable(true)
                .resizable(true)
                .collapsible(true)
                .min_size(egui::vec2(380.0, 320.0))
                .default_pos(egui::pos2(default_x, default_y))
                .default_size(egui::vec2(meta.default_size[0], meta.default_size[1]));

            if is_expanded {
                win = win.fixed_size(egui::vec2(
                    (screen.width() * 0.84).max(640.0),
                    (screen.height() * 0.80).max(520.0),
                ));
            }

            win.show(ctx, |ui| {
                if render_mini_app_header(ui, meta, is_expanded) {
                    toggle_expand = true;
                }
                egui::ScrollArea::vertical()
                    .id_salt(("miniapp_scroll", id))
                    .show(ui, |ui| match id {
                        MiniAppId::Tutorials => self.ui_tutorials_miniapp(ui),
                        MiniAppId::DockingPockets => self.ui_viewdockx_module(ui),
                        MiniAppId::BiologicsAbAdc => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Anticuerpos / VHH",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "ADC / Conjugados & PK",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_adc_pk_module(ui),
                                _ => self.ui_antibody_module(ui),
                            }
                        }
                        MiniAppId::RnaStudio => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Plegado 2D ncRNA / mRNA / LNP",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "Diseñador siRNA / ASO desde mRNA",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_oligo_designer_section(ui),
                                _ => self.ui_ncrna_module(ui),
                            }
                        }
                        MiniAppId::ProteinDesignLab => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Mutagénesis y Esculpido 3D",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "ProteinDesign (MPNN / GeneCraft)",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Tertiary,
                                    "De Novo (RFdiffusion) & PPI Dock",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_protein_design_module(ui),
                                CompoundSubTab::Tertiary => self.ui_denovo_module(ui),
                                CompoundSubTab::Primary => self.ui_modeling_module(ui),
                            }
                        }
                        MiniAppId::PhysicsEnzymes => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Enzimas & DMS 20×L ΔΔG",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "Física: ANM · GB/SA · MD",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Tertiary,
                                    "Mapas Cryo-EM (vop)",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_physics_module(ui),
                                CompoundSubTab::Tertiary => self.ui_cryoem_module(ui),
                                CompoundSubTab::Primary => self.ui_enzyme_module(ui),
                            }
                        }
                        MiniAppId::QualityCompare => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Ramachandran (φ/ψ) & Agregación 3D",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "MSA Sincronizado & Mapa PAE 2D",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_msa_pae_module(ui),
                                _ => self.ui_rama_agg_module(ui),
                            }
                        }
                        MiniAppId::MeasuresMedia => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Medidas 3D y Etiquetas",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "Morph y Películas GIF/MP4",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Tertiary,
                                    "Simetría y Glicanos SNFG",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_movie_morph_module(ui),
                                CompoundSubTab::Tertiary => self.ui_sym_glycans_module(ui),
                                CompoundSubTab::Primary => self.ui_measure_module(ui),
                            }
                        }
                        MiniAppId::SuiteEvidence => {
                            let mut sub = self.workspace.sub_tab(id);
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Primary,
                                    "Craft Link, Suite y Plugins",
                                );
                                ui.selectable_value(
                                    &mut sub,
                                    CompoundSubTab::Secondary,
                                    "Registro de Evidencia",
                                );
                            });
                            self.workspace.set_sub_tab(id, sub);
                            ui.separator();
                            match sub {
                                CompoundSubTab::Secondary => self.ui_evidence_panel(ui),
                                _ => self.ui_suite_plugins_module(ui),
                            }
                        }
                    });
            });

            if !is_open {
                self.workspace.open_apps.remove(&id);
                self.workspace.expanded_apps.remove(&id);
            } else if toggle_expand {
                self.workspace.toggle_expand(id);
            }
        }
    }

    fn ui_viewdockx_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Caja de Selección 3D (GridBox) · Puente Directo a DockCraft");
        ui.small("Muestra la caja 3D en el visor, ajústala sobre un bolsillo o selección y haz clic en la propia caja 3D (o en el botón) para abrir la ventana de DockCraft con el receptor y la caja sincronizados.");
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let open_dc_btn = egui::Button::new(
                egui::RichText::new("🚀 Abrir ventana de DockCraft (con esta Caja 3D)")
                    .strong()
                    .color(egui::Color32::WHITE),
            )
            .fill(egui::Color32::from_rgb(14, 116, 144));
            if ui.add(open_dc_btn).clicked() {
                self.open_dockcraft_gui_with_box();
            }
            if ui.button("📦 Mostrar / Ajustar Caja 3D").clicked() {
                self.ensure_grid_box_visible();
            }
            if ui.button("🎯 Ajustar a Selección").clicked() {
                self.show_gridbox_3d = true;
                self.run_dsl("gridbox from_selection 5.0");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.show_gridbox_3d, "Mostrar Caja 3D en visor");
            ui.checkbox(
                &mut self.click_box_opens_dockcraft,
                "Clic directo en Caja 3D abre DockCraft",
            );
        });

        // Live editable GridBox X/Y/Z sliders always visible whenever a GridBox is active
        let mut box_changed = false;
        if let Some(ref mut gb) = self.session.render_opts.grid_box {
            egui::Frame::group(ui.style())
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.strong("Ajuste fino de la Caja de Docking (Å):");
                    for (ax, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(format!("Centro {lbl}:"));
                            box_changed |= ui
                                .add(egui::DragValue::new(&mut gb.center[ax]).speed(0.25))
                                .changed();
                            ui.label(format!("Tamaño {lbl}:"));
                            box_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut gb.size[ax])
                                        .speed(0.25)
                                        .range(10.0..=64.0),
                                )
                                .changed();
                        });
                    }
                });
        }
        if box_changed {
            if let Some(ref mut vd) = self.session.viewdock {
                vd.editable_grid_box = self.session.render_opts.grid_box;
                vd.show_grid_box = true;
            }
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Docking rápido (ligando opcional):");
            ui.add(
                egui::TextEdit::singleline(&mut self.dock_ligand_input)
                    .desired_width(200.0)
                    .hint_text("vacío = abrir DockCraft GUI"),
            );
            if ui.small_button("⚡ Ejecutar").clicked() {
                self.dock_here_in_dockcraft();
            }
        });

        ui.separator();
        ui.strong("Detector de Bolsillos 3D (14 rayos · Druggability)");
        ui.horizontal(|ui| {
            if ui.button("🔍 Detectar Bolsillos 3D").clicked() {
                self.run_dsl("pockets 6");
                self.ensure_grid_box_visible();
            }
            if !self.session.binding_pockets.is_empty()
                && ui.small_button("Ocultar Bolsillos").clicked()
            {
                self.run_dsl("pockets off");
            }
        });
        if !self.session.binding_pockets.is_empty() {
            let mut pick_pocket: Option<usize> = None;
            let mut send_pocket_to_dock: Option<usize> = None;
            for p in &self.session.binding_pockets {
                let is_sel = self.session.selected_pocket_id == Some(p.pocket_id);
                ui.horizontal(|ui| {
                    let lbl = format!(
                        "Bolsillo #{}: Drug {:.2} · {:.0} Å³ · Enc {:.0}%",
                        p.pocket_id,
                        p.druggability_score,
                        p.volume_a3,
                        p.enclosure * 100.0
                    );
                    if ui.selectable_label(is_sel, lbl).clicked() {
                        pick_pocket = Some(p.pocket_id);
                    }
                    if ui
                        .small_button("📦 Caja + DockCraft")
                        .on_hover_text(
                            "Ajusta la Caja 3D a este bolsillo y abre la ventana de DockCraft",
                        )
                        .clicked()
                    {
                        send_pocket_to_dock = Some(p.pocket_id);
                    }
                });
            }
            if let Some(pid) = pick_pocket {
                self.show_gridbox_3d = true;
                self.run_dsl(&format!("pocket_box {pid}"));
            }
            if let Some(pid) = send_pocket_to_dock {
                self.show_gridbox_3d = true;
                self.run_dsl(&format!("pocket_box {pid}"));
                self.open_dockcraft_gui_with_box();
            }
        }

        let mut dirty = false;
        let mut select_pose: Option<usize> = None;
        let mut cycle_tag: Option<usize> = None;

        if let Some(ref mut vd) = self.session.viewdock {
            ui.separator();
            ui.strong(format!(
                "{} — {} pose(s) (↑/↓ keys scrub poses)",
                vd.bundle.title,
                vd.bundle.poses.len()
            ));
            ui.horizontal_wrapped(|ui| {
                dirty |= ui
                    .checkbox(&mut vd.show_hyde_coronas, "HYDE Coronas")
                    .changed();
                dirty |= ui
                    .checkbox(&mut vd.show_torsion_lights, "Torsion Lights")
                    .changed();
                dirty |= ui
                    .checkbox(&mut vd.show_interactions, "Interactions")
                    .changed();
                dirty |= ui
                    .checkbox(&mut vd.show_pharmacophores, "Pharmacophores")
                    .changed();
                dirty |= ui
                    .checkbox(&mut vd.show_dmif_hotspots, "ΔMIF Selectivity")
                    .changed();
                dirty |= ui
                    .checkbox(&mut vd.show_bridging_waters, "Bridging Waters")
                    .changed();
                dirty |= ui.checkbox(&mut vd.show_grid_box, "3D GridBox").changed();
            });

            if let Some(ref mut gb) = vd.editable_grid_box {
                egui::CollapsingHeader::new("Editable 3D GridBox (Synced → DockCraft)")
                    .default_open(false)
                    .show(ui, |ui| {
                        for (ax, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!("C{lbl}"));
                                dirty |= ui
                                    .add(egui::DragValue::new(&mut gb.center[ax]).speed(0.25))
                                    .changed();
                                ui.label(format!("S{lbl}"));
                                dirty |= ui
                                    .add(
                                        egui::DragValue::new(&mut gb.size[ax])
                                            .speed(0.25)
                                            .range(10.0..=64.0),
                                    )
                                    .changed();
                            });
                        }
                    });
            }

            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("viewdock_poses_scroll")
                .max_height(260.0)
                .show(ui, |ui| {
                    for (idx, p) in vd.bundle.poses.iter().enumerate() {
                        let is_sel = idx == vd.active_pose_idx;
                        let tag = vd
                            .pose_tags
                            .get(idx)
                            .copied()
                            .unwrap_or(PoseStatusTag::Unreviewed);
                        ui.horizontal(|ui| {
                            if ui.small_button(tag.short_label()).clicked() {
                                cycle_tag = Some(idx);
                            }
                            let hyde_s = p
                                .hyde_kcal
                                .map_or_else(|| "—".to_string(), |v| format!("{v:.2}"));
                            let pb_s = match p.posebusters_valid {
                                Some(true) => "PB✓",
                                Some(false) => "PB!",
                                None => "",
                            };
                            let lbl = format!(
                                "#{} {} | V:{:.2} H:{} {}",
                                p.pose_id, p.name, p.vina_kcal, hyde_s, pb_s
                            );
                            if ui.selectable_label(is_sel, lbl).clicked() {
                                select_pose = Some(idx);
                            }
                        });
                    }
                });

            if let Some(active) = vd.bundle.poses.get(vd.active_pose_idx) {
                ui.separator();
                ui.strong(format!("Active Pose: {}", active.name));
                if let Some(ki) = active.estimated_ki_nm {
                    ui.small(format!(
                        "Vina {:.2} | HYDE {:?} | Est. Ki {:.1} nM | LE {:.3}",
                        active.vina_kcal,
                        active.hyde_kcal,
                        ki,
                        active.ligand_efficiency.unwrap_or(0.0)
                    ));
                }
                if let Some(tc) = active.torsion_counts {
                    ui.small(format!(
                        "Torsion Lights: {} Green · {} Yellow · {} Red | Interactions: {}",
                        tc[0],
                        tc[1],
                        tc[2],
                        active.interaction_lines.len()
                    ));
                }
                if let Some(ref pbs) = active.posebusters_summary {
                    ui.small(format!("PoseBusters: {pbs}"));
                }
            }
        } else {
            ui.separator();
            ui.small(
                "No ViewDockX bundle loaded yet.\n\
                 • From DockCraft GUI: click 'BiomolCraft' to stream poses, HYDE coronas, torsion lights, pharmacophores & ΔMIF live over Craft Link v1.\n\
                 • From CLI: `dockcraft-cli dock ... --out-dock-bundle out.json` then `load_dock out.json`.\n\
                 • Or select pocket residues here and click 'Box ← BiomolCraft' inside DockCraft!",
            );
            if let Some(ref mut gb) = self.session.render_opts.grid_box {
                ui.separator();
                ui.strong("Custom 3D GridBox (Active → DockCraft)");
                for (ax, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("C{lbl}"));
                        dirty |= ui
                            .add(egui::DragValue::new(&mut gb.center[ax]).speed(0.25))
                            .changed();
                        ui.label(format!("S{lbl}"));
                        dirty |= ui
                            .add(
                                egui::DragValue::new(&mut gb.size[ax])
                                    .speed(0.25)
                                    .range(10.0..=64.0),
                            )
                            .changed();
                    });
                }
            } else if ui
                .button("+ Create Default GridBox at Camera Target")
                .clicked()
            {
                let t = self.session.camera.target;
                self.session.render_opts.grid_box = Some(GridBox3D {
                    center: [f64::from(t[0]), f64::from(t[1]), f64::from(t[2])],
                    size: [20.0, 20.0, 20.0],
                    spacing: 0.375,
                });
                dirty = true;
            }
        }

        if let Some(idx) = cycle_tag
            && let Some(ref mut vd) = self.session.viewdock
            && let Some(tag) = vd.pose_tags.get_mut(idx)
        {
            *tag = tag.cycle();
        }
        if let Some(idx) = select_pose {
            let _ = self.session.select_dock_pose(idx);
            dirty = true;
        }
        if dirty {
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
    }

    fn ui_modeling_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Interactive 3D Mutagenesis & MM Sculpting");
        ui.horizontal(|ui| {
            ui.label("Chain:");
            ui.add(egui::TextEdit::singleline(&mut self.mut_chain).desired_width(36.0));
            ui.label("Res:");
            ui.add(egui::DragValue::new(&mut self.mut_res_seq));
        });
        ui.horizontal(|ui| {
            ui.label("Mutate to:");
            egui::ComboBox::from_id_salt("mut_aa_cb")
                .selected_text(self.mut_target_aa.to_string())
                .show_ui(ui, |ui| {
                    for aa in "ACDEFGHIKLMNPQRSTVWY".chars() {
                        ui.selectable_value(&mut self.mut_target_aa, aa, aa.to_string());
                    }
                });
            ui.label("Rotamer:");
            ui.add(egui::DragValue::new(&mut self.mut_rotamer).range(0..=6));
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("Apply Mutation (Auto Repack)").clicked() {
                let cmd = format!(
                    "mutate {}:{} {}",
                    self.mut_chain, self.mut_res_seq, self.mut_target_aa
                );
                self.run_dsl(&cmd);
            }
            if ui.button("Use Selected Rotamer").clicked() {
                let cmd = format!(
                    "mutate {}:{} {} {}",
                    self.mut_chain, self.mut_res_seq, self.mut_target_aa, self.mut_rotamer
                );
                self.run_dsl(&cmd);
            }
            if ui.button("List Dunbrack Rotamers (χ1/χ2)").clicked() {
                let cmd = format!(
                    "rotamers {}:{} {}",
                    self.mut_chain, self.mut_res_seq, self.mut_target_aa
                );
                self.run_dsl(&cmd);
            }
            if ui.button("Clone WT Copy").clicked() {
                self.run_dsl("clone wildtype");
            }
        });
        let mut click_rotamer: Option<(char, i32, char, usize)> = None;
        if let Some(ref rt) = self.session.rotamer_table {
            ui.separator();
            ui.strong(format!(
                "Dunbrack Rotamers {}{}{} ({}, {} rot — click to apply):",
                rt.wild_type,
                rt.res_seq,
                rt.mutant,
                rt.backbone_bin.label(),
                rt.candidates.len()
            ));
            for c in &rt.candidates {
                let c2 = c
                    .chi2_deg
                    .map_or_else(|| "—".to_string(), |v| format!("{v:.0}°"));
                let star = if c.rotamer_index == rt.best_rotamer_index {
                    "★ "
                } else {
                    ""
                };
                let lbl = format!(
                    "{star}#{} ({:.0}%) χ1={:.0}° χ2={c2} | Lig:{} Prot:{} (ov {:.2}Å)",
                    c.rotamer_index + 1,
                    c.probability_pct,
                    c.chi1_deg,
                    c.clashes_ligand,
                    c.clashes_protein,
                    c.max_overlap_a
                );
                if ui.small_button(lbl).clicked() {
                    click_rotamer = Some((rt.chain, rt.res_seq, rt.mutant, c.rotamer_index));
                }
            }
        }
        if let Some((ch, rseq, aa, idx)) = click_rotamer {
            self.mut_rotamer = idx;
            self.run_dsl(&format!("mutate {ch}:{rseq} {aa} {idx}"));
        }
        ui.horizontal(|ui| {
            if ui.button("Minimize Local MM (80 steps)").clicked() {
                self.run_dsl("minimize 80");
            }
            if ui.button("AddH (pH 7.4)").clicked() {
                self.run_dsl("addh 7.4");
            }
            if ui.button("Undo").clicked() {
                self.run_dsl("undo");
            }
            if ui.button("Redo").clicked() {
                self.run_dsl("redo");
            }
        });

        ui.separator();
        ui.strong("3D RNA/DNA Mutagenesis (swapna)");
        ui.horizontal(|ui| {
            ui.label(format!("Target {}:{}:", self.mut_chain, self.mut_res_seq));
            for b in ['A', 'U', 'G', 'C', 'T'] {
                ui.selectable_value(&mut self.swapna_base, b, b.to_string());
            }
            if ui.small_button("Apply swapna").clicked() {
                let cmd = format!(
                    "swapna {}:{} {}",
                    self.mut_chain, self.mut_res_seq, self.swapna_base
                );
                self.run_dsl(&cmd);
            }
        });

        ui.separator();
        ui.strong("Bond Torsion Rotation (bond_rot) & Tug Sculpting");
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.bond_rot_atom_a).desired_width(82.0));
            ui.label("—");
            ui.add(egui::TextEdit::singleline(&mut self.bond_rot_atom_b).desired_width(82.0));
            ui.add(
                egui::DragValue::new(&mut self.bond_rot_deg)
                    .range(-180.0..=180.0)
                    .suffix("°"),
            );
            if ui.small_button("Rotate").clicked() {
                let cmd = format!(
                    "bond_rot {} {} {:.1}",
                    self.bond_rot_atom_a, self.bond_rot_atom_b, self.bond_rot_deg
                );
                self.run_dsl(&cmd);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Tug:");
            ui.add(egui::TextEdit::singleline(&mut self.tug_atom_spec).desired_width(82.0));
            for (k, lbl) in ["dX", "dY", "dZ"].iter().enumerate() {
                ui.add(
                    egui::DragValue::new(&mut self.tug_shift[k])
                        .speed(0.1)
                        .range(-5.0..=5.0)
                        .prefix(*lbl),
                );
            }
            if ui.small_button("Pull").clicked() {
                let cmd = format!(
                    "tug {} {:.2} {:.2} {:.2}",
                    self.tug_atom_spec, self.tug_shift[0], self.tug_shift[1], self.tug_shift[2]
                );
                self.run_dsl(&cmd);
            }
        });
        ui.horizontal(|ui| {
            let is_sculpt = self.pick_mode == PickMode::SculptDrag;
            if ui
                .selectable_label(is_sculpt, "Mouse Drag-to-Sculpt (or hold Shift+Drag)")
                .clicked()
            {
                self.pick_mode = if is_sculpt {
                    PickMode::Inspect
                } else {
                    PickMode::SculptDrag
                };
            }
        });
        ui.small(&self.sculpt_last_feedback);

        ui.separator();
        ui.strong("3D Structure Builder (Peptide Helix/Sheet · A-RNA Duplex)");
        ui.horizontal(|ui| {
            for k in ["helix", "sheet", "extended", "rna"] {
                ui.selectable_value(&mut self.build_kind, k.to_string(), k);
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.build_seq)
                    .desired_width(210.0)
                    .hint_text("AA or RNA sequence..."),
            );
            if ui.small_button("Build 3D").clicked() {
                let cmd = format!("build {} {}", self.build_kind, self.build_seq);
                self.run_dsl(&cmd);
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Altlocs Audit").clicked() {
                self.run_dsl("altlocs");
            }
            if ui.small_button("Combine Visible Models").clicked() {
                self.run_dsl("combine");
            }
            if ui.small_button("Delete Waters").clicked() {
                self.run_dsl("delete water");
            }
        });
    }

    fn ui_physics_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Hybrid Biomolecular Physics (ANM · GB/SA · MD)");
        ui.horizontal(|ui| {
            ui.label("ANM Mode:");
            ui.add(egui::DragValue::new(&mut self.anm_mode_sel).range(1..=6));
            ui.label("Amp (Å):");
            ui.add(
                egui::DragValue::new(&mut self.anm_amp_a)
                    .range(0.5..=6.0)
                    .speed(0.2),
            );
        });
        ui.horizontal(|ui| {
            if ui.button("Compute & Animate ANM Mode").clicked() {
                let cmd = format!("anm {} {:.1}", self.anm_mode_sel, self.anm_amp_a);
                self.run_dsl(&cmd);
                self.playing_trajectory = true;
            }
            if ui.button("GB/SA + Dipole + ΔG_bind").clicked() {
                self.run_dsl("gbsa");
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Run Pure-Rust Langevin MD (120 steps)").clicked() {
                self.run_dsl("md 120");
                self.playing_trajectory = true;
            }
        });
        ui.separator();
        ui.strong("GROMACS `.xtc` & CHARMM/OpenMM `.dcd` Trajectory Loader");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.xtc_path_input)
                    .desired_width(205.0)
                    .hint_text("/path/to/traj.xtc or traj.dcd"),
            );
            if ui.small_button("Load Traj").clicked() {
                let p = self.xtc_path_input.trim().to_string();
                if !p.is_empty() {
                    let verb = if p.to_ascii_lowercase().ends_with(".xtc") {
                        "load_xtc"
                    } else {
                        "load_dcd"
                    };
                    self.run_dsl(&format!("{verb} {p}"));
                    self.playing_trajectory = true;
                }
            }
        });
        ui.separator();
        ui.strong(format!(
            "Tier-2 OpenMM GPU Runtime: {} ({})",
            if self.openmm_status.available {
                self.openmm_status
                    .openmm_version
                    .as_deref()
                    .unwrap_or("Detected")
            } else {
                "Not Installed"
            },
            if self.openmm_status.cuda_ready {
                "CUDA RTX Ready"
            } else {
                "CPU Fallback"
            }
        ));
        ui.small(
            "Run full explicit/GBn2 GPU MD via `biomolcraft-cli md --engine openmm --pdb <file> --platform CUDA` and load the `.dcd` via `load_dcd` or Craft Link.",
        );
        ui.separator();
        ui.strong(
            "MD Trajectory Analytics (Kabsch RMSD · Per-Residue RMSF · Rg · H-Bond Occupancy)",
        );
        ui.horizontal(|ui| {
            if ui.button("Analyze Loaded Trajectory").clicked()
                && let Some(mol) = self.session.active_molecule()
            {
                match analyze_md_trajectory(mol, 3.5) {
                    Ok(rep) => {
                        self.session.last_module_markdown = render_md_analytics_markdown(&rep);
                        self.status_line = format!(
                            "MD Analytics: {} frames | Mean RMSD {:.2} Å | Mean Rg {:.2} Å | Max RMSF {:.2} Å | {} persistent H-bonds",
                            rep.frame_count,
                            rep.mean_rmsd_a,
                            rep.mean_rg_a,
                            rep.max_rmsf_a,
                            rep.hbond_occupancies.len()
                        );
                        self.md_analysis = Some(rep);
                    }
                    Err(e) => self.status_line = e,
                }
            }
            if self.md_analysis.is_some()
                && ui.button("Paint RMSF → 3D B-Factor").clicked()
                && let Some(ref rep) = self.md_analysis.clone()
                && let Some(mol) = self.session.active_molecule_mut()
            {
                apply_rmsf_to_bfactors(mol, rep);
                self.session.render_opts.color_scheme = ColorScheme::CrystallographicBfactor;
                self.session.dirty_geometry = true;
                self.sync_viewport_scene();
                self.status_line = "Painted per-residue RMSF (Å) onto 3D B-factor palette.".to_string();
            }
        });

        let mut jump_frame: Option<usize> = None;
        if let Some(ref rep) = self.md_analysis {
            ui.small(format!(
                "Frames: {} | Mean RMSD: {:.2} Å (Max {:.2} Å) | Rg: {:.2}±{:.2} Å | Mean RMSF: {:.2} Å",
                rep.frame_count,
                rep.mean_rmsd_a,
                rep.max_rmsd_a,
                rep.mean_rg_a,
                rep.std_rg_a,
                rep.mean_rmsf_a
            ));
            let w_plot = ui.available_width().clamp(220.0, 340.0);
            let h_plot = 78.0_f32;
            let (resp, painter) =
                ui.allocate_painter(egui::vec2(w_plot, h_plot), egui::Sense::click());
            let rect = resp.rect;
            painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(15, 23, 42));
            let nf = rep.frame_metrics.len().max(2);
            let max_r = rep.max_rmsd_a.max(0.5) as f32 * 1.15;
            let pts: Vec<egui::Pos2> = rep
                .frame_metrics
                .iter()
                .enumerate()
                .map(|(i, fm)| {
                    let x =
                        rect.left() + 6.0 + (i as f32 / (nf - 1) as f32) * (rect.width() - 12.0);
                    let y = rect.bottom()
                        - 6.0
                        - ((fm.ca_rmsd_a as f32) / max_r) * (rect.height() - 16.0);
                    egui::pos2(x, y)
                })
                .collect();
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(
                    pts,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(56, 189, 248)),
                ));
            }
            painter.text(
                rect.left_top() + egui::vec2(6.0, 3.0),
                egui::Align2::LEFT_TOP,
                format!("RMSD(t) max {:.2} Å (click frame)", rep.max_rmsd_a),
                egui::FontId::monospace(9.5),
                egui::Color32::from_rgb(203, 213, 225),
            );
            if resp.clicked()
                && let Some(pos) = resp.interact_pointer_pos()
                && !rep.frame_metrics.is_empty()
            {
                let frac = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
                let idx =
                    ((frac * (rep.frame_metrics.len().saturating_sub(1)) as f32).round()) as usize;
                jump_frame = Some(idx);
            }

            let (_r2, p2) = ui.allocate_painter(egui::vec2(w_plot, h_plot), egui::Sense::hover());
            let r2 = _r2.rect;
            p2.rect_filled(r2, 4.0, egui::Color32::from_rgb(15, 23, 42));
            let nr = rep.residue_rmsf.len().max(2);
            let max_f = rep.max_rmsf_a.max(0.5) as f32 * 1.15;
            let pts2: Vec<egui::Pos2> = rep
                .residue_rmsf
                .iter()
                .enumerate()
                .map(|(i, rr)| {
                    let x = r2.left() + 6.0 + (i as f32 / (nr - 1) as f32) * (r2.width() - 12.0);
                    let y = r2.bottom() - 6.0 - ((rr.rmsf_a as f32) / max_f) * (r2.height() - 16.0);
                    egui::pos2(x, y)
                })
                .collect();
            if pts2.len() >= 2 {
                p2.add(egui::Shape::line(
                    pts2,
                    egui::Stroke::new(1.8_f32, egui::Color32::from_rgb(45, 212, 191)),
                ));
            }
            p2.text(
                r2.left_top() + egui::vec2(6.0, 3.0),
                egui::Align2::LEFT_TOP,
                format!(
                    "RMSF(res) max {:.2} Å ({} peaks)",
                    rep.max_rmsf_a,
                    rep.flexible_peaks.len()
                ),
                egui::FontId::monospace(9.5),
                egui::Color32::from_rgb(203, 213, 225),
            );
            if !rep.hbond_occupancies.is_empty() {
                ui.small("Top Persistent H-Bonds (% frames):");
                for hb in rep.hbond_occupancies.iter().take(6) {
                    ui.monospace(format!(
                        "{:>5.1}% {} — {} ({:.2}Å){}",
                        hb.occupancy_pct,
                        hb.donor_label,
                        hb.acceptor_label,
                        hb.mean_distance_a,
                        if hb.is_interchain { " [IFACE]" } else { "" }
                    ));
                }
            }
        }
        if let Some(fi) = jump_frame {
            if let Some(mol) = self.session.active_molecule_mut() {
                mol.set_active_frame(fi);
            }
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
            self.status_line = format!("Jumped 3D viewport to trajectory frame {}.", fi + 1);
        }
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_antibody_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Antibodies & VHH Module (IMGT · TAP · Ala-Scan)");
        if ui
            .button("Analyze & Paint CDRs / Ala-Scan Hotspots in 3D")
            .clicked()
            && let Some(mol) = self.session.active_molecule().cloned()
        {
            match run_antibody_module(&mol, None, None) {
                Ok(b) => {
                    self.session.render_opts.residue_highlights = b.visual.residue_highlights;
                    self.session.render_opts.sphere_overlays = b.visual.sphere_overlays;
                    self.session.render_opts.line_overlays = b.visual.line_overlays;
                    self.session.last_module_markdown = b.visual.summary_markdown;
                    self.session.provenance.extend(b.visual.provenance);
                    self.session.dirty_geometry = true;
                    self.sync_viewport_scene();
                }
                Err(e) => self.status_line = e,
            }
        }
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_ncrna_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("ncRNA, mRNA, siRNA & Riboswitch Module");
        ui.horizontal_wrapped(|ui| {
            for p in rna_presets() {
                if ui.small_button(p.id).clicked() {
                    self.rna_name = p.name.to_string();
                    self.rna_seq = p.sequence.to_string();
                    if let Ok(rep) = analyze_ncrna_mrna(p.name, p.class, p.sequence, None) {
                        self.rna_report = Some(rep);
                    }
                }
            }
        });
        ui.add(
            egui::TextEdit::multiline(&mut self.rna_seq)
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .code_editor(),
        );
        ui.horizontal(|ui| {
            if ui.button("Fold 2D (Zuker MFE)").clicked()
                && let Ok(rep) =
                    analyze_ncrna_mrna(&self.rna_name, "ncRNA/mRNA", &self.rna_seq, None)
            {
                self.rna_report = Some(rep);
            }
            if ui.button("Sync Active 3D RNA Chains").clicked()
                && let Some(mol) = self.session.active_molecule().cloned()
                && let Ok((vis, mut reps)) = run_ncrna_module(&mol)
            {
                self.session.render_opts.representation = RepresentationKind::NucleicLadder;
                self.session.render_opts.color_scheme = ColorScheme::Nucleotide;
                self.session.render_opts.residue_highlights = vis.residue_highlights;
                self.session.last_module_markdown = vis.summary_markdown;
                self.rna_report = reps.pop();
                self.session.dirty_geometry = true;
                self.sync_viewport_scene();
            }
        });
        if let Some(ref r) = self.rna_report {
            ui.separator();
            ui.strong(format!(
                "MFE: {:.2} kcal/mol | {} pairs ({:.1}%) | {} hairpins | GC {:.1}% | U {:.1}%",
                r.fold.mfe_kcal_mol,
                r.fold.pairs.len(),
                r.fold.paired_fraction_pct,
                r.fold.hairpin_count,
                r.fold.gc_percent,
                r.fold.uridine_percent
            ));
            ui.label(format!(
                "5'-30nt MFE: {:.2} | G4: {} | TLR7/8: {} | Kozak: {}",
                r.first_30nt_mfe_kcal_mol,
                r.g_quadruplex_motifs.len(),
                r.tlr7_8_motifs_count,
                r.has_kozak_aug
            ));
            ui.monospace(&r.fold.dot_bracket);
            ui.small(&r.m1psi_recommendation);
            ui.small(format!(
                "LNP: {} (N/P={:.1}, RNA {:.2} kDa)",
                r.lnp_spec.molar_ratio_ion_dspc_chol_peg,
                r.lnp_spec.np_charge_ratio,
                r.lnp_spec.rna_mw_kda
            ));
        }
    }

    fn ui_enzyme_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Enzymes, Catalytic Triads & 20×L DMS ΔΔG_fold");
        if ui
            .button("Detect Active Site / Metal Coordination in 3D")
            .clicked()
            && let Some(mol) = self.session.active_molecule().cloned()
        {
            let vis = run_enzyme_module(&mol);
            self.session.render_opts.residue_highlights = vis.residue_highlights;
            self.session.render_opts.sphere_overlays = vis.sphere_overlays;
            self.session.render_opts.line_overlays = vis.line_overlays;
            self.session.last_module_markdown = vis.summary_markdown;
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
        ui.separator();
        ui.strong("Calibrated Fold Stability ΔΔG_fold & 20×L DMS (ΔG_mut − ΔG_wt)");
        ui.horizontal(|ui| {
            ui.label("Chain:");
            ui.add(egui::TextEdit::singleline(&mut self.dms_chain).desired_width(30.0));
            if ui.button("Run 20×L DMS ΔΔG_fold").clicked()
                && let Some(mol) = self.session.active_molecule()
            {
                let ch = self.dms_chain.trim().chars().next().unwrap_or('A');
                match run_dms_scan_rust(mol, ch, None) {
                    Ok(rep) => {
                        self.session.last_module_markdown = render_dms_markdown(&rep);
                        self.status_line = format!(
                            "DMS ΔΔG_fold (Chain {}): {} residues × 19 = {} muts (mean antisym {:.2} kcal/mol).",
                            rep.chain,
                            rep.residues_scanned,
                            rep.total_mutations_evaluated,
                            rep.mean_antisymmetry_residual_kcal
                        );
                        self.dms_report = Some(rep);
                    }
                    Err(e) => self.status_line = e,
                }
            }
        });
        let mut focus_mut: Option<(char, i32, char)> = None;
        if let Some(ref rep) = self.dms_report {
            ui.small(format!(
                "{} | {} muts | Antisym {:.2} kcal/mol",
                rep.backend_used,
                rep.total_mutations_evaluated,
                rep.mean_antisymmetry_residual_kcal
            ));
            let cols = rep.sites.len().clamp(1, 64);
            let w_hm = ui.available_width().clamp(220.0, 340.0);
            let h_hm = 120.0_f32;
            let (resp, painter) = ui.allocate_painter(egui::vec2(w_hm, h_hm), egui::Sense::hover());
            let rect = resp.rect;
            let cw = rect.width() / (cols as f32);
            let ch_px = rect.height() / 20.0;
            for (ci, site) in rep.sites.iter().take(cols).enumerate() {
                for (ri, &aa) in AA20.iter().enumerate() {
                    let v = site.ddg_row_aa20.get(ri).copied().unwrap_or(0.0);
                    let col = if aa == site.wt_aa {
                        egui::Color32::from_rgb(203, 213, 225)
                    } else if v < 0.0 {
                        let t = ((-v / 2.2).clamp(0.0, 1.0)) as f32;
                        egui::Color32::from_rgb(
                            (240.0 - 205.0 * t) as u8,
                            (245.0 - 125.0 * t) as u8,
                            252,
                        )
                    } else {
                        let t = ((v / 3.2).clamp(0.0, 1.0)) as f32;
                        egui::Color32::from_rgb(
                            245,
                            (245.0 - 190.0 * t) as u8,
                            (245.0 - 195.0 * t) as u8,
                        )
                    };
                    let cr = egui::Rect::from_min_size(
                        egui::pos2(
                            rect.left() + (ci as f32) * cw,
                            rect.top() + (ri as f32) * ch_px,
                        ),
                        egui::vec2(cw + 0.4, ch_px + 0.4),
                    );
                    painter.rect_filled(cr, 0.0, col);
                }
            }
            ui.small("Top Stabilizing Mutations (click to inspect in 3D):");
            ui.horizontal_wrapped(|ui| {
                for m in rep.top_stabilizing.iter().take(8) {
                    if ui
                        .small_button(format!(
                            "{} ({:+.2}±{:.1})",
                            m.mutation_label, m.ddg_kcal_mol, m.uncertainty_kcal
                        ))
                        .clicked()
                    {
                        focus_mut = Some((m.chain, m.res_seq, m.mut_aa));
                    }
                }
            });
        }
        if let Some((ch, rs, aa)) = focus_mut {
            self.mut_chain = ch.to_string();
            self.mut_res_seq = rs;
            self.mut_target_aa = aa;
            let msg = self.session.focus_residue_3d(ch, rs);
            self.status_line = format!("{msg} — ready to model {ch}:{rs}→{aa} in Modeling tab.");
            self.sync_viewport_scene();
        }
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_adc_pk_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("ADCs, 3D Conjugation Sites & Biologics PK/TMDD");
        ui.horizontal(|ui| {
            ui.label("Linker:");
            ui.add(egui::TextEdit::singleline(&mut self.adc_linker).desired_width(60.0));
            ui.label("Payload:");
            ui.add(egui::TextEdit::singleline(&mut self.adc_payload).desired_width(60.0));
            ui.label("DAR:");
            ui.add(
                egui::DragValue::new(&mut self.adc_dar)
                    .range(1.0..=10.0)
                    .speed(0.5),
            );
        });
        ui.horizontal(|ui| {
            if ui.button("Map 3D ADC Sites + AdmetCraft").clicked()
                && let Some(mol) = self.session.active_molecule().cloned()
                && let Ok((vis, _)) = run_adc_module(
                    &mol,
                    &self.adc_linker,
                    &self.adc_payload,
                    self.adc_dar,
                    true,
                )
            {
                self.session.render_opts.residue_highlights = vis.residue_highlights;
                self.session.render_opts.sphere_overlays = vis.sphere_overlays;
                self.session.last_module_markdown = vis.summary_markdown;
                self.session.dirty_geometry = true;
                self.sync_viewport_scene();
            }
            if ui.button("Simulate IgG1 PK/TMDD").clicked()
                && let Ok((_, md)) = run_pk_tmdd_module(
                    "Biomol_IgG1",
                    biomol_modules::BiologicsFormat::Igg1Wt,
                    420.0,
                    21.0,
                )
            {
                self.session.last_module_markdown = md;
            }
        });
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_cryoem_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Cryo-EM MRC2014 & OpenDX Volumetric Maps");
        ui.horizontal(|ui| {
            ui.label("MolMap Res (Å):");
            ui.add(
                egui::DragValue::new(&mut self.cryoem_res_a)
                    .range(2.0..=12.0)
                    .speed(0.25),
            );
            ui.label("Contour (σ):");
            ui.add(
                egui::DragValue::new(&mut self.cryoem_sigma)
                    .range(0.5..=5.0)
                    .speed(0.1),
            );
        });
        if ui
            .checkbox(
                &mut self.session.volume_wireframe,
                "Wireframe Isomesh Density",
            )
            .changed()
        {
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
        ui.horizontal(|ui| {
            if ui.button("Synthesize MolMap + Isosurface Mesh").clicked() {
                let cmd = format!("molmap {:.1} {:.1}", self.cryoem_res_a, self.cryoem_sigma);
                self.run_dsl(&cmd);
            }
            if ui.button("Rigid Fit-in-Map (fitmap)").clicked() {
                self.run_dsl("fitmap");
            }
        });
        ui.separator();
        ui.strong("Volumetric Operations (vop & Orthoplanes)");
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("vop Gaussian (1.8 Å)").clicked() {
                self.run_dsl("vop gaussian 1.8");
            }
            if ui.small_button("vop Sharpen").clicked() {
                self.run_dsl("vop sharpen 1.2");
            }
            if ui.small_button("Hide Dust").clicked() {
                self.run_dsl("vop hide_dust 12");
            }
        });
        ui.horizontal(|ui| {
            ui.label("Zone Radius (Å):");
            ui.add(
                egui::DragValue::new(&mut self.vop_zone_rad)
                    .range(2.0..=20.0)
                    .speed(0.5),
            );
            if ui.small_button("Carve Volume Zone").clicked() {
                let r = self.vop_zone_rad;
                self.run_dsl(&format!("vop zone {r:.1}"));
            }
        });
        let mut ortho_dirty = ui
            .checkbox(
                &mut self.session.show_orthoplanes,
                "Show XY / XZ / YZ Orthoplanes",
            )
            .changed();
        if self.session.show_orthoplanes {
            for (k, lbl) in ["X Slice", "Y Slice", "Z Slice"].iter().enumerate() {
                ortho_dirty |= ui
                    .add(
                        egui::Slider::new(&mut self.session.orthoplane_frac[k], 0.05..=0.95)
                            .text(*lbl),
                    )
                    .changed();
            }
        }
        if ortho_dirty {
            self.session.dirty_geometry = true;
            self.sync_viewport_scene();
        }
        ui.small(
            "Load external `.mrc`/`.map`/`.dx` volumes via DSL: `open_map /path/to/map.mrc 1.5`",
        );
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_denovo_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("De Novo Design (GPU) & Pure-Rust PPI Docking");
        ui.small(&self.pd_toolchain.note);
        ui.horizontal(|ui| {
            ui.label("Target Chain:");
            ui.add(egui::TextEdit::singleline(&mut self.denovo_chain).desired_width(36.0));
            if ui.button("+ Add Picked Residue").clicked() {
                let tag = format!("{}{}", self.mut_chain, self.mut_res_seq);
                if !self.denovo_hotspots.contains(&tag) {
                    if !self.denovo_hotspots.is_empty() {
                        self.denovo_hotspots.push(' ');
                    }
                    self.denovo_hotspots.push_str(&tag);
                }
            }
        });
        ui.label("3D Epitope Hotspots:");
        ui.add(egui::TextEdit::singleline(&mut self.denovo_hotspots).desired_width(f32::INFINITY));
        if ui
            .button("Paint Hotspots in 3D & Stage RFdiffusion/MPNN/Boltz-2")
            .clicked()
        {
            let cmd = format!("denovo {} {}", self.denovo_chain, self.denovo_hotspots);
            self.run_dsl(&cmd);
        }
        ui.separator();
        ui.strong("Pure-Rust Rigid-Body Protein–Protein Docking (HADDOCK AIR)");
        ui.add(
            egui::TextEdit::singleline(&mut self.ppi_partner_path)
                .desired_width(f32::INFINITY)
                .hint_text("/path/to/partner_peptide_or_binder.pdb"),
        );
        ui.horizontal(|ui| {
            ui.label("Rec hotspots:");
            ui.add(
                egui::TextEdit::singleline(&mut self.ppi_rec_hotspots)
                    .desired_width(90.0)
                    .hint_text("1007,1012"),
            );
            ui.label("Lig:");
            ui.add(
                egui::TextEdit::singleline(&mut self.ppi_lig_hotspots)
                    .desired_width(70.0)
                    .hint_text("4,7"),
            );
        });
        if ui
            .button("Run Pure-Rust PPI Docking onto Active Model")
            .clicked()
            && let Some(rec) = self.session.active_molecule().cloned()
        {
            let p_str = self.ppi_partner_path.trim().to_string();
            match std::fs::read_to_string(&p_str)
                .map_err(|e| e.to_string())
                .and_then(|raw| {
                    craftbio_struct::parse_structure_auto("ppi_partner", &raw)
                        .map_err(|e| e.to_string())
                }) {
                Ok(lig) => {
                    let parse_ids = |s: &str| -> Vec<i32> {
                        s.split([',', ' '])
                            .filter_map(|t| t.trim().parse::<i32>().ok())
                            .collect()
                    };
                    let cfg = PpiDockConfig {
                        receptor_hotspots: parse_ids(&self.ppi_rec_hotspots),
                        ligand_hotspots: parse_ids(&self.ppi_lig_hotspots),
                        num_rotations: 48,
                        num_anchors: 16,
                        top_k: 6,
                        ..PpiDockConfig::default()
                    };
                    match run_ppi_docking(&rec, &lig, &cfg) {
                        Ok(rep) => {
                            let md = render_ppi_dock_markdown(&rep);
                            let multi = write_ppi_dock_multimodel_pdb(&rec, &lig, &rep);
                            let out_tmp = PathBuf::from("/tmp/biomolcraft_ppi_dock_poses.pdb");
                            let _ = std::fs::write(&out_tmp, multi);
                            self.session.last_module_markdown = md;
                            self.status_line = format!(
                                "PPI Docking complete ({} poses, top score {:.2}, ΔBSA {:.1} Å²) -> {}",
                                rep.poses.len(),
                                rep.poses.first().map_or(0.0, |p| p.composite_score),
                                rep.poses.first().map_or(0.0, |p| p.interface_bsa_a2),
                                out_tmp.display()
                            );
                            self.ppi_report = Some(rep);
                        }
                        Err(e) => self.status_line = e,
                    }
                }
                Err(e) => self.status_line = format!("Failed to load PPI partner: {e}"),
            }
        }
        if let Some(ref rep) = self.ppi_report
            && let Some(best) = rep.poses.first()
        {
            ui.small(format!(
                "Best pose #1: Score {:.2} | ΔBSA {:.1} Å² | H-bonds {} | Clashes {} (saved to /tmp/biomolcraft_ppi_dock_poses.pdb)",
                best.composite_score, best.interface_bsa_a2, best.hbond_count, best.steric_clash_count
            ));
        }
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_protein_design_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Protein Design (DBTL)");
        ui.label(
            "Offline campaign planner for enzymes, antibodies, binders and other proteins. \
             It stages the computational cycle and exports transferable candidates; it does \
             not claim folding, binding or catalytic success.",
        );
        egui::ComboBox::from_label("Goal")
            .selected_text(self.protein_design_goal.clone())
            .show_ui(ui, |ui| {
                for goal in ["general", "enzyme", "antibody", "binder"] {
                    ui.selectable_value(&mut self.protein_design_goal, goal.to_string(), goal);
                }
            });
        egui::ComboBox::from_label("Strategy")
            .selected_text(self.protein_design_strategy.clone())
            .show_ui(ui, |ui| {
                for strategy in ["redesign", "de_novo"] {
                    ui.selectable_value(
                        &mut self.protein_design_strategy,
                        strategy.to_string(),
                        strategy,
                    );
                }
            });
        ui.horizontal(|ui| {
            ui.label("Chains:");
            ui.add(
                egui::TextEdit::singleline(&mut self.protein_design_chains)
                    .desired_width(90.0)
                    .hint_text("A,B (blank = all)"),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Hotspots:");
            ui.add(
                egui::TextEdit::singleline(&mut self.protein_design_hotspots)
                    .desired_width(f32::INFINITY)
                    .hint_text("A55,A:61"),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Out dir:");
            ui.add(
                egui::TextEdit::singleline(&mut self.protein_design_out_dir)
                    .desired_width(f32::INFINITY),
            );
        });
        if ui.button("Plan campaign & paint sites").clicked()
            && let Some(mol) = self.session.active_molecule().cloned()
        {
            let goal = ProteinDesignGoal::from_str_lossy(&self.protein_design_goal)
                .unwrap_or(ProteinDesignGoal::General);
            let strategy = ProteinDesignStrategy::from_str_lossy(&self.protein_design_strategy)
                .unwrap_or(ProteinDesignStrategy::Redesign);
            let chains = self
                .protein_design_chains
                .split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .filter_map(|t| t.chars().next())
                .collect();
            let hotspots = self
                .protein_design_hotspots
                .split([',', ' ', ';'])
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect();
            let req = ProteinDesignRequest {
                campaign_id: format!("{}_{}", mol.id, goal.as_str()),
                goal,
                strategy,
                chains,
                hotspots,
                ..ProteinDesignRequest::default()
            };
            match run_protein_design_module(&mol, &req) {
                Ok((vis, campaign)) => {
                    self.session.render_opts.residue_highlights = vis.residue_highlights;
                    self.session.render_opts.sphere_overlays = vis.sphere_overlays;
                    self.session.render_opts.line_overlays = vis.line_overlays;
                    self.session.last_module_markdown = vis.summary_markdown;
                    self.session.provenance.extend(vis.provenance);
                    self.session.dirty_geometry = true;
                    self.protein_design_campaign = Some(campaign);
                    self.protein_design_status =
                        "Campaign staged (no runtime launched).".to_string();
                    self.sync_viewport_scene();
                }
                Err(e) => self.protein_design_status = format!("Planning failed: {e}"),
            }
        }
        if ui.button("Write campaign bundle").clicked()
            && let Some(campaign) = self.protein_design_campaign.as_ref()
        {
            let out = PathBuf::from(&self.protein_design_out_dir);
            match write_protein_design_bundle(&out, campaign, None, None) {
                Ok(bundle) => {
                    self.protein_design_status = format!(
                        "Wrote {}",
                        bundle.campaign_json.parent().unwrap_or(&out).display()
                    );
                }
                Err(e) => self.protein_design_status = format!("Bundle failed: {e}"),
            }
        }
        if !self.protein_design_status.is_empty() {
            ui.label(
                egui::RichText::new(&self.protein_design_status)
                    .small()
                    .weak(),
            );
        }
        ui.separator();
        ui.monospace(&self.session.last_module_markdown);
    }

    fn ui_suite_plugins_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Craft Link v1 · Portable Sessions · Live ArtCraft Push · Plugins");
        ui.strong("Portable Verified Session (.biomol.zip — PyMOL .pse / ChimeraX .cxs):");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.session_zip_path)
                    .desired_width(210.0)
                    .hint_text("/tmp/session.biomol.zip"),
            );
            if ui.small_button("Save").clicked() {
                let p = self.session_zip_path.clone();
                self.run_dsl(&format!("save_session {p}"));
            }
            if ui.small_button("Load").clicked() {
                let p = self.session_zip_path.clone();
                self.run_dsl(&format!("load_session {p}"));
            }
        });
        ui.separator();
        ui.strong("Live Push to ArtCraft Suite (Craft Link v1 + Full Bundle):");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Push Figure → WordCraft").clicked() {
                self.run_dsl("push_artcraft wordcraft /tmp/biomolcraft_push_wordcraft");
            }
            if ui.button("Push Slide → DeckCraft").clicked() {
                self.run_dsl("push_artcraft deckcraft /tmp/biomolcraft_push_deckcraft");
            }
            if ui.button("Push Table → GridCraft").clicked() {
                self.run_dsl("push_artcraft gridcraft /tmp/biomolcraft_push_gridcraft");
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Scan Craft Link v1 Peers").clicked() {
                match discover_craft_instances(None, None) {
                    Ok(peers) => {
                        if peers.is_empty() {
                            self.live_peers_summary = "No live peers detected.".to_string();
                        } else {
                            let list: Vec<String> = peers
                                .iter()
                                .map(|p| format!("{} v{} (pid {})", p.app, p.app_version, p.pid))
                                .collect();
                            self.live_peers_summary = format!("Live peers: {}", list.join(", "));
                        }
                    }
                    Err(e) => self.live_peers_summary = format!("Scan error: {e}"),
                }
            }
            if ui.button("Export Offline Mol* HTML").clicked() {
                self.run_dsl("export_html /tmp/biomolcraft_dossier.html");
            }
        });
        if ui
            .button("Export ArtCraft Bundle (WordCraft / DeckCraft / GridCraft)")
            .clicked()
        {
            self.run_dsl("export_artcraft /tmp/biomolcraft_artcraft");
        }
        ui.small(&self.live_peers_summary);
        ui.separator();
        ui.strong("Installed Plugins ($CRAFT_DATA_DIR/plugins):");
        let plugins = discover_installed_plugins();
        if plugins.is_empty() {
            ui.small("No external .json or .wasm plugins installed yet.");
        } else {
            for p in plugins {
                ui.label(format!("• [{}] {}: {}", p.kind, p.file_name, p.summary));
            }
        }
    }

    fn ui_evidence_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("CraftBio KB 3D Dossier & Evidence Log");
        ui.horizontal(|ui| {
            ui.label("Target symbol:");
            ui.add(
                egui::TextEdit::singleline(&mut self.kb_target_query)
                    .desired_width(130.0)
                    .hint_text("e.g. KL, STAT3, HER2"),
            );
        });
        let dossier = kb_structure_target_dossier(
            &self.kb_cache.kb,
            &self.kb_target_query,
            self.kb_cache.active_context(),
        );
        render_kb_structure_dossier(ui, &dossier, AppAccent::BIOMOL_CYAN.color32());
        ui.separator();
        ui.strong("Session Provenance Log");
        for ev in self.session.provenance.iter().rev() {
            ui.label(format!(
                "• [{:?}] ({}) {}",
                ev.kind, ev.source_app, ev.summary
            ));
        }
    }

    fn paint_viewport_hud(&self, ui: &egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        let w = rect.width().max(1.0) as u32;
        let h = rect.height().max(1.0) as u32;
        let pill_bg = egui::Color32::from_rgba_unmultiplied(14, 18, 28, 212);

        // 1. Projected 3D Labels
        for lbl in &self.session.labels_3d {
            let p = [
                lbl.coords[0] as f32,
                lbl.coords[1] as f32,
                lbl.coords[2] as f32,
            ];
            if let Some((sx, sy, _)) = project_world_to_screen(&self.session.camera, p, w, h) {
                let pos = egui::pos2(rect.left() + sx + 6.0, rect.top() + sy - 14.0);
                let col = egui::Color32::from_rgb(
                    (lbl.rgba[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (lbl.rgba[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (lbl.rgba[2].clamp(0.0, 1.0) * 255.0) as u8,
                );
                let galley = painter.layout_no_wrap(
                    lbl.text.clone(),
                    egui::FontId::monospace(12.5 * lbl.font_scale.clamp(0.7, 2.0)),
                    col,
                );
                let bg_rect = egui::Rect::from_min_size(
                    pos - egui::vec2(5.0, 2.0),
                    galley.size() + egui::vec2(10.0, 4.0),
                );
                painter.rect_filled(bg_rect, 4.0, pill_bg);
                painter.galley(pos, galley, col);
            }
        }

        // 2. 2D Screen-Space Labels
        for lbl in &self.session.labels_2d {
            let pos = egui::pos2(
                rect.left() + lbl.norm_pos[0].clamp(0.02, 0.92) * rect.width(),
                rect.top() + lbl.norm_pos[1].clamp(0.02, 0.92) * rect.height(),
            );
            let col = egui::Color32::from_rgb(
                (lbl.rgba[0].clamp(0.0, 1.0) * 255.0) as u8,
                (lbl.rgba[1].clamp(0.0, 1.0) * 255.0) as u8,
                (lbl.rgba[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            let galley = painter.layout_no_wrap(
                lbl.text.clone(),
                egui::FontId::proportional(14.0 * lbl.font_scale.clamp(0.7, 2.5)),
                col,
            );
            let bg_rect = egui::Rect::from_min_size(
                pos - egui::vec2(6.0, 3.0),
                galley.size() + egui::vec2(12.0, 6.0),
            );
            painter.rect_filled(bg_rect, 4.0, pill_bg);
            painter.galley(pos, galley, col);
        }

        // 3. Publication Color Key Legend (bottom-left)
        if let Some(ref key) = self.session.color_key
            && key.stops.len() >= 2
        {
            let bar_w = (rect.width() * 0.24).clamp(150.0, 280.0);
            let box_rect = egui::Rect::from_min_size(
                egui::pos2(rect.left() + 14.0, rect.bottom() - 64.0),
                egui::vec2(bar_w + 20.0, 50.0),
            );
            painter.rect_filled(box_rect, 5.0, pill_bg);
            painter.text(
                box_rect.left_top() + egui::vec2(10.0, 6.0),
                egui::Align2::LEFT_TOP,
                &key.title,
                egui::FontId::proportional(11.5),
                egui::Color32::WHITE,
            );
            let segs = 32usize;
            let bar_left = box_rect.left() + 10.0;
            let bar_top = box_rect.top() + 22.0;
            let step_w = bar_w / (segs as f32);
            let stop_n = (key.stops.len() - 1) as f32;
            for s in 0..segs {
                let u = (s as f32) / ((segs - 1).max(1) as f32);
                let fi = u * stop_n;
                let idx = (fi.floor() as usize).min(key.stops.len() - 2);
                let fr = fi - idx as f32;
                let ca = key.stops[idx];
                let cb = key.stops[idx + 1];
                let col = egui::Color32::from_rgb(
                    ((ca[0] + (cb[0] - ca[0]) * fr).clamp(0.0, 1.0) * 255.0) as u8,
                    ((ca[1] + (cb[1] - ca[1]) * fr).clamp(0.0, 1.0) * 255.0) as u8,
                    ((ca[2] + (cb[2] - ca[2]) * fr).clamp(0.0, 1.0) * 255.0) as u8,
                );
                let seg_r = egui::Rect::from_min_size(
                    egui::pos2(bar_left + (s as f32) * step_w, bar_top),
                    egui::vec2(step_w + 0.8, 10.0),
                );
                painter.rect_filled(seg_r, 0.0, col);
            }
            painter.text(
                egui::pos2(bar_left, bar_top + 13.0),
                egui::Align2::LEFT_TOP,
                &key.min_label,
                egui::FontId::monospace(10.5),
                egui::Color32::LIGHT_GRAY,
            );
            painter.text(
                egui::pos2(bar_left + bar_w, bar_top + 13.0),
                egui::Align2::RIGHT_TOP,
                &key.max_label,
                egui::FontId::monospace(10.5),
                egui::Color32::LIGHT_GRAY,
            );
        }

        // 4. Calibrated Ångström Scale Bar (bottom-right)
        if let Some(ref sb) = self.session.scale_bar {
            let ppa = pixels_per_angstrom_at_target(&self.session.camera, h);
            let bar_px = (sb.length_a.max(1.0) * ppa).clamp(48.0, rect.width() * 0.34);
            let box_w = bar_px.max(76.0) + 20.0;
            let box_rect = egui::Rect::from_min_size(
                egui::pos2(rect.right() - box_w - 14.0, rect.bottom() - 52.0),
                egui::vec2(box_w, 38.0),
            );
            painter.rect_filled(box_rect, 5.0, pill_bg);
            painter.text(
                egui::pos2(box_rect.center().x, box_rect.top() + 5.0),
                egui::Align2::CENTER_TOP,
                &sb.label,
                egui::FontId::monospace(11.5),
                egui::Color32::WHITE,
            );
            let y = box_rect.bottom() - 10.0;
            let x0 = box_rect.center().x - bar_px * 0.5;
            let x1 = box_rect.center().x + bar_px * 0.5;
            let stroke = egui::Stroke::new(2.5_f32, egui::Color32::WHITE);
            painter.line_segment([egui::pos2(x0, y), egui::pos2(x1, y)], stroke);
            painter.line_segment([egui::pos2(x0, y - 4.0), egui::pos2(x0, y + 4.0)], stroke);
            painter.line_segment([egui::pos2(x1, y - 4.0), egui::pos2(x1, y + 4.0)], stroke);
        }
    }

    fn ui_measure_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Chemical Analysis · 3D Measurements · Overlays");
        ui.strong("3D Viewport Pick Mode (Click Atoms in 3D):");
        ui.horizontal_wrapped(|ui| {
            for (m, lbl) in [
                (PickMode::Inspect, "Inspect"),
                (PickMode::Distance, "Distance (2)"),
                (PickMode::Angle, "Angle (3)"),
                (PickMode::Dihedral, "Dihedral (4)"),
                (PickMode::SculptDrag, "Sculpt Drag (Shift)"),
            ] {
                if ui.selectable_value(&mut self.pick_mode, m, lbl).clicked() {
                    self.pick_buffer.clear();
                }
            }
        });
        if !self.pick_buffer.is_empty() {
            ui.small(format!(
                "Picked {} atom(s) — click remaining atom(s) in 3D viewport...",
                self.pick_buffer.len()
            ));
        }

        ui.separator();
        ui.strong("Interactions & Geometry (ChimeraX / PyMOL)");
        ui.horizontal_wrapped(|ui| {
            if ui.button("H-Bonds (3.5 Å)").clicked() {
                self.run_dsl("hbonds 3.5");
            }
            if ui.button("Steric Clashes").clicked() {
                self.run_dsl("clashes 0.60");
            }
            if ui.button("Contacts (4.0 Å)").clicked() {
                self.run_dsl("contacts 4.0");
            }
            if ui.button("SASA Burial (%)").clicked() {
                self.run_dsl("sasa");
            }
            if ui.button("Pocket Sticks (<4 Å)").clicked() {
                self.run_dsl("sticks byres (within 4.0 of ligand) and protein");
            }
            if ui.button("Info: Missing/Gaps").clicked() {
                self.run_dsl("info missing");
            }
            if ui.button("Define Axis (PCA)").clicked() {
                self.run_dsl("axis");
            }
            if ui.button("Define Plane (PCA)").clicked() {
                self.run_dsl("plane");
            }
            if ui.button("Putty / Sausage Mode").clicked() {
                self.run_dsl("putty on");
            }
            if ui.button("Clear Measurements").clicked() {
                self.pick_buffer.clear();
                self.run_dsl("measure clear");
            }
        });

        ui.separator();
        ui.strong("Publication Annotations (GUI + 4K PNG)");
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Key: Auto").clicked() {
                self.run_dsl("key auto");
            }
            if ui.small_button("Key: B-Factor").clicked() {
                self.run_dsl("key bfactor");
            }
            if ui.small_button("Key: Rainbow").clicked() {
                self.run_dsl("key rainbow");
            }
            if ui.small_button("Key: ESP").clicked() {
                self.run_dsl("key esp");
            }
            if ui.small_button("Key: MLP").clicked() {
                self.run_dsl("key mlp");
            }
            if ui.small_button("Key: pLDDT").clicked() {
                self.run_dsl("key plddt");
            }
            if ui.small_button("Key: Agg").clicked() {
                self.run_dsl("key agg");
            }
            if ui.small_button("Key: Off").clicked() {
                self.run_dsl("key off");
            }
        });
        ui.horizontal(|ui| {
            ui.label("Scale Bar (Å):");
            ui.add(egui::DragValue::new(&mut self.scalebar_len_a).range(5.0..=100.0));
            if ui.small_button("Show").clicked() {
                let len = self.scalebar_len_a;
                self.run_dsl(&format!("scalebar {len:.0}"));
            }
            if ui.small_button("Hide").clicked() {
                self.run_dsl("scalebar off");
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.label2d_input)
                    .desired_width(185.0)
                    .hint_text("2D banner text..."),
            );
            if ui.small_button("+2D Label").clicked() {
                let txt = self.label2d_input.clone();
                if !txt.trim().is_empty() {
                    self.run_dsl(&format!("2dlabel 0.03 0.03 {txt}"));
                }
            }
            if ui.small_button("Clear Labels").clicked() {
                self.run_dsl("label clear");
            }
        });

        ui.separator();
        ui.strong(format!(
            "Measurements Log ({}):",
            self.session.measurements_log.len()
        ));
        for line in self.session.measurements_log.iter().rev().take(15) {
            ui.monospace(line);
        }
        if !self.session.last_module_markdown.is_empty() {
            ui.separator();
            ui.monospace(&self.session.last_module_markdown);
        }
    }

    fn ui_rama_agg_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Ramachandran (φ/ψ) · 3D Surface Aggregation");
        ui.horizontal_wrapped(|ui| {
            if ui.button("Compute Ramachandran").clicked() {
                self.run_dsl("ramachandran");
            }
            if ui.button("Highlight Outliers in 3D").clicked() {
                self.run_dsl("ramachandran outliers");
            }
            if ui.small_button("Info: Gaps/Missing").clicked() {
                self.run_dsl("info missing");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Basin Contour:");
            for kind in [
                RamaResidueKind::General,
                RamaResidueKind::Glycine,
                RamaResidueKind::Proline,
                RamaResidueKind::PreProline,
            ] {
                ui.selectable_value(&mut self.rama_contour_kind, kind, kind.label());
            }
        });

        // Interactive 2D [-180..+180] x [-180..+180] Ramachandran Plot synced with 3D!
        let mut clicked_res: Option<(char, i32)> = None;
        let side = 252.0_f32;
        let (resp, painter) = ui.allocate_painter(egui::vec2(side, side), egui::Sense::click());
        let rect = resp.rect;
        let grid_n = 36usize;
        let cell = side / (grid_n as f32);
        for gy in 0..grid_n {
            // Top = +180 deg, Bottom = -180 deg
            let psi = 180.0 - ((gy as f64 + 0.5) / grid_n as f64) * 360.0;
            for gx in 0..grid_n {
                let phi = -180.0 + ((gx as f64 + 0.5) / grid_n as f64) * 360.0;
                let (reg, _) = classify_ramachandran(self.rama_contour_kind, phi, psi);
                let col = match reg {
                    RamaRegion::Favored => egui::Color32::from_rgb(20, 92, 96),
                    RamaRegion::Allowed => egui::Color32::from_rgb(24, 54, 84),
                    RamaRegion::Outlier => egui::Color32::from_rgb(18, 22, 32),
                };
                let cr = egui::Rect::from_min_size(
                    egui::pos2(
                        rect.left() + gx as f32 * cell,
                        rect.top() + gy as f32 * cell,
                    ),
                    egui::vec2(cell + 0.5, cell + 0.5),
                );
                painter.rect_filled(cr, 0.0, col);
            }
        }
        // Zero-axes crosshairs and border
        let axis_stroke = egui::Stroke::new(
            1.0_f32,
            egui::Color32::from_rgba_unmultiplied(180, 196, 220, 110),
        );
        painter.line_segment(
            [
                egui::pos2(rect.center().x, rect.top()),
                egui::pos2(rect.center().x, rect.bottom()),
            ],
            axis_stroke,
        );
        painter.line_segment(
            [
                egui::pos2(rect.left(), rect.center().y),
                egui::pos2(rect.right(), rect.center().y),
            ],
            axis_stroke,
        );
        painter.rect_stroke(
            rect,
            2.0_f32,
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(100, 116, 139)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            egui::pos2(rect.left() + 4.0, rect.top() + 3.0),
            egui::Align2::LEFT_TOP,
            "ψ +180°",
            egui::FontId::monospace(9.5),
            egui::Color32::LIGHT_GRAY,
        );
        painter.text(
            egui::pos2(rect.right() - 4.0, rect.bottom() - 3.0),
            egui::Align2::RIGHT_BOTTOM,
            "φ +180°",
            egui::FontId::monospace(9.5),
            egui::Color32::LIGHT_GRAY,
        );

        let mut hover_tip: Option<String> = None;
        let pointer_pos = resp.hover_pos();
        if let Some(ref rama) = self.session.ramachandran {
            let mut nearest_click: Option<(f32, char, i32)> = None;
            let click_pos = if resp.clicked() {
                resp.interact_pointer_pos()
            } else {
                None
            };
            for p in &rama.points {
                let px =
                    rect.left() + (((p.phi_deg + 180.0) / 360.0) as f32).clamp(0.0, 1.0) * side;
                let py = rect.top() + (((180.0 - p.psi_deg) / 360.0) as f32).clamp(0.0, 1.0) * side;
                let center = egui::pos2(px, py);
                let col = match p.region {
                    RamaRegion::Favored => egui::Color32::from_rgb(74, 222, 128),
                    RamaRegion::Allowed => egui::Color32::from_rgb(250, 204, 21),
                    RamaRegion::Outlier => egui::Color32::from_rgb(244, 63, 94),
                };
                let r = if p.region == RamaRegion::Outlier {
                    4.2
                } else {
                    2.8
                };
                if p.kind == RamaResidueKind::Proline {
                    painter.rect_filled(
                        egui::Rect::from_center_size(center, egui::vec2(r * 2.0, r * 2.0)),
                        0.0,
                        col,
                    );
                } else {
                    painter.circle_filled(center, r, col);
                }
                if let Some(hp) = pointer_pos
                    && hp.distance(center) < 7.0
                {
                    hover_tip = Some(format!(
                        "{}:{}{} ({}) | φ={:.1}° ψ={:.1}° | {}",
                        p.chain,
                        p.res_name,
                        p.res_seq,
                        p.kind.label(),
                        p.phi_deg,
                        p.psi_deg,
                        p.region.label()
                    ));
                }
                if let Some(cp) = click_pos {
                    let d = cp.distance(center);
                    if d < 12.0 && nearest_click.is_none_or(|(bd, _, _)| d < bd) {
                        nearest_click = Some((d, p.chain, p.res_seq));
                    }
                }
            }
            if let Some((_, ch, rs)) = nearest_click {
                clicked_res = Some((ch, rs));
            }
            ui.small(format!(
                "Evaluated {} res: {:.1}% Favored ({}) · {:.1}% Allowed ({}) · {:.1}% Outliers ({}) · {} cis",
                rama.points.len(),
                rama.favored_pct,
                rama.favored_count,
                rama.allowed_pct,
                rama.allowed_count,
                rama.outlier_pct,
                rama.outlier_count,
                rama.cis_peptide_count
            ));
            if let Some(tip) = hover_tip {
                ui.colored_label(egui::Color32::from_rgb(125, 211, 252), tip);
            } else {
                ui.small("Click any dot to select & focus that residue in the 3D viewport.");
            }
        } else {
            ui.small("Click 'Compute Ramachandran' to plot φ/ψ dihedrals for the active model.");
        }

        ui.separator();
        ui.strong("3D Surface Aggregation & Solubility Rescue (Aggrescan3D-style)");
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.agg_dynamic_mode, "Dynamic (B-factor)");
            if ui.button("Run 3D Aggregation Scan").clicked() {
                let cmd = if self.agg_dynamic_mode {
                    "aggregation dynamic"
                } else {
                    "aggregation static"
                };
                self.run_dsl(cmd);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Rescue:");
            ui.add(egui::TextEdit::singleline(&mut self.agg_rescue_chain).desired_width(28.0));
            ui.add(egui::DragValue::new(&mut self.agg_rescue_res));
            ui.label("→");
            egui::ComboBox::from_id_salt("agg_rescue_aa_cb")
                .selected_text(self.agg_rescue_aa.to_string())
                .width(46.0)
                .show_ui(ui, |ui| {
                    for aa in ['D', 'E', 'K', 'R', 'S', 'Q', 'N', 'A'] {
                        ui.selectable_value(&mut self.agg_rescue_aa, aa, aa.to_string());
                    }
                });
            if ui.small_button("Simulate").clicked() {
                let dyn_flag = if self.agg_dynamic_mode {
                    " dynamic"
                } else {
                    ""
                };
                let cmd = format!(
                    "aggregation rescue {}:{} {}{dyn_flag}",
                    self.agg_rescue_chain, self.agg_rescue_res, self.agg_rescue_aa
                );
                self.run_dsl(&cmd);
            }
        });

        let mut pick_agg_res: Option<(char, i32)> = None;
        if let Some(ref agg) = self.session.aggregation {
            ui.small(format!(
                "Avg: {:+.3} · Max: {:+.3} · Total+: {:.2} · Hotspots (>0.50): {} · Patches: {}",
                agg.avg_score,
                agg.max_score,
                agg.total_positive_score,
                agg.hotspot_count,
                agg.patches.len()
            ));
            let mut top: Vec<_> = agg
                .residue_scores
                .iter()
                .filter(|r| r.score_3d > 0.35)
                .collect();
            top.sort_by(|a, b| b.score_3d.total_cmp(&a.score_3d));
            if !top.is_empty() {
                ui.small("Top exposed hotspots (click to focus & load into Rescue):");
                ui.horizontal_wrapped(|ui| {
                    for r in top.iter().take(10) {
                        if ui
                            .small_button(format!(
                                "{}:{}{} ({:+.2})",
                                r.chain, r.res_name, r.res_seq, r.score_3d
                            ))
                            .clicked()
                        {
                            pick_agg_res = Some((r.chain, r.res_seq));
                        }
                    }
                });
            }
        }

        if let Some((ch, rs)) = pick_agg_res {
            self.agg_rescue_chain = ch.to_string();
            self.agg_rescue_res = rs;
            clicked_res = Some((ch, rs));
        }
        if let Some((ch, rs)) = clicked_res {
            self.mut_chain = ch.to_string();
            self.mut_res_seq = rs;
            let msg = self.session.focus_residue_3d(ch, rs);
            self.console_log.push(msg.clone());
            self.status_line = msg;
            self.sync_viewport_scene();
        }
        if !self.session.last_module_markdown.is_empty() {
            ui.separator();
            ui.monospace(&self.session.last_module_markdown);
        }
    }

    fn ui_msa_pae_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Synchronized MSA & Interactive 2D PAE Plot");
        ui.horizontal(|ui| {
            if ui.button("Build Synchronized MSA (All Models)").clicked() {
                self.run_dsl("msa");
            }
            if ui.button("Estimate Structural PAE").clicked() {
                self.run_dsl("pae auto");
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.pae_json_input)
                    .desired_width(215.0)
                    .hint_text("/path/to/alphafold_or_boltz_pae.json"),
            );
            if ui.small_button("Load PAE JSON").clicked() {
                let p = self.pae_json_input.clone();
                if !p.trim().is_empty() {
                    self.run_dsl(&format!("pae {p}"));
                }
            }
        });

        // Synchronized clickable MSA rows
        let mut msa_select: Option<(char, i32)> = None;
        if let Some(ref msa) = self.session.msa {
            ui.separator();
            ui.strong(format!(
                "Match→Align MSA ({} models × {} cols):",
                msa.rows.len(),
                msa.num_columns
            ));
            egui::ScrollArea::horizontal()
                .id_salt("msa_scroll")
                .max_height(130.0)
                .show(ui, |ui| {
                    for row in &msa.rows {
                        ui.horizontal(|ui| {
                            ui.monospace(format!(
                                "{:<10}[{}]",
                                row.model_name.chars().take(10).collect::<String>(),
                                row.chain_id
                            ));
                            for (ci, &ch) in row.aligned_chars.iter().take(90).enumerate() {
                                let cons = msa.column_conservation.get(ci).copied().unwrap_or(0.0);
                                let col = if cons >= 0.99 {
                                    egui::Color32::from_rgb(52, 211, 153)
                                } else if cons >= 0.5 {
                                    egui::Color32::from_rgb(250, 204, 21)
                                } else {
                                    egui::Color32::GRAY
                                };
                                if ui
                                    .add(
                                        egui::Button::new(
                                            egui::RichText::new(ch.to_string())
                                                .monospace()
                                                .color(col),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                    && let Some(rseq) = row.res_seqs.get(ci).copied().flatten()
                                {
                                    msa_select = Some((row.chain_id, rseq));
                                }
                            }
                        });
                    }
                });
        }
        if let Some((ch, rs)) = msa_select {
            self.run_dsl(&format!("select msa_col, chain {ch} and resi {rs}"));
        }

        // Interactive 2D AlphaFold / Boltz PAE Error Heatmap
        let mut clicked_domain: Option<(usize, usize)> = None;
        if let Some(ref pae) = self.session.pae {
            ui.separator();
            ui.strong(format!(
                "2D PAE Matrix ({}×{}, mean {:.1} Å, {} domains — click to highlight in 3D):",
                pae.length,
                pae.length,
                pae.mean_pae,
                pae.domain_blocks.len()
            ));
            ui.horizontal_wrapped(|ui| {
                for (di, &(s, e)) in pae.domain_blocks.iter().enumerate() {
                    if ui
                        .small_button(format!("Domain {} ({}–{})", di + 1, s + 1, e + 1))
                        .clicked()
                    {
                        clicked_domain = Some((s, e));
                    }
                }
            });

            let side = 230.0_f32;
            let (resp, painter) = ui.allocate_painter(egui::vec2(side, side), egui::Sense::click());
            let rect = resp.rect;
            let n = pae.length.max(1);
            let bins = n.min(64);
            let cell = side / (bins as f32);
            let max_v = pae.max_pae.max(25.0);
            for by in 0..bins {
                let ry = (by * n) / bins;
                for bx in 0..bins {
                    let rx = (bx * n) / bins;
                    let v = pae.values.get(ry * n + rx).copied().unwrap_or(max_v);
                    // Classic AlphaFold green PAE palette: 0 A = dark emerald -> 30 A = white
                    let t = (v / max_v).clamp(0.0, 1.0);
                    let r = (12.0 + 240.0 * t) as u8;
                    let g = (108.0 + 145.0 * t) as u8;
                    let b = (68.0 + 184.0 * t) as u8;
                    let c_rect = egui::Rect::from_min_size(
                        egui::pos2(
                            rect.left() + (bx as f32) * cell,
                            rect.top() + (by as f32) * cell,
                        ),
                        egui::vec2(cell + 0.5, cell + 0.5),
                    );
                    painter.rect_filled(c_rect, 0.0, egui::Color32::from_rgb(r, g, b));
                }
            }
            if resp.clicked()
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let rx = (((pos.x - rect.left()) / side).clamp(0.0, 0.999) * (n as f32)) as usize;
                let ry = (((pos.y - rect.top()) / side).clamp(0.0, 0.999) * (n as f32)) as usize;
                let span = 12usize;
                clicked_domain = Some((
                    rx.min(ry).saturating_sub(span),
                    (rx.max(ry) + span).min(n - 1),
                ));
            }
        }
        if let Some((s, e)) = clicked_domain {
            let msg = self.session.select_pae_domain(s, e);
            self.console_log.push(msg.clone());
            self.status_line = msg;
            self.sync_viewport_scene();
        }
    }

    fn ui_movie_morph_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("CEAlign · Conformational Morphing · Movie Maker");
        ui.strong("Sequence-Independent Superposition & Morphing");
        ui.horizontal(|ui| {
            ui.label("Morph Frames:");
            ui.add(egui::DragValue::new(&mut self.morph_frames).range(4..=60));
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("CEAlign #2 → #1 (0% Seq ID)").clicked() {
                self.run_dsl("cealign #2:A #1:A");
            }
            if ui.button("Morph #1 ↔ #2 (SHAKE)").clicked() {
                let f = self.morph_frames;
                self.run_dsl(&format!("morph #1 #2 {f}"));
                self.playing_trajectory = true;
            }
        });

        ui.separator();
        ui.strong("Movie Maker (Pure-Rust .gif & ffmpeg H.264 .mp4)");
        ui.horizontal(|ui| {
            ui.label("Mode:");
            for m in ["turn", "rock", "fly", "morph"] {
                ui.selectable_value(&mut self.movie_mode, m.to_string(), m);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Output:");
            ui.add(
                egui::TextEdit::singleline(&mut self.movie_out_path)
                    .desired_width(235.0)
                    .hint_text("/tmp/movie.gif or /tmp/movie.mp4"),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Frames:");
            ui.add(egui::DragValue::new(&mut self.movie_frames).range(6..=120));
            ui.label("FPS:");
            ui.add(egui::DragValue::new(&mut self.movie_fps).range(4..=30));
        });
        ui.horizontal(|ui| {
            ui.label("W:");
            ui.add(egui::DragValue::new(&mut self.movie_width).range(240..=1920));
            ui.label("H:");
            ui.add(egui::DragValue::new(&mut self.movie_height).range(180..=1080));
        });
        if ui.button("Export Animated Movie (.gif / .mp4)").clicked() {
            let cmd = format!(
                "movie {} {} {} {} {} {}",
                self.movie_mode,
                self.movie_out_path,
                self.movie_frames,
                self.movie_width,
                self.movie_height,
                self.movie_fps
            );
            self.run_dsl(&cmd);
        }
        ui.small(
            "Tip: Save 2+ Scenes (Shift+F1, Shift+F2) then select 'fly' for smooth camera flights!",
        );
    }

    fn ui_sym_glycans_module(&mut self, ui: &mut egui::Ui) {
        ui.heading("Crystallographic Symmetry & 3D SNFG Glycans");
        if let Some(mol) = self.session.active_molecule() {
            if let Some(ref uc) = mol.unit_cell {
                ui.strong(format!("CRYST1 Space Group: {}", uc.space_group));
                ui.small(format!(
                    "a={:.2} Å · b={:.2} Å · c={:.2} Å | α={:.1}° β={:.1}° γ={:.1}°",
                    uc.a, uc.b, uc.c, uc.alpha_deg, uc.beta_deg, uc.gamma_deg
                ));
            } else {
                ui.small("No CRYST1 unit-cell metadata in active model.");
            }
            ui.small(format!(
                "REMARK 350 BIOMT ops: {} | AltLoc records: {}",
                mol.biomt_ops.len(),
                mol.altlocs.len()
            ));
        }
        ui.horizontal(|ui| {
            ui.label("Symexp Cutoff (Å):");
            ui.add(
                egui::DragValue::new(&mut self.sym_cutoff_a)
                    .range(2.0..=20.0)
                    .speed(0.5),
            );
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("Bio-Assembly (sym)").clicked() {
                self.run_dsl("sym");
            }
            if ui.button("Crystal Mates (symexp)").clicked() {
                let c = self.sym_cutoff_a;
                self.run_dsl(&format!("symexp {c:.1}"));
            }
            if ui.button("Crystal Contacts").clicked() {
                let c = self.sym_cutoff_a;
                self.run_dsl(&format!("crystalcontacts {c:.1}"));
            }
            if ui.button("Unit Cell On/Off").clicked() {
                let next = !self.session.render_opts.show_unit_cell;
                self.run_dsl(if next { "unitcell on" } else { "unitcell off" });
            }
        });

        ui.separator();
        ui.strong("3D SNFG Glycans (GlcNAc Cubes · Man Spheres · Fuc Cones)");
        ui.horizontal(|ui| {
            if ui.button("Detect & Show SNFG 3D Glycans").clicked() {
                self.run_dsl("snfg on");
            }
            if ui.small_button("Hide SNFG").clicked() {
                self.run_dsl("snfg off");
            }
        });
        if !self.session.last_module_markdown.is_empty() {
            ui.separator();
            ui.monospace(&self.session.last_module_markdown);
        }
    }
}

fn main() -> eframe::Result<()> {
    let startup = parse_startup_args();
    let (settings, _load_report) = open_settings::<BiomolPrefs>();
    let use_system_titlebar = settings.get().ui.use_system_titlebar;
    let title = format!(
        "BiomolCraft v{} — CraftBio Biomolecular 3D Studio · DMS ΔΔG_fold · PPI Docking · MD Analytics · Ramachandran · 3D Aggregation · ViewDockX",
        env!("CARGO_PKG_VERSION")
    );
    let win_cfg = WindowConfig::new(&title, "BiomolCraft", "BIOMOLCRAFT")
        .with_size([1520.0, 920.0], [1024.0, 680.0])
        .with_titlebar_pref(titlebar_pref(use_system_titlebar));
    let (viewport, _decision) = build_viewport(&win_cfg);
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "BiomolCraft",
        options,
        Box::new(move |cc| {
            Ok(Box::new(BiomolCraftApp::with_context(
                &cc.egui_ctx,
                settings,
                startup,
            )))
        }),
    )
}

const CRAFT_LINK_STRUCT_EXTS: &[&str] = &["pdb", "ent", "cif", "mmcif", "pdbqt"];
const CRAFT_LINK_TRAJ_EXTS: &[&str] = &["dcd", "xtc"];
const CRAFT_LINK_MAX_BYTES: u64 = 128 * 1024 * 1024;

/// Validate a path arriving over Craft Link IPC before reading it in the GUI (audit F3-05 / B1):
/// forbids NUL bytes, `..` traversal components, symlinks, non-regular files (FIFOs/devices),
/// unexpected file extensions, and oversized files.
fn validate_craft_link_input_path(raw: &str, allowed_exts: &[&str]) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err("empty or NUL-containing path".to_string());
    }
    let path = PathBuf::from(trimmed);
    for comp in path.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(format!("path traversal '..' rejected in '{trimmed}'"));
        }
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !allowed_exts.iter().any(|allowed| *allowed == ext) {
        return Err(format!(
            "extension '.{ext}' not allowed over Craft Link (expected one of: {})",
            allowed_exts.join(", ")
        ));
    }
    let meta = std::fs::symlink_metadata(&path)
        .map_err(|e| format!("cannot stat '{}': {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("symbolic link rejected: '{}'", path.display()));
    }
    if !meta.file_type().is_file() {
        return Err(format!("non-regular file rejected: '{}'", path.display()));
    }
    if meta.len() > CRAFT_LINK_MAX_BYTES {
        return Err(format!(
            "file exceeds Craft Link size ceiling ({} > {CRAFT_LINK_MAX_BYTES} bytes)",
            meta.len()
        ));
    }
    Ok(path)
}

fn is_safe_craft_link_module_hint(hint: &str) -> bool {
    !hint.is_empty()
        && hint.len() <= 32
        && hint
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biomolcraft_gui_state_initializes_cleanly_with_rna_and_scene() {
        let app = BiomolCraftApp::default();
        assert!(app.rna_report.is_some());
        if let Some(srv) = app.link_server {
            srv.shutdown();
        }
    }

    #[test]
    fn craft_link_guards_block_traversal_symlinks_bad_exts_and_module_injection()
    -> Result<(), Box<dyn std::error::Error>> {
        let base = std::env::temp_dir().join(format!("biomol_cl_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base)?;
        let ok_pdb = base.join("ok.pdb");
        std::fs::write(&ok_pdb, b"HEADER TEST\nEND\n")?;
        let bad_ext = base.join("secret.txt");
        std::fs::write(&bad_ext, b"SECRET")?;

        assert!(
            validate_craft_link_input_path(&ok_pdb.display().to_string(), CRAFT_LINK_STRUCT_EXTS)
                .is_ok()
        );
        assert!(
            validate_craft_link_input_path(&bad_ext.display().to_string(), CRAFT_LINK_STRUCT_EXTS)
                .is_err()
        );
        assert!(validate_craft_link_input_path("/etc/passwd", CRAFT_LINK_STRUCT_EXTS).is_err());
        assert!(validate_craft_link_input_path("../escape.pdb", CRAFT_LINK_STRUCT_EXTS).is_err());
        assert!(validate_craft_link_input_path("bad\0.pdb", CRAFT_LINK_STRUCT_EXTS).is_err());

        #[cfg(unix)]
        {
            let link = base.join("link.pdb");
            std::os::unix::fs::symlink(&ok_pdb, &link)?;
            assert!(
                validate_craft_link_input_path(&link.display().to_string(), CRAFT_LINK_STRUCT_EXTS)
                    .is_err()
            );
        }

        assert!(is_safe_craft_link_module_hint("antibodies"));
        assert!(!is_safe_craft_link_module_hint(
            "antibodies; save /tmp/pwn.pdb"
        ));
        assert!(!is_safe_craft_link_module_hint(""));
        assert!(biomol_script::vet_dsl_for_sandbox("save /tmp/pwn.pdb").is_err());
        assert!(biomol_script::vet_dsl_for_sandbox("color mlp; hbonds 3.5").is_ok());

        let _ = std::fs::remove_dir_all(&base);
        Ok(())
    }
}
