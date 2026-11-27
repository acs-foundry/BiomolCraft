//! Floating, Movable, Resizable & Expandable Mini-Application Window Manager for BiomolCraft.
//!
//! Organizes every BiomolCraft capability as a self-contained mini-application floating window
//! with a clear Spanish explanatory banner (*Qué hace*, *Cuándo usarla*, *Entradas → Salidas*),
//! drag-to-move, free resizing, and 1-click Expand/Restore (`Ampliar / Normal`).

use std::collections::{BTreeMap, BTreeSet};

use eframe::egui;

/// Every standalone floating mini-application inside BiomolCraft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MiniAppId {
    Tutorials,
    DockingPockets,
    BiologicsAbAdc,
    RnaStudio,
    ProteinDesignLab,
    PhysicsEnzymes,
    QualityCompare,
    MeasuresMedia,
    SuiteEvidence,
}

/// Descriptive metadata and initial geometry for one floating mini-application.
#[derive(Debug, Clone, Copy)]
pub struct MiniAppMeta {
    pub id: MiniAppId,
    pub short_label: &'static str,
    pub window_title: &'static str,
    pub what_it_does: &'static str,
    pub when_to_use: &'static str,
    pub io_summary: &'static str,
    pub default_size: [f32; 2],
    pub default_offset: [f32; 2],
    pub accent_rgb: [u8; 3],
}

pub const ALL_MINI_APPS: &[MiniAppMeta] = &[
    MiniAppMeta {
        id: MiniAppId::Tutorials,
        short_label: "📚 Tutoriales",
        window_title: "📚 Tutoriales Interactivos · Aprende BiomolCraft Paso a Paso",
        what_it_does: "Guías interactivas paso a paso con botones de acción en vivo sobre el visor 3D.",
        when_to_use: "Ideal al empezar o para descubrir flujos (bolsillos → DockCraft, biológicos, siRNA/ASO, MPNN).",
        io_summary: "Guía viva → ejecuta comandos reales y abre la mini-app correspondiente.",
        default_size: [540.0, 560.0],
        default_offset: [48.0, 72.0],
        accent_rgb: [16, 185, 129],
    },
    MiniAppMeta {
        id: MiniAppId::DockingPockets,
        short_label: "📦 Docking & Bolsillos",
        window_title: "📦 Bolsillos 3D, Caja de Selección y Puente a DockCraft",
        what_it_does: "Detecta cavidades druggables (14 rayos), dibuja la Caja de Selección 3D (GridBox) clicable y sincroniza poses/HYDE con DockCraft.",
        when_to_use: "Para localizar dónde unir un ligando/fármaco, ajustar la caja 3D y abrir DockCraft en 1 clic.",
        io_summary: "Receptor PDB/mmCIF → Bolsillos + Caja 3D (X,Y,Z) → Ventana DockCraft / ViewDockX.",
        default_size: [560.0, 620.0],
        default_offset: [92.0, 80.0],
        accent_rgb: [6, 182, 212],
    },
    MiniAppMeta {
        id: MiniAppId::BiologicsAbAdc,
        short_label: "🧬 Biológicos (Ab/ADC)",
        window_title: "🧬 Biológicos Studio · Anticuerpos, VHH, ADC y PK/TMDD",
        what_it_does: "Analiza CDRs, parátopo/epítopo, desarrollabilidad TAP/SAP, sitios de conjugación ADC (DAR) y cinética TMDD.",
        when_to_use: "Cuando la diana es extracelular/membrana y buscas modularla con anticuerpos, nanocuerpos VHH o ADCs.",
        io_summary: "Complejo PDB anticuerpo-antígeno → informe TAP/SAP, resaltado 3D y perfil ADC/PK.",
        default_size: [560.0, 620.0],
        default_offset: [136.0, 88.0],
        accent_rgb: [99, 102, 241],
    },
    MiniAppMeta {
        id: MiniAppId::RnaStudio,
        short_label: "🧫 RNA · siRNA/ASO",
        window_title: "🧫 RNA Studio · Plegado ncRNA/mRNA y Diseñador siRNA / ASO",
        what_it_does: "Plegado 2D Zuker MFE, G-cuádruplex, TLR7/8, LNP y diseñador `design-oligo` (tiling de mRNA para siRNA 21 nt y ASO gapmer 20 nt).",
        when_to_use: "Clave para silenciar Master Regulators 'undruggable' (factores de transcripción sin bolsillo) o auditar mRNA/riboswitches.",
        io_summary: "Secuencia mRNA / FASTA → candidatos siRNA/ASO rankeados + receta química 2'-OMe/2'-F/MOE/PS/GalNAc.",
        default_size: [640.0, 660.0],
        default_offset: [176.0, 96.0],
        accent_rgb: [236, 72, 153],
    },
    MiniAppMeta {
        id: MiniAppId::ProteinDesignLab,
        short_label: "🧪 Diseño Proteínas",
        window_title: "🧪 Laboratorio de Diseño de Proteínas · Mutagénesis · MPNN · De Novo · PPI",
        what_it_does: "Mutagénesis puntual 3D, esculpido en vivo (Shift+arrastrar), ProteinMPNN/LigandMPNN (local o Colab), De Novo (RFdiffusion) y PPI Docking.",
        when_to_use: "Para rediseñar afinidad/estabilidad de una proteína o generar binders *de novo* y transferirlos a GeneCraft.",
        io_summary: "Esqueleto PDB + hotspots → variantes `.fa`, bundles `craft-compute/1.0` y transferencia a GeneCraft.",
        default_size: [600.0, 650.0],
        default_offset: [216.0, 104.0],
        accent_rgb: [245, 158, 11],
    },
    MiniAppMeta {
        id: MiniAppId::PhysicsEnzymes,
        short_label: "⚡ Enzimas · Física · MD",
        window_title: "⚡ Enzimas, ΔΔG (DMS 20×L), Física (ANM/GB-SA/MD) y Cryo-EM",
        what_it_does: "Triadas catalíticas/metales, barrido mutacional 20×L ΔΔG_fold, modos normales ANM, solvatación GB/SA, MD OpenMM/Langevin y mapas Cryo-EM.",
        when_to_use: "Para validar estabilidad térmica/dinámica de mutantes, analizar trayectorias `.dcd`/`.xtc` o ajustar densidades `.mrc`.",
        io_summary: "PDB + trayectoria `.dcd`/`.xtc` o mapa `.mrc` → RMSD/RMSF/H-bonds, ΔΔG y trayectorias.",
        default_size: [600.0, 650.0],
        default_offset: [256.0, 112.0],
        accent_rgb: [234, 88, 12],
    },
    MiniAppMeta {
        id: MiniAppId::QualityCompare,
        short_label: "📊 Calidad · Rama · PAE",
        window_title: "📊 Calidad Estructural y Comparación · Ramachandran · Agregación · MSA / PAE",
        what_it_does: "Gráfico interactivo Ramachandran (φ/ψ), escaneo 3D de parches de agregación/rescate, alineamiento múltiple MSA sincronizado y mapa PAE 2D.",
        when_to_use: "Para auditar estructuras experimentales o modelos AlphaFold/Boltz-2 y mejorar solubilidad.",
        io_summary: "Uno o varios modelos PDB + PAE JSON → mapa interactivo enlazado al 3D y mutaciones de rescate.",
        default_size: [620.0, 660.0],
        default_offset: [296.0, 116.0],
        accent_rgb: [34, 197, 94],
    },
    MiniAppMeta {
        id: MiniAppId::MeasuresMedia,
        short_label: "📐 Medidas · Vídeo · Sym",
        window_title: "📐 Medidas 3D, Etiquetas, Morph/Películas, Simetría y Glicanos SNFG",
        what_it_does: "Distancias/ángulos/diedros por clic 3D, puentes H, etiquetas 2D/3D, barra de escala, Morph conformacional, GIF/MP4, ensamblaje biológico y glicanos.",
        when_to_use: "Para preparar figuras de artículo, vídeos explicativos o analizar simetría cristalográfica y glicosilación.",
        io_summary: "Estructura 3D → medidas en Å/°, PNG 4K, GIF/MP4, glTF y ensamblajes biológicos.",
        default_size: [560.0, 610.0],
        default_offset: [336.0, 120.0],
        accent_rgb: [59, 130, 246],
    },
    MiniAppMeta {
        id: MiniAppId::SuiteEvidence,
        short_label: "🔗 Suite · Evidencia",
        window_title: "🔗 Ecosistema CraftBio, Craft Link, Plugins WASM y Evidencia",
        what_it_does: "Conecta en vivo con DockCraft, ChemCraft, AdmetCraft y ArtCraft (Word/Deck/Grid), inspecciona plugins `.wasm` y muestra trazas de evidencia.",
        when_to_use: "Para enviar resultados a manuscritos/diapositivas o coordinar el resto de apps CraftBio.",
        io_summary: "Escena/informe activo → empuje Craft Link v1, bundles ArtCraft `.docx`/`.pptx`/`.xlsx` y HTML 3D.",
        default_size: [540.0, 560.0],
        default_offset: [376.0, 124.0],
        accent_rgb: [139, 92, 246],
    },
];

#[must_use]
pub fn mini_app_meta(id: MiniAppId) -> &'static MiniAppMeta {
    ALL_MINI_APPS
        .iter()
        .find(|m| m.id == id)
        .unwrap_or(&ALL_MINI_APPS[0])
}

/// Active sub-tab selection for compound mini-apps that unite related tools cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundSubTab {
    Primary,
    Secondary,
    Tertiary,
}

/// Manages open/expanded floating mini-app windows and detachable workspace panels.
#[derive(Debug, Clone)]
pub struct WorkspaceWindows {
    pub open_apps: BTreeSet<MiniAppId>,
    pub expanded_apps: BTreeSet<MiniAppId>,
    pub sub_tabs: BTreeMap<MiniAppId, CompoundSubTab>,
    /// Keep classic right sidebar hidden by default so 3D viewport is huge and mini-apps float freely.
    pub show_classic_right_panel: bool,
    /// Allow detaching the left Models/Styles panel or bottom Console panel as floating windows.
    pub left_panel_floating: bool,
    pub show_left_panel: bool,
    pub console_panel_floating: bool,
    pub show_console_panel: bool,
}

impl Default for WorkspaceWindows {
    fn default() -> Self {
        let mut open_apps = BTreeSet::new();
        // Start with the Docking & Pockets mini-app closed and Tutorials easy to launch (or open by default? Let's keep viewport clean on boot, with 1-click pill bar!).
        open_apps.insert(MiniAppId::Tutorials);
        Self {
            open_apps,
            expanded_apps: BTreeSet::new(),
            sub_tabs: BTreeMap::new(),
            show_classic_right_panel: false,
            left_panel_floating: false,
            show_left_panel: true,
            console_panel_floating: false,
            show_console_panel: true,
        }
    }
}

impl WorkspaceWindows {
    pub fn open(&mut self, id: MiniAppId) {
        self.open_apps.insert(id);
    }

    pub fn toggle(&mut self, id: MiniAppId) {
        if !self.open_apps.remove(&id) {
            self.open_apps.insert(id);
        }
    }

    pub fn toggle_expand(&mut self, id: MiniAppId) {
        if !self.expanded_apps.remove(&id) {
            self.expanded_apps.insert(id);
        }
    }

    #[must_use]
    pub fn sub_tab(&self, id: MiniAppId) -> CompoundSubTab {
        self.sub_tabs
            .get(&id)
            .copied()
            .unwrap_or(CompoundSubTab::Primary)
    }

    pub fn set_sub_tab(&mut self, id: MiniAppId, tab: CompoundSubTab) {
        self.sub_tabs.insert(id, tab);
    }
}

/// Paint a crisp, plain-Spanish educational banner at the top of every floating mini-application.
pub fn render_mini_app_header(
    ui: &mut egui::Ui,
    meta: &MiniAppMeta,
    is_expanded: bool,
) -> bool {
    let mut toggle_expand_clicked = false;
    let [r, g, b] = meta.accent_rgb;
    let accent = egui::Color32::from_rgb(r, g, b);
    let bg = egui::Color32::from_rgba_unmultiplied(r, g, b, 24);

    egui::Frame::group(ui.style())
        .fill(bg)
        .stroke(egui::Stroke::new(1.2_f32, accent))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.colored_label(accent, egui::RichText::new(meta.short_label).strong().size(13.5));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if is_expanded {
                        "🗗 Tamaño normal"
                    } else {
                        "🗖 Ampliar ventana"
                    };
                    if ui
                        .small_button(lbl)
                        .on_hover_text("Alterna entre tamaño normal y ventana ampliada (también puedes arrastrar y estirar cualquier borde)")
                        .clicked()
                    {
                        toggle_expand_clicked = true;
                    }
                });
            });
            ui.label(egui::RichText::new(meta.what_it_does).size(12.0));
            ui.small(format!("Cuándo usarla: {}", meta.when_to_use));
            ui.small(format!("Flujo I/O: {}", meta.io_summary));
        });
    ui.add_space(4.0);
    toggle_expand_clicked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_windows_tracks_open_and_expand_state_cleanly() {
        let mut ws = WorkspaceWindows::default();
        assert!(ws.open_apps.contains(&MiniAppId::Tutorials));
        assert!(!ws.show_classic_right_panel);
        ws.open(MiniAppId::DockingPockets);
        assert!(ws.open_apps.contains(&MiniAppId::DockingPockets));
        ws.toggle_expand(MiniAppId::DockingPockets);
        assert!(ws.expanded_apps.contains(&MiniAppId::DockingPockets));
        ws.toggle(MiniAppId::DockingPockets);
        assert!(!ws.open_apps.contains(&MiniAppId::DockingPockets));
    }
}
