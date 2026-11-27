//! Interactive In-App Guided Tutorials for BiomolCraft.
//!
//! Each tutorial walks the user step-by-step through a real biomolecular workflow inside the live
//! 3D viewport, explaining *what* the tool does, *what to inspect*, and providing a 1-click
//! "Ejecutar paso ahora" action that runs real BiomolCraft operations and opens the matching
//! floating mini-application.

use std::collections::BTreeSet;

use crate::miniapps::MiniAppId;

/// Concrete action triggered when the user clicks "Ejecutar este paso ahora" in a tutorial step.
#[derive(Debug, Clone)]
pub enum TutorialAction {
    /// Execute one or more BiomolCraft DSL commands in sequence.
    RunDsl(Vec<&'static str>),
    /// Open a specific floating mini-application and optionally run DSL commands.
    OpenMiniApp {
        app: MiniAppId,
        dsl: Vec<&'static str>,
    },
    /// Detect 3D binding pockets, snap & display the clickable 3D Docking GridBox, and open Docking mini-app.
    ShowDockingBoxAndPockets,
    /// Run a real live `design-oligo` siRNA demo on a MYC mRNA excerpt inside the RNA Studio mini-app.
    RunDemoOligoDesign,
    /// Open the live DockCraft desktop window with the active receptor + 3D GridBox.
    LaunchDockCraftWithBox,
}

/// One guided step inside an interactive tutorial track.
#[derive(Debug, Clone)]
pub struct TutorialStep {
    pub title: &'static str,
    pub objective: &'static str,
    pub what_to_look_at: &'static str,
    pub action_label: &'static str,
    pub action: TutorialAction,
    pub related_app: Option<MiniAppId>,
}

/// Complete multi-step interactive tutorial track.
#[derive(Debug, Clone)]
pub struct TutorialTrack {
    pub id: &'static str,
    pub title: &'static str,
    pub duration_min: u8,
    pub summary: &'static str,
    pub steps: Vec<TutorialStep>,
}

/// Runtime state of the Interactive Tutorials mini-app.
#[derive(Debug, Clone)]
pub struct TutorialState {
    pub active_track_idx: usize,
    pub active_step_idx: usize,
    pub completed_steps: BTreeSet<(usize, usize)>,
    pub last_feedback: String,
}

impl Default for TutorialState {
    fn default() -> Self {
        Self {
            active_track_idx: 0,
            active_step_idx: 0,
            completed_steps: BTreeSet::new(),
            last_feedback: "Selecciona un tutorial y pulsa '▶ Ejecutar este paso ahora' para aprender practicando en el visor 3D.".to_string(),
        }
    }
}

impl TutorialState {
    pub fn mark_completed(&mut self, track_idx: usize, step_idx: usize, feedback: String) {
        self.completed_steps.insert((track_idx, step_idx));
        self.last_feedback = feedback;
    }

    #[must_use]
    pub fn completed_in_track(&self, track_idx: usize, total_steps: usize) -> usize {
        (0..total_steps)
            .filter(|&s| self.completed_steps.contains(&(track_idx, s)))
            .count()
    }
}

/// Build the 5 curated interactive tutorials covering all BiomolCraft workflows.
#[must_use]
pub fn built_in_tutorials() -> Vec<TutorialTrack> {
    vec![
        TutorialTrack {
            id: "basics_3d",
            title: "1. Primeros pasos en 3D y Estilos de Publicación",
            duration_min: 3,
            summary: "Domina la cámara 3D, las representaciones (Cartoon, Superficie, Sticks), coloración por cadenas/hidrofobicidad, barra de escala y medidas.",
            steps: vec![
                TutorialStep {
                    title: "Centrar la estructura y aplicar estilo ChimeraX Soft",
                    objective: "Aplica iluminación de publicación con oclusión ambiental (SSAO), sombras suaves y representación Cartoon coloreada por cadena.",
                    what_to_look_at: "Observa en el visor central cómo se resaltan las hélices y láminas β. Arrastra con botón izquierdo para rotar y usa la rueda para hacer zoom.",
                    action_label: "▶ Aplicar estilo ChimeraX Soft y centrar",
                    action: TutorialAction::RunDsl(vec![
                        "preset chimerax_soft",
                        "show cartoon",
                        "color chain",
                        "reset",
                    ]),
                    related_app: None,
                },
                TutorialStep {
                    title: "Añadir barra de escala (Å) y leyenda de color",
                    objective: "Inserta una barra calibrada en Ångströms y cambia la coloración por hidrofobicidad para ver parches apolares.",
                    what_to_look_at: "Mira la esquina inferior derecha del visor (barra de 10 Å) y la escala de color en la esquina inferior izquierda.",
                    action_label: "▶ Colorear por lipofilicidad/hidrofobicidad + barra 10 Å",
                    action: TutorialAction::RunDsl(vec![
                        "color mlp",
                        "scalebar 10",
                        "key mlp",
                    ]),
                    related_app: Some(MiniAppId::MeasuresMedia),
                },
                TutorialStep {
                    title: "Abrir la mini-app de Medidas e interacciones 3D",
                    objective: "Abre la ventana flotante móvil de Medidas para calcular puentes de hidrógeno, choques estéricos o distancias haciendo clic en 2 átomos.",
                    what_to_look_at: "Puedes arrastrar la ventana por su barra superior y estirarla desde cualquier esquina, o pulsar '🗖 Ampliar'.",
                    action_label: "▶ Abrir Mini-App de Medidas y auditar H-bonds",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::MeasuresMedia,
                        dsl: vec!["hbonds", "color chain"],
                    },
                    related_app: Some(MiniAppId::MeasuresMedia),
                },
            ],
        },
        TutorialTrack {
            id: "pockets_dockcraft",
            title: "2. Bolsillos 3D, Caja de Selección y Puente a DockCraft",
            duration_min: 4,
            summary: "Aprende a detectar cavidades druggables con 14 rayos, ajustar la Caja de Docking 3D directamente en el visor y abrir DockCraft con un clic sobre la caja.",
            steps: vec![
                TutorialStep {
                    title: "Detectar bolsillos 3D y mostrar la Caja de Docking",
                    objective: "Ejecuta el detector geométrico de cavidades y ajusta automáticamente la Caja de Selección 3D (GridBox) sobre el bolsillo #1 más druggable.",
                    what_to_look_at: "Verás aparecer una caja 3D luminosa en cian/ámbar envolviendo el bolsillo en el visor 3D, junto con una etiqueta clicable encima de la caja.",
                    action_label: "▶ Detectar bolsillos y mostrar Caja 3D",
                    action: TutorialAction::ShowDockingBoxAndPockets,
                    related_app: Some(MiniAppId::DockingPockets),
                },
                TutorialStep {
                    title: "Ajustar tamaño y centro de la Caja 3D en tiempo real",
                    objective: "En la mini-app flotante 'Docking & Bolsillos 3D', mueve los controles CX/CY/CZ y SX/SY/SZ o selecciona otro bolsillo (#2, #3) para desplazar la caja en vivo.",
                    what_to_look_at: "La caja en el visor 3D se mueve y redimensiona al instante y muestra sus dimensiones exactas en Ångströms.",
                    action_label: "▶ Abrir/enfocar Mini-App Docking & Bolsillos",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::DockingPockets,
                        dsl: vec![],
                    },
                    related_app: Some(MiniAppId::DockingPockets),
                },
                TutorialStep {
                    title: "Abrir la ventana de DockCraft con la caja sincronizada",
                    objective: "Haz clic directamente sobre la Caja 3D en el visor (o en su botón flotante '📦 Abrir en DockCraft') para abrir la aplicación de escritorio DockCraft con el receptor y la caja exactamente precargados.",
                    what_to_look_at: "Se abrirá la ventana de DockCraft lista para cribado virtual, HYDE v2, PoseBusters o co-folding Boltz-2 sin reintroducir coordenadas.",
                    action_label: "▶ Abrir DockCraft ahora con esta Caja 3D",
                    action: TutorialAction::LaunchDockCraftWithBox,
                    related_app: Some(MiniAppId::DockingPockets),
                },
            ],
        },
        TutorialTrack {
            id: "biologics_qc",
            title: "3. Biológicos (mAb / VHH / ADC) y Calidad Estructural",
            duration_min: 4,
            summary: "Evalúa desarrollabilidad de anticuerpos (TAP/SAP), epítopos, calidad geométrica Ramachandran (φ/ψ) y rescate de parches de agregación superficial.",
            steps: vec![
                TutorialStep {
                    title: "Auditar Anticuerpo / VHH y desarrollabilidad",
                    objective: "Abre la mini-app flotante de Biológicos y analiza CDRs, parátopo/epítopo, parches hidrofóbicos y métricas TAP/SAP.",
                    what_to_look_at: "Fíjate en la cabecera didáctica de la mini-app: explica qué mide cada métrica y qué entradas/salidas genera.",
                    action_label: "▶ Abrir Mini-App Biológicos y ejecutar auditoría",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::BiologicsAbAdc,
                        dsl: vec!["module antibodies"],
                    },
                    related_app: Some(MiniAppId::BiologicsAbAdc),
                },
                TutorialStep {
                    title: "Gráfico interactivo de Ramachandran (φ/ψ) sincronizado",
                    objective: "Abre la mini-app de Calidad (puedes ampliarla con '🗖 Ampliar') y calcula los ángulos φ/ψ de toda la proteína.",
                    what_to_look_at: "Haz clic en cualquier punto rojo (outlier) del gráfico 2D para enfocar y seleccionar ese residuo automáticamente en el 3D.",
                    action_label: "▶ Abrir Mini-App Calidad y calcular Ramachandran",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::QualityCompare,
                        dsl: vec!["ramachandran"],
                    },
                    related_app: Some(MiniAppId::QualityCompare),
                },
                TutorialStep {
                    title: "Escanear agregación superficial 3D (Aggrescan3D-style)",
                    objective: "Identifica parches hidrofóbicos expuestos en la superficie que limitan la solubilidad o provocan agregación en biológicos.",
                    what_to_look_at: "Los residuos con mayor propensión a agregar aparecerán como botones clicables listos para simular mutaciones de rescate (→ D/E/K/R).",
                    action_label: "▶ Ejecutar escaneo 3D de agregación",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::QualityCompare,
                        dsl: vec!["aggregation static"],
                    },
                    related_app: Some(MiniAppId::QualityCompare),
                },
            ],
        },
        TutorialTrack {
            id: "rna_sirna_aso",
            title: "4. RNA Studio: Plegado 2D y Diseño de siRNA / ASO desde mRNA",
            duration_min: 4,
            summary: "Ideal para Master Regulators 'undruggable' (factores de transcripción sin bolsillo): diseña candidatos siRNA o ASO gapmer directamente desde la secuencia del mRNA.",
            steps: vec![
                TutorialStep {
                    title: "Abrir RNA Studio y plegar un riboswitch / siRNA",
                    objective: "Explora el plegado 2D Zuker MFE, detección de G-cuádruplex, motivos inmunogénicos TLR7/8 y formulación LNP.",
                    what_to_look_at: "La mini-app muestra MFE, porcentaje de pares, notación dot-bracket y relación molar lipídica N/P.",
                    action_label: "▶ Abrir Mini-App RNA Studio",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::RnaStudio,
                        dsl: vec![],
                    },
                    related_app: Some(MiniAppId::RnaStudio),
                },
                TutorialStep {
                    title: "Diseñar candidatos siRNA (21 nt) sobre mRNA de MYC",
                    objective: "Ejecuta el motor `design-oligo` haciendo tiling automático sobre un fragmento del mRNA de MYC con reglas Reynolds/Ui-Tei, accesibilidad local y receta química 2'-OMe/2'-F/PS + GalNAc.",
                    what_to_look_at: "Revisa la tabla rankeada de candidatos en la parte inferior de RNA Studio: cada fila incluye secuencia antisentido 5'→3', score, accesibilidad y patrón químico listo para encargar síntesis.",
                    action_label: "▶ Ejecutar diseño demo de siRNA sobre MYC",
                    action: TutorialAction::RunDemoOligoDesign,
                    related_app: Some(MiniAppId::RnaStudio),
                },
            ],
        },
        TutorialTrack {
            id: "protein_design_physics",
            title: "5. Enzimas, ΔΔG (DMS), Diseño de Proteínas (MPNN) y Dinámica",
            duration_min: 4,
            summary: "Combina detección de sitios catalíticos, barrido mutacional 20×L, modos normales ANM, ProteinMPNN (local o Colab GPU) y entrega a GeneCraft.",
            steps: vec![
                TutorialStep {
                    title: "Detectar triadas catalíticas y túneles enzimáticos",
                    objective: "Abre la mini-app de Enzimas, Física y MD para localizar residuos catalíticos, metales y calcular barridos de estabilidad ΔΔG_fold.",
                    what_to_look_at: "Los residuos activos y metales se destacan en el 3D; puedes lanzar un barrido 20×L DMS completo desde la misma ventana.",
                    action_label: "▶ Abrir Mini-App Enzimas & Física",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::PhysicsEnzymes,
                        dsl: vec!["module enzymes"],
                    },
                    related_app: Some(MiniAppId::PhysicsEnzymes),
                },
                TutorialStep {
                    title: "Preparar campaña de Diseño de Proteínas (MPNN / De Novo)",
                    objective: "Abre la mini-app de Diseño de Proteínas & Mutagénesis para hacer mutagénesis puntual, esculpido 3D (Shift+arrastrar), ProteinMPNN o transferir candidatos a GeneCraft.",
                    what_to_look_at: "Comprueba el estado de las herramientas GPU locales/remotas y cómo emitir bundles blindados para Google Colab GPU.",
                    action_label: "▶ Abrir Mini-App Diseño de Proteínas",
                    action: TutorialAction::OpenMiniApp {
                        app: MiniAppId::ProteinDesignLab,
                        dsl: vec![],
                    },
                    related_app: Some(MiniAppId::ProteinDesignLab),
                },
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_tutorials_cover_five_tracks_with_non_empty_steps() {
        let tracks = built_in_tutorials();
        assert_eq!(tracks.len(), 5);
        for t in &tracks {
            assert!(!t.steps.is_empty(), "track {} has no steps", t.id);
        }
        let mut st = TutorialState::default();
        st.mark_completed(0, 0, "ok".to_string());
        assert_eq!(st.completed_in_track(0, tracks[0].steps.len()), 1);
    }

    #[test]
    fn every_tutorial_dsl_command_is_valid_in_biomol_script() {
        let mut app = crate::BiomolCraftApp::default();
        if app.session.active_molecule().is_none() {
            assert!(
                app.session
                    .execute_dsl("build helix AKLTYWDSGKVFHEQNR A")
                    .is_ok(),
                "failed to build demo helix for tutorial verification"
            );
        }
        for track in built_in_tutorials() {
            for step in &track.steps {
                let cmds: &[&str] = match &step.action {
                    TutorialAction::RunDsl(v) => v.as_slice(),
                    TutorialAction::OpenMiniApp { dsl, .. } => dsl.as_slice(),
                    TutorialAction::ShowDockingBoxAndPockets
                    | TutorialAction::RunDemoOligoDesign
                    | TutorialAction::LaunchDockCraftWithBox => &[],
                };
                for cmd in cmds {
                    assert!(
                        biomol_script::vet_dsl_for_sandbox(cmd).is_ok(),
                        "tutorial '{}' step '{}' uses non-sandbox-safe DSL: {cmd}",
                        track.id,
                        step.title
                    );
                    let res = app.session.execute_dsl(cmd);
                    assert!(
                        res.is_ok(),
                        "tutorial '{}' step '{}' DSL failed ({cmd}): {res:?}",
                        track.id,
                        step.title
                    );
                }
            }
        }
    }
}
