# BiomolCraft v1.3.0

**Pure-Rust Biomolecular 3D Visualization, Interactive Modeling, Hybrid GPU Physics & Modular Design Studio** — the self-contained flagship biomolecular hub of the **CraftBio** suite (Schrödinger Maestro / BioLuminate / OpenEye / UCSF ChimeraX / PyMOL replacement), aligned with **`storytold/craft-libs`** (`Craft Link v1` IPC + `craft-mcp-server`) and **`acs-foundry/craftbio-libs`**.

## Architecture & Built-In Loadable Modules (13-Crate Self-Contained Workspace)
- **Core Biomolecular 3D Engine (`craftbio-viewport`, `wgpu 30 + WGSL`):** GPU ray-cast sphere & capsule impostors, DSSP protein ribbons, **ncRNA/mRNA/DNA backbone ribbons + 3D base-pair rungs**, molecular surfaces colored by **3D ESP** / **3D SAP** / **pLDDT**, ChimeraX-style silhouettes, click-to-pick ray casting, interactive trajectory playback timeline (`.dcd` + multi-MODEL PDB), and deterministic headless **4K PNG** export.
- **Interactive 3D Modeling (`biomol-model`):** PyMOL-style Dunbrack rotamer mutagenesis with live steric clash discs & automatic repacking, ChimeraX-style Smith-Waterman + Kabsch iterative MatchMaker alignment, ISOLDE-lite local MM energy minimization, and transactional Undo/Redo.
- **Hybrid 2-Tier Biomolecular Physics (`biomol-physics`):**
  - **Tier 1 (Pure Rust, `0` external deps):** Anisotropic Network Model (**ANM**) normal modes + hinge detection + 3D porcupine arrows + animation frames, Still **GB/SA** solvation + 3D dipole moment + interface `ΔG_bind`, and local Langevin MD.
  - **Tier 2 (Opt-In GPU OpenMM CUDA + `GFN2-xTB`):** Live OpenMM CUDA MD for proteins, antibodies/VHH, enzymes, and RNA/ncRNA exporting binary `.dcd` trajectories loaded 1:1 back into `BiomolCraft`.
- **Self-Contained Biomolecular Design Modules (`biomol-modules`, `bio-*`, `biomol-rna`, `biomol-enzyme`):**
  - **Antibodies & VHH (`bio-core` / `bio-develop` / `bio-interface`):** IMGT/Kabat CDR1–3, VHH hallmarks, germline humanization, TAP 5-metric developability, 3D SAP, HLA-DRB1 immunogenicity, PPI ΔBSA, and computational Ala-Scan hotspots painted directly in 3D.
  - **ncRNA, mRNA, siRNA & Riboswitches (`biomol-rna`):** Deterministic Zuker-style MFE 2D RNA folding over an in-house stacking model (not the Turner-2004 parameter set; the kcal/mol values are an internal scale and are not comparable with RNAfold), G-quadruplex & TLR7/8/`m1Ψ` audit, LNP molar calculator, 2D SVG base-pair arc diagrams, and 2D↔3D crystal concordance.
  - **Enzymes & Protein Engineering (`biomol-enzyme`):** Catalytic triads/dyads, metal/cofactor coordination spheres, ray-marched **3D translucent substrate access tunnels**, thermostabilizing disulfide bridge design, and `ΔΔG_fold`.
  - **ADCs & Biologics PK/TMDD (`bio-adc` / `bio-engine`):** 3D solvent-accessible surface conjugation site mapping + live `AdmetCraft` payload audit + 84-day Minimal-PBPK/FcRn/TMDD simulation.
  - **Unified Protein Design (`biomol-modules::protein_design`):** Offline DBTL campaign planner for enzymes, antibodies, binders and other proteins; stages redesign/de novo routes, reuses the local ProteinMPNN bridge when available, emits canonical-residue FASTA plus `biomolcraft.protein-design-transfer.v1` records for Craft Link handoff, and states prediction/error limits explicitly.
- **Craft Link v1 Inter-App IPC (`storytold/craft-libs::craft-ipc`) & MCP (`craft-mcp-server`):** Live authenticated local Unix-socket scene & trajectory sync with `DockCraft`, `ChemCraft`, `AdmetCraft`, and ArtCraft apps + **30 hardened MCP tools** (including live PNG viewport rendering!).

## Quick Start
```bash
cargo build --release --workspace
./target/release/biomolcraft-cli inspect --pdb 1Y26.pdb
./target/release/biomolcraft-cli anm --pdb 1N8Z.pdb --mode 1 --out-png 1n8z_anm.png
./target/release/biomolcraft-cli enzyme --pdb 1KE6.pdb --out-png 1ke6_tunnels.png
./target/release/biomolcraft-cli md --pdb 5JDS.pdb --engine openmm --platform CUDA
./target/release/biomolcraft-cli protein-design --pdb design.pdb --goal enzyme --strategy redesign --chains A --hotspots A55,A57 --out-dir ./design_out --json
# Reuse local design-seq reports (repeat for multiple seeds), add external metrics,
# and push the first candidate's evidence-bearing transfer JSON to GeneCraft:
./target/release/biomolcraft-cli protein-design --pdb design.pdb --goal binder --strategy de_novo \
  --chains A --report-json ./mpnn_seed1.json --report-json ./mpnn_seed2.json \
  --evidence-json ./external_metrics.json --push-genecraft
./target/release/biomolcraft
```

The Protein Design module never downloads weights or launches wet-lab work. When no local
`$CRAFT_DATA_DIR/envs/proteindesign` runtime is present, it writes the campaign plan and a README
of commands; supply `--report-json` from `design-seq` to produce FASTA/transfer artifacts. The
candidate FASTA contains canonical residues only and is a computational hypothesis, not a
validated protein.

Every candidate also carries an **evidence ledger** (`evidence.json` / `evidence.md`, schema
`biomolcraft.protein-design-evidence.v1`):

- **Internal controls:** native sequence reference, seeded composition-preserving decoys and
  cross-seed score spread. Percentiles are relative to this pool, not calibrated across targets.
- **Two confidence axes:** fold and functional plausibility are reported separately, each with an
  explicit `not_a_measurement_of` boundary. Without external metrics the functional axis is
  `insufficient` and the verdict is `insufficient_evidence`.
- **Traceable items:** every number records `computed | predicted | literature | user_input`,
  its tool/source and an interpretation. `--evidence-json` accepts an array of
  `{candidate_id, metric, value, status, source, interpretation}` (e.g. `plddt`, `theozyme_rmsd`,
  `bsa`, `ddg`).
- **Falsifiers and residual risks:** each candidate states what would overturn its rank, so the
  shortlist is a testable hypothesis rather than a verdict.

`--push-genecraft` sends the transfer **JSON** (with the ledger) instead of bare FASTA; GeneCraft
shows the compact confidence summary as canvas provenance and still applies its own
ComplianceGate at compile/handoff time.

## License & Trademarks
Dual-licensed under `MIT` or `Apache-2.0`.

*All third-party product and software names (including Schrödinger Maestro, BioLuminate, OpenEye, UCSF ChimeraX, PyMOL, OpenMM, ProteinMPNN, RFdiffusion, Boltz-2, and Chai-1) are trademarks or registered trademarks of their respective owners; BiomolCraft is an independent clean-room project with no affiliation or endorsement.*
