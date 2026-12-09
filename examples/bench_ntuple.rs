//! Pure-Rust CLI benchmark and reference validator for ROOT kinematic ntuples
//! and CMS NanoAOD files using `hep-rjr`'s optional `root` and `rayon` features.
//!
//! Usage:
//! ```text
//! cargo run --release --features root,rayon --example bench_ntuple -- \
//!     [--tol <rel_tol>] [--tie-tol <rel_tol>] [--max-jets <n>] \
//!     [--lenient] [--strict-ties] <file.root> [tree_name]
//! ```

#![forbid(unsafe_code)]

#[cfg(not(feature = "root"))]
fn main() {
    eprintln!(
        "examples/bench_ntuple requires the `root` feature.\n\
         Run with: cargo run --release --features root,rayon --example bench_ntuple -- <file.root> [tree_name]"
    );
    std::process::exit(2);
}

#[cfg(feature = "root")]
fn main() {
    if let Err(err) = validator::run() {
        eprintln!("bench_ntuple: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "root")]
mod validator {
    use std::env;
    use std::path::Path;
    use std::time::Instant;

    use hep_columns::Jagged;
    use hep_rjr::isr::MAX_JETS;
    use hep_rjr::root::{read_nanoaod_range_with_selection, read_ntuple_file, NanoAodSelection};
    use hep_root::source::LocalFile;
    use hep_root::RootFile;

    const DEFAULT_TOL: f64 = 1e-5;
    const DEFAULT_TIE_TOL: f64 = 1e-9;

    #[derive(Debug, Clone, PartialEq)]
    struct CliConfig {
        path: String,
        tree_name: Option<String>,
        tol: f64,
        tie_tol: f64,
        max_jets: Option<usize>,
        lenient: bool,
        strict_ties: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct ScalarStats {
        checked: usize,
        exact_bits: usize,
        within_tol: usize,
        max_abs: f64,
        max_rel: f64,
    }

    impl ScalarStats {
        fn failures(self) -> usize {
            self.checked - self.within_tol
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct AbSwapBreakdown {
        tie_flips: usize,
        non_tie_swaps: usize,
        other_mismatches: usize,
    }

    impl AbSwapBreakdown {
        fn failures(self, strict_ties: bool) -> usize {
            if strict_ties {
                self.tie_flips + self.non_tie_swaps + self.other_mismatches
            } else {
                self.non_tie_swaps + self.other_mismatches
            }
        }
    }

    fn usage() -> &'static str {
        "Usage: bench_ntuple [--tol <rel_tol>] [--tie-tol <rel_tol>] [--max-jets <n>] [--lenient] [--strict-ties] <file.root> [tree_name]"
    }

    fn parse_args<I>(args: I) -> Result<Option<CliConfig>, String>
    where
        I: IntoIterator<Item = String>,
    {
        let mut tol = DEFAULT_TOL;
        let mut tie_tol = DEFAULT_TIE_TOL;
        let mut max_jets = Some(MAX_JETS);
        let mut lenient = false;
        let mut strict_ties = false;
        let mut positional = Vec::new();

        let mut iter = args.into_iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "-h" | "--help" => return Ok(None),
                "--tol" => {
                    let raw = iter
                        .next()
                        .ok_or_else(|| "--tol requires a numeric argument".to_string())?;
                    tol = raw
                        .parse::<f64>()
                        .map_err(|_| format!("invalid --tol value '{raw}'"))?;
                    if !tol.is_finite() || tol < 0.0 {
                        return Err(format!("--tol must be finite and >= 0 (got {tol})"));
                    }
                }
                "--tie-tol" => {
                    let raw = iter
                        .next()
                        .ok_or_else(|| "--tie-tol requires a numeric argument".to_string())?;
                    tie_tol = raw
                        .parse::<f64>()
                        .map_err(|_| format!("invalid --tie-tol value '{raw}'"))?;
                    if !tie_tol.is_finite() || tie_tol < 0.0 {
                        return Err(format!("--tie-tol must be finite and >= 0 (got {tie_tol})"));
                    }
                }
                "--max-jets" => {
                    let raw = iter
                        .next()
                        .ok_or_else(|| "--max-jets requires an integer or 'none'".to_string())?;
                    if raw.eq_ignore_ascii_case("none") {
                        max_jets = None;
                    } else {
                        let cap = raw
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --max-jets value '{raw}'"))?;
                        max_jets = Some(cap);
                    }
                }
                "--lenient" => lenient = true,
                "--strict-ties" => strict_ties = true,
                other if other.starts_with('-') => {
                    return Err(format!("unknown flag '{other}'\n{}", usage()));
                }
                pos => positional.push(pos.to_string()),
            }
        }

        if positional.is_empty() || positional.len() > 2 {
            return Err(usage().to_string());
        }

        let mut pos_iter = positional.into_iter();
        let path = pos_iter.next().unwrap();
        let tree_name = pos_iter.next();
        Ok(Some(CliConfig {
            path,
            tree_name,
            tol,
            tie_tol,
            max_jets,
            lenient,
            strict_ties,
        }))
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = match parse_args(env::args().skip(1)) {
            Ok(Some(cfg)) => cfg,
            Ok(None) => {
                println!("{}", usage());
                return Ok(());
            }
            Err(msg) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
        };

        let path = Path::new(&cfg.path);
        let (tree_name, is_nanoaod) = inspect_tree(path, cfg.tree_name)?;

        println!("Input file : {}", path.display());
        println!(
            "Tree       : {tree_name} ({})",
            if is_nanoaod {
                "CMS NanoAOD"
            } else {
                "kinematic ntuple"
            }
        );
        println!(
            "Validation : rel_tol={:.1e}, tie_tol={:.1e}, strict_ties={}, lenient={}",
            cfg.tol, cfg.tie_tol, cfg.strict_ties, cfg.lenient
        );

        let t_read0 = Instant::now();
        let batch = if is_nanoaod {
            let rf = RootFile::open(LocalFile::open(path)?)?;
            let entries = u64::try_from(rf.tree(&tree_name)?.entries)?;
            let selection = NanoAodSelection {
                max_jets: cfg.max_jets,
                ..NanoAodSelection::default()
            };
            read_nanoaod_range_with_selection(&rf, &tree_name, 0, entries, selection)?
        } else {
            read_ntuple_file(path, &tree_name)?
        };
        let read_secs = t_read0.elapsed().as_secs_f64();
        let n_total = batch.len();
        let jets_view = batch.try_jets_view()?;
        let leps_view = batch.try_leptons_view()?;
        let n_zero_jet = (0..n_total)
            .filter(|&ev| jets_view.pt().event(ev).is_empty())
            .count();
        let n_lt2_lep = (0..n_total)
            .filter(|&ev| leps_view.pt().event(ev).len() < 2)
            .count();

        println!(
            "Loaded     : {n_total} entries in {read_secs:.3} s ({n_zero_jet} with Njet==0, {n_lt2_lep} with Nlep<2)"
        );

        // ---- t = 0: JetsLeps_ISR ----
        let t0_seq_start = Instant::now();
        let t0 = if cfg.lenient {
            batch.solve_jets_leps_isr_lenient()?
        } else {
            batch.solve_jets_leps_isr()?
        };
        let t0_seq_secs = t0_seq_start.elapsed().as_secs_f64();
        let t0_valid = t0.valid_count();

        println!();
        println!("=== Performance ===");
        println!(
            "t = 0 JetsLeps_ISR (1 thread) : {:.4} s  ({t0_valid} valid / {n_total} total; {:.0} valid ev/s)",
            t0_seq_secs,
            t0_valid as f64 / t0_seq_secs.max(1e-9)
        );

        #[cfg(feature = "rayon")]
        {
            let t0_par_start = Instant::now();
            let t0_par = if cfg.lenient {
                batch.solve_jets_leps_isr_par_lenient()?
            } else {
                batch.solve_jets_leps_isr_par()?
            };
            let t0_par_secs = t0_par_start.elapsed().as_secs_f64();
            assert_eq!(
                t0, t0_par,
                "t = 0 JetsLeps_ISR serial vs Rayon bitwise mismatch across output columns"
            );
            println!(
                "t = 0 JetsLeps_ISR (Rayon)    : {:.4} s  ({:.2}x speedup; {:.0} valid ev/s; bitwise exact: true across all columns)",
                t0_par_secs,
                t0_seq_secs / t0_par_secs.max(1e-9),
                t0_valid as f64 / t0_par_secs.max(1e-9)
            );
        }

        // ---- t = 1: Leps_ISR (*_LEP) ----
        let t1_seq_start = Instant::now();
        let t1 = if cfg.lenient {
            batch.solve_leps_isr_lenient()?
        } else {
            batch.solve_leps_isr()?
        };
        let t1_seq_secs = t1_seq_start.elapsed().as_secs_f64();
        let t1_valid = t1.valid_count();
        println!(
            "t = 1 Leps_ISR     (1 thread) : {:.4} s  ({t1_valid} valid / {n_total} total; {:.0} valid ev/s)",
            t1_seq_secs,
            t1_valid as f64 / t1_seq_secs.max(1e-9)
        );

        #[cfg(feature = "rayon")]
        {
            let t1_par_start = Instant::now();
            let t1_par = if cfg.lenient {
                batch.solve_leps_isr_par_lenient()?
            } else {
                batch.solve_leps_isr_par()?
            };
            let t1_par_secs = t1_par_start.elapsed().as_secs_f64();
            assert_eq!(
                t1, t1_par,
                "t = 1 Leps_ISR serial vs Rayon bitwise mismatch across output columns"
            );
            println!(
                "t = 1 Leps_ISR     (Rayon)    : {:.4} s  ({:.2}x speedup; {:.0} valid ev/s; bitwise exact: true across all columns)",
                t1_par_secs,
                t1_seq_secs / t1_par_secs.max(1e-9),
                t1_valid as f64 / t1_par_secs.max(1e-9)
            );
        }

        if let Some(ref_err) = batch.reference_error.as_ref() {
            return Err(format!("optional reference branches failed to decode: {ref_err}").into());
        }

        let Some(refs) = batch.reference.as_ref() else {
            println!("\nNo stored RJR reference branches found in tree '{tree_name}'.");
            return Ok(());
        };

        let mut failed_columns: Vec<String> = Vec::new();

        // Determine comparable t=0 events:
        //   - t0.valid[ev] (Njet >= 1 and non-empty S)
        //   - if index_jet_ISR is stored, non-empty and unmerged jet count matches stored jet count
        let mut t0_rows = Vec::with_capacity(n_total);
        let mut t0_merged_skipped = 0usize;
        let mut t0_empty_ref_skipped = 0usize;
        for (ev, &is_valid) in t0.valid.iter().enumerate().take(n_total) {
            if !is_valid {
                continue;
            }
            if let (Some(ref_isr), Some(ref_s)) =
                (refs.index_jet_isr.as_ref(), refs.index_jet_s.as_ref())
            {
                if ref_isr.event(ev).is_empty() {
                    t0_empty_ref_skipped += 1;
                    continue;
                }
                let stored_nj = ref_isr.event(ev).len() + ref_s.event(ev).len();
                if stored_nj != jets_view.pt().event(ev).len() {
                    t0_merged_skipped += 1;
                    continue;
                }
            }
            t0_rows.push(ev);
        }

        println!();
        println!(
            "=== t = 0 (JetsLeps_ISR) Reference Comparison ({} compared; {} Njet==0, {} empty-ref, {} merged) ===",
            t0_rows.len(),
            n_zero_jet,
            t0_empty_ref_skipped,
            t0_merged_skipped
        );
        print_scalar_header(cfg.tol);

        check_scalar(
            "PTISR",
            &t0_rows,
            &t0.pt_isr,
            refs.pt_isr.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "RISR",
            &t0_rows,
            &t0.r_isr,
            refs.r_isr.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "Mperp",
            &t0_rows,
            &t0.m_perp,
            refs.m_perp.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "gammaT",
            &t0_rows,
            &t0.gamma_t,
            refs.gamma_t.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "PTCM",
            &t0_rows,
            &t0.pt_cm,
            refs.pt_cm.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "PzCM",
            &t0_rows,
            &t0.pz_cm,
            refs.pz_cm.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "dphiCMI",
            &t0_rows,
            &t0.dphi_cm_i,
            refs.dphi_cm_i.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "dphiMET_V",
            &t0_rows,
            &t0.dphi_met_v,
            refs.dphi_met_v.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );
        check_scalar(
            "lephad_E_ratio",
            &t0_rows,
            &t0.lephad_e_ratio,
            refs.lephad_e_ratio.as_deref(),
            cfg.tol,
            &mut failed_columns,
        );

        let t0_near_tie = |ev: usize| -> bool {
            is_near_tie(t0.m_va[ev], t0.m_vb[ev], cfg.tie_tol)
                || is_near_tie(t0.m_x2a[ev], t0.m_x2b[ev], cfg.tie_tol)
        };

        println!();
        print_discrete_header();
        check_bool(
            "leadSjet_Pt45",
            &t0_rows,
            &t0.lead_sjet_pt45,
            refs.lead_sjet_pt45.as_deref(),
            &mut failed_columns,
        );
        check_u32_vs_i32(
            "Njet_ISR",
            &t0_rows,
            &t0.n_jet_isr,
            refs.n_jet_isr.as_deref(),
            &mut failed_columns,
        );
        check_u32_vs_i32(
            "Njet_S",
            &t0_rows,
            &t0.n_jet_s,
            refs.n_jet_s.as_deref(),
            &mut failed_columns,
        );
        check_u32_ab_pair(
            ("Njet_a", "Njet_b"),
            &t0_rows,
            (&t0.n_jet_a, &t0.n_jet_b),
            (refs.n_jet_a.as_deref(), refs.n_jet_b.as_deref()),
            t0_near_tie,
            cfg.tie_tol,
            cfg.strict_ties,
            &mut failed_columns,
        );
        check_u32_vs_i32(
            "Nbjet_ISR",
            &t0_rows,
            &t0.n_bjet_isr,
            refs.n_bjet_isr.as_deref(),
            &mut failed_columns,
        );
        check_u32_vs_i32(
            "Nbjet_S",
            &t0_rows,
            &t0.n_bjet_s,
            refs.n_bjet_s.as_deref(),
            &mut failed_columns,
        );
        check_u32_ab_pair(
            ("Nbjet_a", "Nbjet_b"),
            &t0_rows,
            (&t0.n_bjet_a, &t0.n_bjet_b),
            (refs.n_bjet_a.as_deref(), refs.n_bjet_b.as_deref()),
            t0_near_tie,
            cfg.tie_tol,
            cfg.strict_ties,
            &mut failed_columns,
        );
        check_u32_vs_i32(
            "Nlep_S",
            &t0_rows,
            &t0.n_lep_s,
            refs.n_lep_s.as_deref(),
            &mut failed_columns,
        );
        check_u32_ab_pair(
            ("Nlep_a", "Nlep_b"),
            &t0_rows,
            (&t0.n_lep_a, &t0.n_lep_b),
            (refs.n_lep_a.as_deref(), refs.n_lep_b.as_deref()),
            t0_near_tie,
            cfg.tie_tol,
            cfg.strict_ties,
            &mut failed_columns,
        );
        check_jagged(
            "index_jet_ISR",
            &t0_rows,
            &t0.index_jet_isr,
            refs.index_jet_isr.as_ref(),
            &mut failed_columns,
        );
        check_jagged(
            "index_jet_S",
            &t0_rows,
            &t0.index_jet_s,
            refs.index_jet_s.as_ref(),
            &mut failed_columns,
        );
        check_jagged_ab_pair(
            ("index_jet_a", "index_jet_b"),
            &t0_rows,
            (&t0.index_jet_a, &t0.index_jet_b),
            (refs.index_jet_a.as_ref(), refs.index_jet_b.as_ref()),
            t0_near_tie,
            cfg.tie_tol,
            cfg.strict_ties,
            &mut failed_columns,
        );
        check_jagged(
            "index_lep_S",
            &t0_rows,
            &t0.index_lep_s,
            refs.index_lep_s.as_ref(),
            &mut failed_columns,
        );
        check_jagged_ab_pair(
            ("index_lep_a", "index_lep_b"),
            &t0_rows,
            (&t0.index_lep_a, &t0.index_lep_b),
            (refs.index_lep_a.as_ref(), refs.index_lep_b.as_ref()),
            t0_near_tie,
            cfg.tie_tol,
            cfg.strict_ties,
            &mut failed_columns,
        );

        // ---- t = 1 (*_LEP) comparison when present ----
        if let Some(ref_ptisr_lep) = refs.pt_isr_lep.as_deref() {
            let t1_rows: Vec<usize> = (0..n_total)
                .filter(|&ev| t1.valid[ev] && ref_ptisr_lep[ev] > 0.0)
                .collect();
            println!();
            println!(
                "=== t = 1 (Leps_ISR / *_LEP) Reference Comparison ({} compared) ===",
                t1_rows.len()
            );
            print_scalar_header(cfg.tol);

            check_scalar(
                "PTISR_LEP",
                &t1_rows,
                &t1.pt_isr,
                refs.pt_isr_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "RISR_LEP",
                &t1_rows,
                &t1.r_isr,
                refs.r_isr_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "Mperp_LEP",
                &t1_rows,
                &t1.m_perp,
                refs.m_perp_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "gammaT_LEP",
                &t1_rows,
                &t1.gamma_t,
                refs.gamma_t_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "PTCM_LEP",
                &t1_rows,
                &t1.pt_cm,
                refs.pt_cm_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "PzCM_LEP",
                &t1_rows,
                &t1.pz_cm,
                refs.pz_cm_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "dphiCMI_LEP",
                &t1_rows,
                &t1.dphi_cm_i,
                refs.dphi_cm_i_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "dphiMET_V_LEP",
                &t1_rows,
                &t1.dphi_met_v,
                refs.dphi_met_v_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MS_LEP",
                &t1_rows,
                &t1.m_s,
                refs.m_s_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MPa_LEP",
                &t1_rows,
                &t1.m_pa,
                refs.m_pa_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MPb_LEP",
                &t1_rows,
                &t1.m_pb,
                refs.m_pb_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MVa_LEP",
                &t1_rows,
                &t1.m_va,
                refs.m_va_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MVb_LEP",
                &t1_rows,
                &t1.m_vb,
                refs.m_vb_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MaRatio_LEP",
                &t1_rows,
                &t1.m_a_ratio,
                refs.m_a_ratio_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MbRatio_LEP",
                &t1_rows,
                &t1.m_b_ratio,
                refs.m_b_ratio_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "MQV_LEP",
                &t1_rows,
                &t1.m_qv,
                refs.m_qv_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "gammaV_LEP",
                &t1_rows,
                &t1.gamma_v,
                refs.gamma_v_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "Mperp0_LEP",
                &t1_rows,
                &t1.m_perp0,
                refs.m_perp0_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );
            check_scalar(
                "gammaT0_LEP",
                &t1_rows,
                &t1.gamma_t0,
                refs.gamma_t0_lep.as_deref(),
                cfg.tol,
                &mut failed_columns,
            );

            let t1_near_tie = |ev: usize| -> bool {
                is_near_tie(t1.m_va[ev], t1.m_vb[ev], cfg.tie_tol)
                    || is_near_tie(t1.m_pa[ev], t1.m_pb[ev], cfg.tie_tol)
            };

            println!();
            print_discrete_header();
            check_u32_ab_pair(
                ("Nlep_a_LEP", "Nlep_b_LEP"),
                &t1_rows,
                (&t1.n_lep_a, &t1.n_lep_b),
                (refs.n_lep_a_lep.as_deref(), refs.n_lep_b_lep.as_deref()),
                t1_near_tie,
                cfg.tie_tol,
                cfg.strict_ties,
                &mut failed_columns,
            );
            check_jagged_ab_pair(
                ("index_lep_a_LEP", "index_lep_b_LEP"),
                &t1_rows,
                (&t1.index_lep_a, &t1.index_lep_b),
                (refs.index_lep_a_lep.as_ref(), refs.index_lep_b_lep.as_ref()),
                t1_near_tie,
                cfg.tie_tol,
                cfg.strict_ties,
                &mut failed_columns,
            );
        }

        if !failed_columns.is_empty() {
            return Err(format!(
                "validation failed on {} column(s): {}",
                failed_columns.len(),
                failed_columns.join(", ")
            )
            .into());
        }

        println!("\nValidation PASSED across all checked columns.");
        Ok(())
    }

    fn inspect_tree(
        path: &Path,
        requested: Option<String>,
    ) -> Result<(String, bool), Box<dyn std::error::Error>> {
        let rf = RootFile::open(LocalFile::open(path)?)?;
        let name = match requested {
            Some(n) => n,
            None => {
                let names: Vec<String> = rf
                    .keys()
                    .iter()
                    .filter(|k| hep_root::file::is_tree(&k.class_name))
                    .map(|k| k.name.clone())
                    .collect();
                if names.iter().any(|n| n == "Events") {
                    "Events".to_string()
                } else {
                    names
                        .into_iter()
                        .find(|n| {
                            !matches!(
                                n.as_str(),
                                "EventCount" | "Runs" | "LuminosityBlocks" | "MetaData"
                            )
                        })
                        .ok_or("no TTree found in ROOT file")?
                }
            }
        };
        let tree = rf.tree(&name)?;
        let is_nanoaod = tree.branch("Jet_pt").is_some() && tree.branch("PT_jet").is_none();
        Ok((name, is_nanoaod))
    }

    fn print_scalar_header(tol: f64) {
        let tol_label = format!("Within {tol:.0e}");
        println!(
            "{:<18} {:>8} {:>14} {:>14} {:>14} {:>14}",
            "Branch", "Checked", "Exact (0 ULP)", tol_label, "Max |diff|", "Max rel diff"
        );
        println!(
            "{:-<18} {:-<8} {:-<14} {:-<14} {:-<14} {:-<14}",
            "", "", "", "", "", ""
        );
    }

    fn print_discrete_header() {
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            "Discrete branch", "Checked", "Exact", "Mismatches"
        );
        println!("{:-<18} {:-<8} {:-<10} {:-<14}", "", "", "", "");
    }

    fn is_near_tie(a: f64, b: f64, tie_tol: f64) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        let diff = (a - b).abs();
        let scale = a.abs().max(b.abs()).max(1e-12);
        diff <= tie_tol * scale
    }

    fn compare_scalar(rows: &[usize], got: &[f64], want: &[f64], tol: f64) -> ScalarStats {
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut exact_bits = 0usize;
        let mut within_tol = 0usize;
        for &ev in rows {
            let g = got[ev];
            let w = want[ev];
            if g.to_bits() == w.to_bits() {
                exact_bits += 1;
            }
            if g.is_nan() && w.is_nan() {
                within_tol += 1;
                continue;
            }
            if !g.is_finite() || !w.is_finite() {
                if g == w {
                    within_tol += 1;
                } else {
                    max_abs = f64::NAN;
                    max_rel = f64::NAN;
                }
                continue;
            }
            let abs = (g - w).abs();
            let rel = abs / w.abs().max(1.0);
            if rel <= tol {
                within_tol += 1;
            }
            if abs > max_abs {
                max_abs = abs;
            }
            if rel > max_rel {
                max_rel = rel;
            }
        }
        ScalarStats {
            checked: rows.len(),
            exact_bits,
            within_tol,
            max_abs,
            max_rel,
        }
    }

    fn check_scalar(
        name: &str,
        rows: &[usize],
        got: &[f64],
        want: Option<&[f64]>,
        tol: f64,
        failed_columns: &mut Vec<String>,
    ) {
        let Some(want) = want else {
            return;
        };
        let stats = compare_scalar(rows, got, want, tol);
        println!(
            "{name:<18} {:>8} {:>14} {:>14} {:>14.3e} {:>14.3e}",
            stats.checked, stats.exact_bits, stats.within_tol, stats.max_abs, stats.max_rel
        );
        let failures = stats.failures();
        if failures > 0 {
            failed_columns.push(format!(
                "{name} ({failures}/{} failed, max_rel={:.3e})",
                stats.checked, stats.max_rel
            ));
        }
    }

    fn check_bool(
        name: &str,
        rows: &[usize],
        got: &[bool],
        want: Option<&[bool]>,
        failed_columns: &mut Vec<String>,
    ) {
        let Some(want) = want else {
            return;
        };
        let exact = rows.iter().filter(|&&ev| got[ev] == want[ev]).count();
        let mismatches = rows.len() - exact;
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            mismatches
        );
        if mismatches > 0 {
            failed_columns.push(format!("{name} ({mismatches} mismatches)"));
        }
    }

    fn check_u32_vs_i32(
        name: &str,
        rows: &[usize],
        got: &[u32],
        want: Option<&[i32]>,
        failed_columns: &mut Vec<String>,
    ) {
        let Some(want) = want else {
            return;
        };
        let exact = rows
            .iter()
            .filter(|&&ev| got[ev] as i32 == want[ev])
            .count();
        let mismatches = rows.len() - exact;
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            mismatches
        );
        if mismatches > 0 {
            failed_columns.push(format!("{name} ({mismatches} mismatches)"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_u32_ab_pair(
        names: (&str, &str),
        rows: &[usize],
        got: (&[u32], &[u32]),
        want: (Option<&[i32]>, Option<&[i32]>),
        near_tie: impl Fn(usize) -> bool,
        tie_tol: f64,
        strict_ties: bool,
        failed_columns: &mut Vec<String>,
    ) {
        let (Some(wa), Some(wb)) = want else {
            check_u32_vs_i32(names.0, rows, got.0, want.0, failed_columns);
            check_u32_vs_i32(names.1, rows, got.1, want.1, failed_columns);
            return;
        };
        let exact_a = rows
            .iter()
            .filter(|&&ev| got.0[ev] as i32 == wa[ev])
            .count();
        let exact_b = rows
            .iter()
            .filter(|&&ev| got.1[ev] as i32 == wb[ev])
            .count();
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            names.0,
            rows.len(),
            exact_a,
            rows.len() - exact_a
        );
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            names.1,
            rows.len(),
            exact_b,
            rows.len() - exact_b
        );

        let mut breakdown = AbSwapBreakdown::default();
        for &ev in rows {
            let ga = got.0[ev] as i32;
            let gb = got.1[ev] as i32;
            if ga != wa[ev] || gb != wb[ev] {
                if ga == wb[ev] && gb == wa[ev] {
                    if near_tie(ev) {
                        breakdown.tie_flips += 1;
                    } else {
                        breakdown.non_tie_swaps += 1;
                    }
                } else {
                    breakdown.other_mismatches += 1;
                }
            }
        }
        if breakdown.tie_flips > 0 || breakdown.non_tie_swaps > 0 || breakdown.other_mismatches > 0
        {
            println!(
                "  ({}/{} breakdown: {} near-tie a<->b flips (rel <= {:.1e}), {} non-tie a<->b swaps, {} other)",
                names.0,
                names.1,
                breakdown.tie_flips,
                tie_tol,
                breakdown.non_tie_swaps,
                breakdown.other_mismatches
            );
        }
        let failures = breakdown.failures(strict_ties);
        if failures > 0 {
            failed_columns.push(format!(
                "{}/{} ({} non-tie swaps, {} other, {} near-tie flips)",
                names.0,
                names.1,
                breakdown.non_tie_swaps,
                breakdown.other_mismatches,
                breakdown.tie_flips
            ));
        }
    }

    fn check_jagged(
        name: &str,
        rows: &[usize],
        got: &Jagged<i32>,
        want: Option<&Jagged<i32>>,
        failed_columns: &mut Vec<String>,
    ) {
        let Some(want) = want else {
            return;
        };
        let exact = rows
            .iter()
            .filter(|&&ev| got.event(ev) == want.event(ev))
            .count();
        let mismatches = rows.len() - exact;
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            mismatches
        );
        if mismatches > 0 {
            failed_columns.push(format!("{name} ({mismatches} mismatches)"));
        }
    }

    fn classify_jagged_ab_swaps(
        rows: &[usize],
        got_a: &Jagged<i32>,
        got_b: &Jagged<i32>,
        want_a: &Jagged<i32>,
        want_b: &Jagged<i32>,
        near_tie: impl Fn(usize) -> bool,
    ) -> AbSwapBreakdown {
        let mut breakdown = AbSwapBreakdown::default();
        for &ev in rows {
            let ga = got_a.event(ev);
            let gb = got_b.event(ev);
            let wa = want_a.event(ev);
            let wb = want_b.event(ev);
            if ga != wa || gb != wb {
                if ga == wb && gb == wa {
                    if near_tie(ev) {
                        breakdown.tie_flips += 1;
                    } else {
                        breakdown.non_tie_swaps += 1;
                    }
                } else {
                    breakdown.other_mismatches += 1;
                }
            }
        }
        breakdown
    }

    #[allow(clippy::too_many_arguments)]
    fn check_jagged_ab_pair(
        names: (&str, &str),
        rows: &[usize],
        got: (&Jagged<i32>, &Jagged<i32>),
        want: (Option<&Jagged<i32>>, Option<&Jagged<i32>>),
        near_tie: impl Fn(usize) -> bool,
        tie_tol: f64,
        strict_ties: bool,
        failed_columns: &mut Vec<String>,
    ) {
        let (Some(wa), Some(wb)) = want else {
            check_jagged(names.0, rows, got.0, want.0, failed_columns);
            check_jagged(names.1, rows, got.1, want.1, failed_columns);
            return;
        };
        let exact_a = rows
            .iter()
            .filter(|&&ev| got.0.event(ev) == wa.event(ev))
            .count();
        let exact_b = rows
            .iter()
            .filter(|&&ev| got.1.event(ev) == wb.event(ev))
            .count();
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            names.0,
            rows.len(),
            exact_a,
            rows.len() - exact_a
        );
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            names.1,
            rows.len(),
            exact_b,
            rows.len() - exact_b
        );

        let breakdown = classify_jagged_ab_swaps(rows, got.0, got.1, wa, wb, near_tie);
        if breakdown.tie_flips > 0 || breakdown.non_tie_swaps > 0 || breakdown.other_mismatches > 0
        {
            println!(
                "  ({}/{} breakdown: {} near-tie a<->b flips (rel <= {:.1e}), {} non-tie a<->b swaps, {} other)",
                names.0,
                names.1,
                breakdown.tie_flips,
                tie_tol,
                breakdown.non_tie_swaps,
                breakdown.other_mismatches
            );
        }
        let failures = breakdown.failures(strict_ties);
        if failures > 0 {
            failed_columns.push(format!(
                "{}/{} ({} non-tie swaps, {} other, {} near-tie flips)",
                names.0,
                names.1,
                breakdown.non_tie_swaps,
                breakdown.other_mismatches,
                breakdown.tie_flips
            ));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn scalar_comparison_reports_exact_bits_and_fails_on_tolerance_violation() {
            let rows = [0usize, 1, 2];
            let want = [100.0_f64, 0.5, 250.0];
            let got = [100.0_f64, 0.5 + 1e-7, 250.0 + 1e-2];

            let stats = compare_scalar(&rows, &got, &want, 1e-5);
            assert_eq!(stats.checked, 3);
            assert_eq!(stats.exact_bits, 1);
            assert_eq!(stats.within_tol, 2);
            assert_eq!(stats.failures(), 1);
            assert!((stats.max_abs - 1e-2).abs() < 1e-12);
            assert!((stats.max_rel - (1e-2 / 250.0)).abs() < 1e-15);

            // NaN vs finite must fail validation.
            let nan_stats = compare_scalar(&[0], &[f64::NAN], &[10.0], 1e-5);
            assert_eq!(nan_stats.failures(), 1);
            assert!(nan_stats.max_rel.is_nan());
        }

        #[test]
        fn ab_swap_classification_distinguishes_near_ties_from_non_tie_swaps() {
            // Event 0: near-tie masses (0.10566 vs 0.10566 + 1e-15) -> tie flip
            // Event 1: distinct masses (12.0 vs 25.0) with swapped a/b -> non-tie swap!
            // Event 2: non-swap mismatch -> other mismatch
            let got_a = Jagged {
                offsets: vec![0, 1, 2, 3],
                values: vec![1, 1, 0],
            };
            let got_b = Jagged {
                offsets: vec![0, 1, 2, 3],
                values: vec![0, 0, 2],
            };
            let want_a = Jagged {
                offsets: vec![0, 1, 2, 3],
                values: vec![0, 0, 0],
            };
            let want_b = Jagged {
                offsets: vec![0, 1, 2, 3],
                values: vec![1, 1, 1],
            };
            let m_va = [0.10566_f64, 12.0, 5.0];
            let m_vb = [0.10566_f64 + 1e-15, 25.0, 5.0];

            let b = classify_jagged_ab_swaps(&[0, 1, 2], &got_a, &got_b, &want_a, &want_b, |ev| {
                is_near_tie(m_va[ev], m_vb[ev], DEFAULT_TIE_TOL)
            });
            assert_eq!(b.tie_flips, 1);
            assert_eq!(b.non_tie_swaps, 1);
            assert_eq!(b.other_mismatches, 1);
            assert_eq!(b.failures(false), 2);
            assert_eq!(b.failures(true), 3);
        }

        #[test]
        fn cli_parser_supports_flags_and_rejects_bad_tol() {
            let cfg = parse_args(vec![
                "--tol".into(),
                "1e-12".into(),
                "--tie-tol".into(),
                "1e-11".into(),
                "--max-jets".into(),
                "12".into(),
                "--lenient".into(),
                "--strict-ties".into(),
                "sample.root".into(),
                "Events".into(),
            ])
            .unwrap()
            .unwrap();
            assert_eq!(cfg.tol, 1e-12);
            assert_eq!(cfg.tie_tol, 1e-11);
            assert_eq!(cfg.max_jets, Some(12));
            assert!(cfg.lenient);
            assert!(cfg.strict_ties);
            assert_eq!(cfg.path, "sample.root");
            assert_eq!(cfg.tree_name.as_deref(), Some("Events"));

            assert!(parse_args(vec!["--tol".into(), "-1".into(), "f.root".into()]).is_err());
            assert!(parse_args(vec!["--tol".into(), "NaN".into(), "f.root".into()]).is_err());
        }
    }
}
