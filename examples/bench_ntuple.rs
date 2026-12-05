//! Pure-Rust CLI benchmark and reference checker for ISR RJR ROOT ntuple files
//! and CMS NanoAOD files using `hep-rjr`'s optional `root` and `rayon` features.
//!
//! Usage:
//! ```text
//! cargo run --release --features root,rayon --example bench_ntuple -- \
//!     /path/to/file.root [tree_name]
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
    if let Err(err) = run() {
        eprintln!("bench_ntuple: {err}");
        std::process::exit(1);
    }
}

#[cfg(feature = "root")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use std::env;
    use std::path::Path;
    use std::time::Instant;

    use hep_columns::Jagged;
    use hep_rjr::root::{read_nanoaod_range, read_ntuple_file};
    use hep_root::source::LocalFile;
    use hep_root::RootFile;

    let mut args = env::args().skip(1);
    let Some(path_arg) = args.next() else {
        eprintln!("Usage: bench_ntuple <file.root> [tree_name]");
        std::process::exit(2);
    };
    let path = Path::new(&path_arg);
    let (tree_name, is_nanoaod) = inspect_tree(path, args.next())?;

    println!("Input file : {}", path.display());
    println!(
        "Tree       : {tree_name} ({})",
        if is_nanoaod {
            "CMS NanoAOD"
        } else {
            "kinematic ntuple"
        }
    );

    let t_read0 = Instant::now();
    let batch = if is_nanoaod {
        let rf = RootFile::open(LocalFile::open(path)?)?;
        let entries = u64::try_from(rf.tree(&tree_name)?.entries)?;
        read_nanoaod_range(&rf, &tree_name, 0, entries)?
    } else {
        read_ntuple_file(path, &tree_name)?
    };
    let read_secs = t_read0.elapsed().as_secs_f64();
    let n_total = batch.len();
    let n_zero_jet = (0..n_total)
        .filter(|&ev| batch.jets.as_view().pt().event(ev).is_empty())
        .count();
    let n_lt2_lep = (0..n_total)
        .filter(|&ev| batch.leptons.as_view().pt().event(ev).len() < 2)
        .count();

    println!(
        "Loaded     : {n_total} entries in {:.3} s ({n_zero_jet} with Njet==0, {n_lt2_lep} with Nlep<2)",
        read_secs
    );

    // ---- t = 0: JetsLeps_ISR ----
    let t0_seq_start = Instant::now();
    let t0 = batch.solve_jets_leps_isr()?;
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
        let t0_par = batch.solve_jets_leps_isr_par()?;
        let t0_par_secs = t0_par_start.elapsed().as_secs_f64();
        let mut par_bit_mismatches = 0usize;
        for ev in 0..n_total {
            let mismatch = t0.valid[ev] != t0_par.valid[ev]
                || (t0.valid[ev]
                    && (t0.pt_isr[ev].to_bits() != t0_par.pt_isr[ev].to_bits()
                        || t0.r_isr[ev].to_bits() != t0_par.r_isr[ev].to_bits()
                        || t0.m_perp[ev].to_bits() != t0_par.m_perp[ev].to_bits()
                        || t0.gamma_t[ev].to_bits() != t0_par.gamma_t[ev].to_bits()));
            if mismatch {
                par_bit_mismatches += 1;
            }
        }
        println!(
            "t = 0 JetsLeps_ISR (Rayon)    : {:.4} s  ({:.2}x speedup; {:.0} valid ev/s; bit mismatches: {par_bit_mismatches})",
            t0_par_secs,
            t0_seq_secs / t0_par_secs.max(1e-9),
            t0_valid as f64 / t0_par_secs.max(1e-9)
        );
    }

    // ---- t = 1: Leps_ISR (*_LEP) ----
    let t1_seq_start = Instant::now();
    let t1 = batch.solve_leps_isr()?;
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
        let t1_par = batch.solve_leps_isr_par()?;
        let t1_par_secs = t1_par_start.elapsed().as_secs_f64();
        let par_ok = (0..n_total).all(|ev| {
            t1.valid[ev] == t1_par.valid[ev]
                && (!t1.valid[ev] || t1.pt_isr[ev].to_bits() == t1_par.pt_isr[ev].to_bits())
        });
        println!(
            "t = 1 Leps_ISR     (Rayon)    : {:.4} s  ({:.2}x speedup; {:.0} valid ev/s; bitwise exact: {par_ok})",
            t1_par_secs,
            t1_seq_secs / t1_par_secs.max(1e-9),
            t1_valid as f64 / t1_par_secs.max(1e-9)
        );
    }

    let Some(refs) = batch.reference.as_ref() else {
        println!("\nNo stored RJR reference branches found in tree '{tree_name}'.");
        return Ok(());
    };

    // Determine comparable t=0 events:
    //   - t0.valid[ev] (Njet >= 1)
    //   - if index_jet_ISR is stored, non-empty and unmerged jet count matches stored jet count
    let mut t0_rows = Vec::with_capacity(n_total);
    let mut t0_merged_skipped = 0usize;
    let mut t0_empty_ref_skipped = 0usize;
    for ev in 0..n_total {
        if !t0.valid[ev] {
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
            if stored_nj != batch.jets.as_view().pt().event(ev).len() {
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
    println!(
        "{:<18} {:>8} {:>12} {:>14} {:>14}",
        "Branch", "Checked", "Within 1e-5", "Max |diff|", "Max rel diff"
    );
    println!("{:-<18} {:-<8} {:-<12} {:-<14} {:-<14}", "", "", "", "", "");

    report_scalar("PTISR", &t0_rows, &t0.pt_isr, refs.pt_isr.as_deref());
    report_scalar("RISR", &t0_rows, &t0.r_isr, refs.r_isr.as_deref());
    report_scalar("Mperp", &t0_rows, &t0.m_perp, refs.m_perp.as_deref());
    report_scalar("gammaT", &t0_rows, &t0.gamma_t, refs.gamma_t.as_deref());
    report_scalar("PTCM", &t0_rows, &t0.pt_cm, refs.pt_cm.as_deref());
    report_scalar("PzCM", &t0_rows, &t0.pz_cm, refs.pz_cm.as_deref());
    report_scalar(
        "dphiCMI",
        &t0_rows,
        &t0.dphi_cm_i,
        refs.dphi_cm_i.as_deref(),
    );
    report_scalar(
        "dphiMET_V",
        &t0_rows,
        &t0.dphi_met_v,
        refs.dphi_met_v.as_deref(),
    );
    report_scalar(
        "lephad_E_ratio",
        &t0_rows,
        &t0.lephad_e_ratio,
        refs.lephad_e_ratio.as_deref(),
    );

    println!();
    println!(
        "{:<18} {:>8} {:>10} {:>14}",
        "Discrete branch", "Checked", "Exact", "Mismatches"
    );
    println!("{:-<18} {:-<8} {:-<10} {:-<14}", "", "", "", "");
    report_bool(
        "leadSjet_Pt45",
        &t0_rows,
        &t0.lead_sjet_pt45,
        refs.lead_sjet_pt45.as_deref(),
    );
    report_u32_vs_i32(
        "Njet_ISR",
        &t0_rows,
        &t0.n_jet_isr,
        refs.n_jet_isr.as_deref(),
    );
    report_u32_vs_i32("Njet_S", &t0_rows, &t0.n_jet_s, refs.n_jet_s.as_deref());
    report_u32_vs_i32("Njet_a", &t0_rows, &t0.n_jet_a, refs.n_jet_a.as_deref());
    report_u32_vs_i32("Njet_b", &t0_rows, &t0.n_jet_b, refs.n_jet_b.as_deref());
    report_u32_vs_i32(
        "Nbjet_ISR",
        &t0_rows,
        &t0.n_bjet_isr,
        refs.n_bjet_isr.as_deref(),
    );
    report_u32_vs_i32("Nbjet_S", &t0_rows, &t0.n_bjet_s, refs.n_bjet_s.as_deref());
    report_u32_vs_i32("Nbjet_a", &t0_rows, &t0.n_bjet_a, refs.n_bjet_a.as_deref());
    report_u32_vs_i32("Nbjet_b", &t0_rows, &t0.n_bjet_b, refs.n_bjet_b.as_deref());
    report_u32_vs_i32("Nlep_S", &t0_rows, &t0.n_lep_s, refs.n_lep_s.as_deref());
    report_u32_vs_i32("Nlep_a", &t0_rows, &t0.n_lep_a, refs.n_lep_a.as_deref());
    report_u32_vs_i32("Nlep_b", &t0_rows, &t0.n_lep_b, refs.n_lep_b.as_deref());
    report_jagged(
        "index_jet_ISR",
        &t0_rows,
        &t0.index_jet_isr,
        refs.index_jet_isr.as_ref(),
    );
    report_jagged(
        "index_jet_S",
        &t0_rows,
        &t0.index_jet_s,
        refs.index_jet_s.as_ref(),
    );
    report_jagged(
        "index_jet_a",
        &t0_rows,
        &t0.index_jet_a,
        refs.index_jet_a.as_ref(),
    );
    report_jagged(
        "index_jet_b",
        &t0_rows,
        &t0.index_jet_b,
        refs.index_jet_b.as_ref(),
    );
    report_jagged(
        "index_lep_S",
        &t0_rows,
        &t0.index_lep_s,
        refs.index_lep_s.as_ref(),
    );
    report_jagged(
        "index_lep_a",
        &t0_rows,
        &t0.index_lep_a,
        refs.index_lep_a.as_ref(),
    );
    report_jagged(
        "index_lep_b",
        &t0_rows,
        &t0.index_lep_b,
        refs.index_lep_b.as_ref(),
    );

    if let (Some(ra), Some(rb)) = (refs.index_lep_a.as_ref(), refs.index_lep_b.as_ref()) {
        let mut pure_swaps = 0usize;
        let mut non_swap = 0usize;
        for &ev in &t0_rows {
            let ga = t0.index_lep_a.event(ev);
            let gb = t0.index_lep_b.event(ev);
            if ga != ra.event(ev) || gb != rb.event(ev) {
                if ga == rb.event(ev) && gb == ra.event(ev) {
                    pure_swaps += 1;
                } else {
                    non_swap += 1;
                }
            }
        }
        if pure_swaps > 0 || non_swap > 0 {
            println!(
                "  (index_lep_a/b breakdown: {pure_swaps} exact a<->b tie-flips from cylindrical round-trip, {non_swap} other)"
            );
        }
    }

    // ---- t = 1 (*_LEP) comparison when present ----
    if let Some(ref_ptisr_lep) = refs.pt_isr_lep.as_deref() {
        let t1_rows: Vec<usize> = (0..n_total)
            .filter(|&ev| {
                t1.valid[ev]
                    && !batch.jets.as_view().pt().event(ev).is_empty()
                    && ref_ptisr_lep[ev] > 0.0
            })
            .collect();
        println!();
        println!(
            "=== t = 1 (Leps_ISR / *_LEP) Reference Comparison ({} compared) ===",
            t1_rows.len()
        );
        println!(
            "{:<18} {:>8} {:>12} {:>14} {:>14}",
            "Branch", "Checked", "Within 1e-5", "Max |diff|", "Max rel diff"
        );
        println!("{:-<18} {:-<8} {:-<12} {:-<14} {:-<14}", "", "", "", "", "");

        report_scalar(
            "PTISR_LEP",
            &t1_rows,
            &t1.pt_isr,
            refs.pt_isr_lep.as_deref(),
        );
        report_scalar("RISR_LEP", &t1_rows, &t1.r_isr, refs.r_isr_lep.as_deref());
        report_scalar(
            "Mperp_LEP",
            &t1_rows,
            &t1.m_perp,
            refs.m_perp_lep.as_deref(),
        );
        report_scalar(
            "gammaT_LEP",
            &t1_rows,
            &t1.gamma_t,
            refs.gamma_t_lep.as_deref(),
        );
        report_scalar("PTCM_LEP", &t1_rows, &t1.pt_cm, refs.pt_cm_lep.as_deref());
        report_scalar("PzCM_LEP", &t1_rows, &t1.pz_cm, refs.pz_cm_lep.as_deref());
        report_scalar(
            "dphiCMI_LEP",
            &t1_rows,
            &t1.dphi_cm_i,
            refs.dphi_cm_i_lep.as_deref(),
        );
        report_scalar(
            "dphiMET_V_LEP",
            &t1_rows,
            &t1.dphi_met_v,
            refs.dphi_met_v_lep.as_deref(),
        );
        report_scalar("MS_LEP", &t1_rows, &t1.m_s, refs.m_s_lep.as_deref());
        report_scalar("MPa_LEP", &t1_rows, &t1.m_pa, refs.m_pa_lep.as_deref());
        report_scalar("MPb_LEP", &t1_rows, &t1.m_pb, refs.m_pb_lep.as_deref());
        report_scalar("MVa_LEP", &t1_rows, &t1.m_va, refs.m_va_lep.as_deref());
        report_scalar("MVb_LEP", &t1_rows, &t1.m_vb, refs.m_vb_lep.as_deref());
        report_scalar(
            "MaRatio_LEP",
            &t1_rows,
            &t1.m_a_ratio,
            refs.m_a_ratio_lep.as_deref(),
        );
        report_scalar(
            "MbRatio_LEP",
            &t1_rows,
            &t1.m_b_ratio,
            refs.m_b_ratio_lep.as_deref(),
        );
        report_scalar("MQV_LEP", &t1_rows, &t1.m_qv, refs.m_qv_lep.as_deref());
        report_scalar(
            "gammaV_LEP",
            &t1_rows,
            &t1.gamma_v,
            refs.gamma_v_lep.as_deref(),
        );
        report_scalar(
            "Mperp0_LEP",
            &t1_rows,
            &t1.m_perp0,
            refs.m_perp0_lep.as_deref(),
        );
        report_scalar(
            "gammaT0_LEP",
            &t1_rows,
            &t1.gamma_t0,
            refs.gamma_t0_lep.as_deref(),
        );

        println!();
        println!(
            "{:<18} {:>8} {:>10} {:>14}",
            "Discrete branch", "Checked", "Exact", "Mismatches"
        );
        println!("{:-<18} {:-<8} {:-<10} {:-<14}", "", "", "", "");
        report_u32_vs_i32(
            "Nlep_a_LEP",
            &t1_rows,
            &t1.n_lep_a,
            refs.n_lep_a_lep.as_deref(),
        );
        report_u32_vs_i32(
            "Nlep_b_LEP",
            &t1_rows,
            &t1.n_lep_b,
            refs.n_lep_b_lep.as_deref(),
        );
        report_jagged(
            "index_lep_a_LEP",
            &t1_rows,
            &t1.index_lep_a,
            refs.index_lep_a_lep.as_ref(),
        );
        report_jagged(
            "index_lep_b_LEP",
            &t1_rows,
            &t1.index_lep_b,
            refs.index_lep_b_lep.as_ref(),
        );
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

    fn report_scalar(name: &str, rows: &[usize], got: &[f64], want: Option<&[f64]>) {
        let Some(want) = want else {
            return;
        };
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut within_tol = 0usize;
        for &ev in rows {
            let abs = (got[ev] - want[ev]).abs();
            let rel = abs / want[ev].abs().max(1.0);
            if rel < 1e-5 {
                within_tol += 1;
            }
            if abs.is_nan() || abs > max_abs {
                max_abs = abs;
            }
            if rel.is_nan() || rel > max_rel {
                max_rel = rel;
            }
        }
        println!(
            "{name:<18} {:>8} {:>12} {:>14.3e} {:>14.3e}",
            rows.len(),
            within_tol,
            max_abs,
            max_rel
        );
    }

    fn report_bool(name: &str, rows: &[usize], got: &[bool], want: Option<&[bool]>) {
        let Some(want) = want else {
            return;
        };
        let exact = rows.iter().filter(|&&ev| got[ev] == want[ev]).count();
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            rows.len() - exact
        );
    }

    fn report_u32_vs_i32(name: &str, rows: &[usize], got: &[u32], want: Option<&[i32]>) {
        let Some(want) = want else {
            return;
        };
        let exact = rows
            .iter()
            .filter(|&&ev| got[ev] as i32 == want[ev])
            .count();
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            rows.len() - exact
        );
    }

    fn report_jagged(name: &str, rows: &[usize], got: &Jagged<i32>, want: Option<&Jagged<i32>>) {
        let Some(want) = want else {
            return;
        };
        let exact = rows
            .iter()
            .filter(|&&ev| got.event(ev) == want.event(ev))
            .count();
        println!(
            "{name:<18} {:>8} {:>10} {:>14}",
            rows.len(),
            exact,
            rows.len() - exact
        );
    }

    Ok(())
}
