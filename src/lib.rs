//! grobx, a Gröbner basis library.
//!
//! The contracts of the core are public modules: the field, the monomial
//! format, the monomial order, the module of the rows, the cofactor
//! tracking, and the trace.

// hygiene.2 design-checked -- an index or a bracketed list in a doc comment, `dens[0]`, stands in a code span, which rustdoc reads as no link, not its brackets escaped (not measured)
#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::expect_used,
        clippy::let_underscore_must_use,
        clippy::let_underscore_untyped,
        clippy::many_single_char_names,
        clippy::maybe_infinite_iter,
        clippy::panic,
        clippy::too_many_lines,
        clippy::undocumented_unsafe_blocks,
        clippy::unreachable,
        clippy::unwrap_used,
        clippy::wildcard_enum_match_arm,
        reason = "test code, where these lints carry no weight"
    )
)]

#[cfg(all(test, feature = "checker"))]
mod attempt_tests;
#[cfg(all(test, feature = "checker"))]
mod attempt_windows_tests;
#[cfg(test)]
mod back_substitution_tests;
#[cfg(test)]
mod backsub_eight_threads_jobs_tests;
#[cfg(test)]
mod backsub_eight_threads_tests;
mod bad_generator;
#[cfg(test)]
mod band_tests;
mod bitmap;
#[cfg(test)]
mod bivium_gap_tests;
#[cfg(test)]
mod bivium_rest_gap_tests;
#[cfg(test)]
mod bivium_signature_gap_tests;
mod blocks;
#[cfg(test)]
mod blocks_at_once_board_tests;
#[cfg(test)]
mod blocks_at_once_lanes_tests;
#[cfg(test)]
mod blocks_at_once_threads_tests;
mod board;
#[doc(hidden)]
pub mod bridge;
mod budget;
#[cfg(test)]
mod build_tests;
mod call;
#[cfg(test)]
mod call_stop_item_tests;
#[cfg(test)]
mod call_stop_lift_tests;
#[cfg(test)]
mod call_stop_plain_tests;
#[cfg(test)]
mod call_stop_read_tests;
#[cfg(test)]
mod call_stop_reduce_tests;
#[cfg(test)]
mod call_stop_sig_tests;
#[cfg(test)]
mod call_stop_sites_tests;
#[cfg(test)]
mod call_stop_tests;
#[cfg(test)]
mod carried_entry_stage_tests;
#[cfg(test)]
mod carried_run_tests;
#[cfg(all(test, feature = "checker"))]
mod catch_up_tests;
#[cfg(test)]
mod ccode_newton_gap_tests;
#[cfg(all(test, feature = "checker"))]
mod chain_tests;
#[cfg(feature = "checker")]
mod checker;
#[cfg(test)]
mod child_tests;
#[cfg(test)]
mod clock_tests;
#[cfg(all(test, feature = "cofactors"))]
mod cofactor_stop_tests;
pub mod cofactors;
#[cfg(test)]
mod column_index_peak_tests;
#[cfg(test)]
mod column_merge_tests;
#[cfg(test)]
mod column_ops_tests;
mod columns;
#[cfg(test)]
mod columns_eight_threads_numbering_tests;
#[cfg(test)]
mod columns_eight_threads_sort_tests;
#[cfg(test)]
mod columns_eight_threads_tests;
#[cfg(all(test, feature = "cofactors"))]
mod combine_tests;
#[cfg(test)]
mod cooper_rest_gap_tests;
#[cfg(test)]
mod cpu_brand_nul_tests;
mod crew;
#[cfg(all(test, feature = "threads"))]
mod crew_tasks_at_once_claims_tests;
#[cfg(all(test, feature = "threads"))]
mod crew_tasks_at_once_tests;
#[cfg(test)]
mod cyclic_gap_tests;
#[cfg(test)]
mod dead_monomial_peak_tests;
#[cfg(test)]
mod deglex_order_tests;
#[cfg(test)]
mod denominator_line_tests;
#[cfg(test)]
mod denominator_tests;
mod derivation_lift;
#[cfg(test)]
mod divisibility_tests;
mod divisors;
#[cfg(test)]
mod early_handover_tests;
mod echelon;
#[cfg(test)]
mod echelon_full_rank_tests;
#[cfg(test)]
mod echelon_lane_tests;
#[cfg(test)]
mod echelon_replay_tests;
mod entry;
#[cfg(test)]
mod error_tests;
#[cfg(test)]
mod exact_reduction_tests;
mod f4;
#[cfg(test)]
mod fallen_pair_losses_tests;
#[cfg(test)]
mod fanned_blocks_eight_threads_band_tests;
#[cfg(test)]
mod fanned_blocks_eight_threads_tests;
mod fanout;
#[cfg(test)]
mod fanout_jobs_tests;
mod fglm;
#[cfg(test)]
mod fglm_tests;
pub mod field;
#[cfg(test)]
mod final_inter_threads_tests;
#[cfg(feature = "flint")]
pub mod flint;
#[cfg(test)]
mod format_tests;
#[cfg(test)]
mod freed_heap_text_peak_tests;
#[cfg(test)]
mod gf2_bound_losses_tests;
#[cfg(test)]
mod gf2_bounded_run_losses_tests;
#[cfg(test)]
mod gf2_build_rest_time_tests;
#[cfg(test)]
mod gf2_build_time_tests;
#[cfg(test)]
mod gf2_chain_criteria_time_tests;
#[cfg(test)]
mod gf2_echelon_losses_tests;
// gf2-fglm-restart-test.1 design-checked -- the test of the change's start over in Dense4 is a file of the core's unit tests, which calls the call in the widths it names and fglm::staircase in Dense4, not a file of grobx's suite, whose grobx::groebner takes every width and cannot call the call in Dense8 alone (not measured)
#[cfg(test)]
mod gf2_fglm_restart_tests;
#[cfg(test)]
mod gf2_field_tests;
#[cfg(test)]
mod gf2_forced_zeros_tests;
#[cfg(test)]
mod gf2_input_time_tests;
#[cfg(test)]
mod gf2_monomial_time_tests;
#[cfg(test)]
mod gf2_packed_backsub_threads_split_tests;
#[cfg(test)]
mod gf2_packed_backsub_threads_tests;
#[cfg(test)]
mod gf2_packed_backsub_time_tests;
#[cfg(test)]
mod gf2_packed_forward_time_tests;
#[cfg(test)]
mod gf2_packed_reach_threads_flow_tests;
#[cfg(test)]
mod gf2_packed_reach_threads_tests;
#[cfg(test)]
mod gf2_packed_reduce_threads_batch_tests;
#[cfg(test)]
mod gf2_packed_reduce_threads_levels_tests;
#[cfg(test)]
mod gf2_packed_reduce_threads_tests;
#[cfg(test)]
mod gf2_pair_queries_time_tests;
#[cfg(test)]
mod gf2_pair_update_threads_batch_tests;
#[cfg(test)]
mod gf2_pair_update_threads_parts_tests;
#[cfg(test)]
mod gf2_pair_update_threads_tests;
#[cfg(test)]
mod gf2_pair_update_time_tests;
#[cfg(test)]
mod gf2_signature_losses_tests;
#[cfg(test)]
mod gf2_split_rest_time_tests;
#[cfg(test)]
mod gf2_start_over_tests;
#[cfg(test)]
mod gf2_symbolic_speculation_time_tests;
#[cfg(test)]
mod gf2_symbolic_time_tests;
#[cfg(test)]
mod gf2_tails_time_tests;
#[cfg(test)]
mod gf2_update_rest_time_tests;
#[cfg(test)]
mod gf2_update_time_tests;
#[cfg(test)]
mod gf2_wide_round_time_tests;
#[cfg(test)]
mod gf8_field_tests;
mod halt;
#[cfg(test)]
mod handover_eight_threads_tests;
#[cfg(test)]
mod handover_tests;
#[cfg(test)]
mod handover_time_tests;
#[cfg(test)]
mod hard_memory_ceiling_tests;
pub mod id;
#[cfg(test)]
mod input_redundancy_tests;
#[cfg(test)]
mod instance_read_peak_tests;
#[cfg(test)]
mod instance_read_time_tests;
#[cfg(test)]
mod kept_tests;
#[cfg(test)]
mod kept_unchecked_tests;
#[cfg(test)]
mod key_tests;
#[cfg(test)]
mod large_round_tests;
#[cfg(test)]
mod later_runs_tests;
#[cfg(test)]
mod learn_pair_tests;
mod lehmer;
#[cfg(test)]
mod lehmer_tests;
mod lift;
#[cfg(all(test, feature = "checker"))]
mod lift_growth_tests;
#[cfg(all(test, feature = "checker"))]
mod lift_rest_tests;
#[cfg(all(test, feature = "checker"))]
mod lift_tests;
mod limbs;
#[cfg(test)]
mod linear_substitution_time_tests;
#[cfg(test)]
mod linear_tail_time_tests;
#[cfg(test)]
mod local_column_tests;
#[cfg(test)]
mod lookup_tests;
#[cfg(test)]
mod many_variables_tests;
#[cfg(test)]
mod mask_scan_tests;
mod matrix;
#[cfg(test)]
mod matrix_stop_tests;
#[cfg(test)]
mod misfit_loop_tests;
#[cfg(test)]
mod mixed_radix_tests;
pub mod module;
#[cfg(all(test, feature = "checker"))]
mod modulus_tests;
pub mod monomial;
#[cfg(test)]
mod mqrr_tests;
mod narrow;
#[cfg(test)]
mod narrow_matrix_tests;
#[cfg(test)]
mod not_built_tests;
mod numerators;
#[cfg(test)]
mod numerators_tests;
pub mod order;
mod os;
#[cfg(all(test, feature = "cofactors"))]
mod outgrown_round_tests;
#[cfg(test)]
mod output_tests;
mod packed;
#[cfg(test)]
mod packed_reduction_tests;
#[cfg(test)]
mod packed_tests;
#[cfg(test)]
mod pair_index_upkeep_time_tests;
#[cfg(test)]
mod pair_tests;
#[cfg(test)]
mod pair_update_arith_tests;
#[cfg(test)]
mod pair_update_rest_tests;
#[cfg(test)]
mod pair_work_ratio_tests;
#[cfg(test)]
mod pair_work_tests;
mod pairs;
#[cfg(test)]
mod params_tests;
#[cfg(test)]
mod parsed_tests;
mod pieces;
#[cfg(test)]
mod plain_band_tests;
#[cfg(test)]
mod plain_update_tests;
#[cfg(test)]
mod plain_work_thread_count_tests;
#[cfg(test)]
mod plain_zero_pairs_time_tests;
#[cfg(test)]
mod plain_zero_tests;
mod poly;
#[cfg(test)]
mod prefix_tests;
#[cfg(all(test, feature = "checker"))]
mod prime_count_tests;
#[cfg(test)]
mod q_basis_text_tests;
#[cfg(test)]
mod q_combine_beside_replays_tests;
#[cfg(test)]
mod q_combine_eight_threads_tests;
#[cfg(test)]
mod q_combine_threads_tests;
#[cfg(test)]
mod q_image_exponents_peak_tests;
#[cfg(test)]
mod q_replay_reduction_time_tests;
#[cfg(test)]
mod q_replays_threads_parts_tests;
#[cfg(test)]
mod q_replays_threads_tests;
#[cfg(all(test, feature = "checker"))]
mod q_teardown_tests;
#[cfg(all(test, feature = "threads"))]
mod q_text_threads_panics_tests;
#[cfg(all(test, feature = "checker"))]
mod q_text_threads_tests;
// call-stop-latency.59 design-checked -- the pending signatures are a module of its own, which sorts a round's signatures by `sort::by_signature`, not a part of `sig`, which `sort` reads, nor a queue that hands its rounds unsorted to the run to sort (not measured)
mod queue;
#[cfg(test)]
mod radix_tests;
mod rational;
#[cfg(test)]
mod rational_tests;
#[cfg(test)]
mod read_tests;
#[cfg(all(test, feature = "checker"))]
mod reader_grammar_tests;
#[cfg(test)]
mod rebuilt_reducer_sig_tests;
#[cfg(test)]
mod rebuilt_reducer_tests;
#[cfg(test)]
mod record_guard_tests;
#[cfg(test)]
mod record_tests;
#[cfg(all(test, feature = "threads"))]
mod reduce_threads_crew_tests;
#[cfg(test)]
mod reduce_threads_share_tests;
#[cfg(test)]
mod reduce_threads_tests;
#[cfg(test)]
mod redundant_round_pairs_tests;
#[cfg(test)]
mod release_forced_tests;
mod report;
#[cfg(test)]
mod report_lift_tests;
#[cfg(test)]
mod report_peak_inherited_tests;
#[cfg(test)]
mod report_tests;
#[cfg(test)]
mod round_memory_tests;
#[cfg(test)]
mod row_scan_tests;
mod shape;
#[cfg(test)]
mod shape_tests;
mod share;
#[cfg(test)]
mod shared_round_setup_tests;
#[cfg(test)]
mod shared_tests;
#[cfg(test)]
mod short_row_probe_tests;
#[cfg(test)]
mod short_row_tests;
#[cfg(test)]
mod short_rows_eight_threads_tests;
#[cfg(test)]
mod shortcut_tests;
mod sig;
#[cfg(test)]
mod sig_batched_rounds_threads_tests;
#[cfg(test)]
mod sig_tests;
#[cfg(test)]
mod sig_update_spread_tests;
#[cfg(test)]
mod sig_update_threads_tests;
#[cfg(test)]
mod signature_run_losses_tests;
#[cfg(test)]
mod signature_zero_tests;
#[cfg(test)]
mod silent_fallbacks_tests;
// gf2-forced-zeros-time.14 design-checked -- the sketch is a module of its own that reads its rows through the caller and knows no matrix, not its words and echelon in matrix.rs's reducer (log 0134-2)
mod sketch;
#[cfg(test)]
mod slack_tests;
mod sort;
#[cfg(test)]
mod sort_ties_tests;
#[cfg(test)]
mod split_piece_time_tests;
mod substitute;
mod sweep;
#[cfg(test)]
mod symbolic_eight_threads_stores_tests;
#[cfg(test)]
mod symbolic_eight_threads_tests;
#[cfg(test)]
mod symbolic_eight_threads_wall_counts_tests;
#[cfg(test)]
mod symbolic_eight_threads_wall_tests;
#[cfg(test)]
mod symbolic_rest_threads_tests;
#[cfg(test)]
mod symbolic_threads_batch_tests;
#[cfg(test)]
mod symbolic_threads_crew_tests;
#[cfg(test)]
mod symbolic_threads_lookup_tests;
#[cfg(test)]
mod symbolic_threads_tests;
#[cfg(test)]
#[path = "../tests/common/systems.rs"]
mod systems;
mod table;
mod tasks;
pub mod terms;
#[cfg(test)]
mod terms_tests;
pub mod text;
#[cfg(test)]
mod text_copy_peak_tests;
#[cfg(all(test, feature = "checker"))]
mod text_instance_tests;
#[cfg(all(test, feature = "checker"))]
mod text_pieces_tests;
#[cfg(all(test, feature = "cofactors"))]
mod text_stop_tests;
#[cfg(test)]
mod text_time_tests;
#[cfg(test)]
mod toolchain_lints_tests;
pub mod trace;
#[cfg(test)]
mod unreached_test_paths_tests;
#[cfg(test)]
mod unshared_reduce_threads_tests;
#[cfg(test)]
mod unshared_rounds_eight_threads_packed_tests;
#[cfg(test)]
mod unshared_rounds_eight_threads_sparse_tests;
#[cfg(test)]
mod unshared_rounds_eight_threads_tests;
mod waves;
#[cfg(test)]
mod wide_format_products_tests;
#[cfg(test)]
mod zero_rows_tests;

use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::io::Write;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub use bad_generator::BadGenerator;
pub use blocks::{Allocator, held};
pub use order::MonomialOrder;

// small-block-time.4 design-checked -- the crate's unit tests set the crate's allocator as their global allocator, not the crate setting it for every program that links it (not measured)
#[cfg(test)]
#[global_allocator]
static GLOBAL: Allocator = Allocator;

/// The crate version, which the Python module carries as `__version__`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The reduced Gröbner basis of the instance `text` under `params`, as the
/// canonical basis text, computed by F4, and in lex by F4 in grevlex and
/// FGLM where the ideal is zero-dimensional and its degree at most
/// `fglm::MAX_STAIRCASE` (`MonomialOrder::Lex`). Over Q,
/// characteristic 0, the call learns at two primes below 2^31 at once and
/// replays at
/// primes of [2^61, 2^62), drawn from its seed, at up to `params.options.threads`
/// at once, and lifts the replays' bases to Q by the Chinese remainder
/// theorem
/// and rational reconstruction; it returns the lifted basis once the basis
/// at one more prime agrees with it, the learn run's second, or a fresh
/// prime where the learn run fell back to its first prime alone or the
/// second divides a denominator of the lifted basis, and the checker, where
/// the call asks for it, rules on it with the lifted cofactors.
///
/// # Errors
///
/// Every `Error` but `Misfit`: a text that breaks the grammar, a
/// characteristic or order that does not fit, a degree overflow, a count
/// past what a u32 id numbers, a denominator with no inverse, a memory
/// ceiling with another global allocator, and over Q the lift's drops and threads
/// the system cannot tell or refuses to start; a bound that stopped the call,
/// `Error::Stopped`, and the checker's rejection of the basis,
/// `Error::Rejected`.
pub fn groebner(text: &str, params: &Params) -> Result<Outcome, Error> {
    call::groebner(text, params, &mut trace::NoTrace, &mut trace::NoLearner)
}

/// As `groebner`, of the instance of terms `instance`, the instance text of
/// the same generators on variables named `x0`, `x1`, … in their order,
/// with the basis, the cofactors, and the derivation as terms.
///
/// # Errors
///
/// As `groebner`, an error of the instance naming a generator by its number
/// where an instance text's names a line; and `Error::Unsupported` for an
/// instance on no variable.
pub fn groebner_terms(
    instance: &terms::Instance,
    params: &Params,
) -> Result<Outcome<terms::Basis, terms::Cofactors, terms::Derivation>, Error> {
    call::groebner_terms(instance, params)
}

/// As `groebner`, and `trace` hears of every matrix the run's rounds and
/// its inter-reduction reduce, not of the generators' echelon form. A lex
/// call's trace hears the grevlex run's matrices, then the lex run's where
/// the call starts over in lex. A call that starts over in a wider monomial
/// format (`monomial`) hears every run's matrices in turn, the run the
/// overflow stopped included, and so does a call whose signature run hands
/// over (`Options::signatures`). A call over Q hears the matrices of every
/// run in turn, a pair learn's and a pair replay's once for both their
/// primes. A run whose trace listens
/// (`trace::Trace::LISTENS`) reduces each row of its matrices on its own.
///
/// # Errors
///
/// As `groebner`.
pub fn groebner_with<T: trace::Trace>(
    text: &str,
    params: &Params,
    trace: &mut T,
) -> Result<Outcome, Error> {
    call::groebner(text, params, trace, &mut trace::NoLearner)
}

// trace-replay.13 design-checked -- learning and replaying are two functions of the API, `learn` and `replay`, each with a trace, not a field of `Params` that turns the mode off, learns, or applies a record (not measured)
/// As `groebner_with`, and the record of its matrices that `replay`
/// replays over another prime. A lex call's
/// record is that of the run that made the basis: the grevlex run's where
/// FGLM changed its basis (`trace::Record::changed`), else the lex run's. A
/// call that starts over in a wider monomial format records its last run,
/// and one whose signature run hands over the run it hands over to.
/// A learn run reduces each row of its matrices on its own, save that
/// where its trace does not listen and it tracks no cofactors, its plain
/// run rules groups of rows zero by tests of random combinations where p
/// is above 3, and the record names those rows as rows that reduced to
/// zero (`Stats`). Over GF(p) alone: characteristic 0 is
/// `Error::Characteristic`.
///
/// # Errors
///
/// As `groebner`, and `Error::Characteristic` for characteristic 0.
pub fn learn<T: trace::Trace>(
    text: &str,
    params: &Params,
    trace: &mut T,
) -> Result<(Outcome, trace::Record), Error> {
    let mut recording = trace::Recording::new();
    // trace-replay.15 design-checked -- a learn run that returns no basis returns no record, not the record of the rounds that finished (not measured)
    let outcome = call::groebner(text, params, trace, &mut recording)?;
    Ok((outcome, recording.finish(params.order.clone())))
}

/// The reduced Gröbner basis of `text` over its own prime, from the rows
/// `record` holds, as `groebner` returns it; `trace` hears of every matrix
/// the replay reduces. `Options::signatures` does not matter to a replay.
/// A changed record replays its grevlex steps and changes the basis to lex.
/// `Error::Misfit` where the record does not fit, `Error::Misfit { step: 0
/// }` where it was learned in another order than `Params::order` names, or
/// with the echelon where the replay tracks cofactors.
/// Over GF(p) alone: characteristic 0 is `Error::Characteristic`.
///
/// # Errors
///
/// As `learn`, and `Error::Misfit` where the record does not fit.
pub fn replay<T: trace::Trace>(
    text: &str,
    params: &Params,
    record: &trace::Record,
    trace: &mut T,
) -> Result<Outcome, Error> {
    call::replay(text, params, record, trace)
}

/// The parameters of a call (`OBJECTIVES.md`, _Call parameters_).
#[derive(Clone, Debug)]
pub struct Params {
    /// The monomial order. The first variable is the largest in each. Over
    /// Q each prime's run computes in the order as it does over GF(p).
    pub order: MonomialOrder,
    /// Every other parameter.
    pub options: Options,
    /// The form of the basis, which the entry point sets: its text for
    /// `groebner`, its terms for `groebner_terms`.
    pub(crate) output: Output,
}

/// A call's parameters but its monomial order (`Params`).
#[derive(Clone, Debug)]
#[non_exhaustive]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bool is a switch of the call, which a caller sets by name"
)]
pub struct Options {
    /// Any but `Threads::Count(1)` is `Error::NotBuilt` in a build without
    /// the feature `threads`.
    pub threads: Threads,
    /// The one source of every random choice in the call.
    pub seed: u64,
    /// A time limit on the whole call, from its start.
    pub deadline: Option<Duration>,
    pub cancel: Option<Cancel>,
    /// A ceiling on the bytes the process holds from `Allocator` (`held`),
    /// which must be the program's global allocator.
    pub memory: Option<u64>,
    /// The checker's mode; `Error::NotBuilt` in a build without the
    /// feature `checker`.
    pub checker: Option<CheckerMode>,
    /// Whether the outcome carries the cofactors; `Error::NotBuilt` in a
    /// build without the feature `cofactors`.
    pub cofactors: bool,
    /// Whether the outcome carries the derivation (`Outcome::derivation`);
    /// `Error::NotBuilt` in a build without the feature `cofactors`.
    pub derivation: bool,
    // signature-pruning.18 design-checked -- a switch keeps f4-gfp's engine beside the signature run (not measured)
    /// Whether the run prunes pairs by the signatures of its rows. On by
    /// default: the signature run, which may hand the call over to the
    /// engine of f4-gfp where the run tracks no cofactors:
    /// over GF(p) where the call asks for no cofactors and no checker, and
    /// over Q in every learn run and in the verification's run. It decides
    /// at the first round that makes an element whose signature degree
    /// passes its degree by 2 or more, where that round made 25 elements or
    /// more, or 100 where the plain run would reduce each row alone, at the
    /// first by 4 or more, at every round that made an element, at every
    /// round of 150 elements or more, and at
    /// every round whose update would form 1,000 S-pairs or more
    /// (early-handover-time.1, .2, .6, and .7, handover-eight-threads.1 to .3,
    /// threshold-recheck.16, input-redundancy-time.7, handover-time.1 to .5,
    /// .7, and .8, outgrown-round-size.1 to .5, cyclic-9-unsolved.2 to .6,
    /// pair-work-handover.1, .2, and .4 to .6, pair-work-ratio.1 and .2).
    /// The plain run goes on from the signature run's work where neither the
    /// trace nor the learner listens and the signature run subtracted
    /// 100,000 entries or more, and starts over otherwise
    /// (signature-run-losses.1, .6). Off runs
    /// the engine of f4-gfp. In deglex it decides the engine as in grevlex.
    /// In lex it decides the
    /// grevlex run's engine, as in grevlex. In a block order, and in lex
    /// where F4 runs in lex, the call runs the engine of f4-gfp, whatever
    /// this says.
    pub signatures: bool,
    // input-redundancy-time.8 design-checked -- the echelon is a parameter of the call, on by default, that a run follows where it tracks no cofactors and, over a field that packs, where it is no bounded or plain run (gf2-echelon-losses.1), a replay as its record says, and the lift turns off for all its runs where the call asks for cofactors or the checker, not each run deciding by its own cofactor tracking (log 0068-1)
    /// Whether the runs take the generators in reduced row echelon form, as
    /// vectors over their monomials (`echelon::echelon`). On by default. A
    /// run that tracks cofactors takes them as read whatever this says, and
    /// over Q so does every run of a call that asks for cofactors or the
    /// checker. Over GF(2), whose rounds reduce in packed rows, the bounded
    /// run and the plain run take them as read whatever this says, and the
    /// signature run alone follows it. A replay that tracks none takes them
    /// as its record's learn run took them, whatever this says. A run that
    /// takes them in reduced row echelon form first substitutes the
    /// variables its linear generators lead in its other generators, where
    /// that makes them shorter (`substitute::substitute`).
    pub echelon: bool,
    /// Whether every run at a prime reduces each row on its own, ruling no
    /// row zero by random draws: neither the plain run's random
    /// combinations of rows, nor the zero tests of the signature run and of
    /// a learn's plain run, nor the sketches over GF(2). Off by default. On,
    /// the basis at a prime is exact; over Q the lift's draws of primes and
    /// its rational reconstruction stay.
    pub exact_reduction: bool,
    /// Whether the outcome carries the call report (`Outcome::report`).
    pub report: bool,
    /// Where `report` is on, a writer that takes each report line as the
    /// call meets it, flushed after the line, so a call that never returns
    /// leaves its report so far. The first write error ends the writing,
    /// and `Outcome::sink_error` holds it; `Outcome::report` holds every
    /// line either way.
    pub report_sink: Option<ReportSink>,
}

/// The form a call returns its basis in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Output {
    /// The canonical basis text.
    Text,
    /// The basis and the cofactors as terms.
    Terms,
}

impl Params {
    /// The order as given, and the options as `Options::new` sets them.
    #[must_use]
    pub fn new(order: MonomialOrder, threads: Threads, seed: u64) -> Params {
        Params::of(order, Options::new(threads, seed))
    }

    fn of(order: MonomialOrder, options: Options) -> Params {
        Params {
            order,
            options,
            output: Output::Text,
        }
    }
}

impl Default for Params {
    /// Grevlex, and the options' defaults.
    fn default() -> Params {
        Params::of(MonomialOrder::Grevlex, Options::default())
    }
}

impl Options {
    /// The threads and seed as given, every bound absent, no checker, no
    /// cofactors, signatures on, the echelon on, no exact reduction, and no
    /// report.
    #[must_use]
    pub fn new(threads: Threads, seed: u64) -> Options {
        Options {
            threads,
            seed,
            deadline: None,
            cancel: None,
            memory: None,
            checker: None,
            cofactors: false,
            derivation: false,
            signatures: true,
            echelon: true,
            exact_reduction: false,
            report: false,
            report_sink: None,
        }
    }
}

impl Default for Options {
    /// All the machine's threads, and a seed from `random_seed`, which
    /// `seed` holds for a replay; the rest as `Options::new` sets it.
    fn default() -> Options {
        Options::new(Threads::All, random_seed())
    }
}

/// A seed from the operating system's random source, which `RandomState`
/// takes its keys from.
#[must_use]
pub fn random_seed() -> u64 {
    RandomState::new().hash_one(())
}

/// How many threads a call may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Threads {
    /// All the machine has.
    All,
    /// n threads at most, the call's own among them.
    Count(NonZeroUsize),
}

impl Threads {
    // q-replays-threads.12 design-checked -- `Threads::All` is the machine's parallelism, and a system that cannot tell it, or refuses a thread the call asks for, fails the call with `Error::Threads`, not one thread in silence (not measured)
    /// The threads a call may use: n for `Count(n)`, and for `All` what
    /// `std::thread::available_parallelism` gives, `Error::Threads` where
    /// the system cannot tell it.
    pub(crate) fn count(self) -> Result<NonZeroUsize, Error> {
        match self {
            Threads::Count(n) => Ok(n),
            Threads::All => std::thread::available_parallelism().map_err(|_| Error::Threads),
        }
    }
}

/// How the checker rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckerMode {
    Exact,
    /// A wrong result certified with probability at most the bound, over
    /// the checker's draws from the operating system's random source
    /// (`OBJECTIVES.md`, _Checker_; `crate::checker::certify_polled`).
    Bounded(ErrorBound),
}

impl CheckerMode {
    /// The checker at the error bound `error`: `Exact` at 0 and below
    /// `ErrorBound::FLOOR`, `Bounded` from there to 1, and None for any
    /// other value, NaN among them. Every entry point reads the checker's
    /// value through this or `from_value`.
    #[must_use]
    pub fn from_error(error: f64) -> Option<CheckerMode> {
        if error == 0.0 || ErrorBound::below_floor(error) {
            return Some(CheckerMode::Exact);
        }
        ErrorBound::new(error).map(CheckerMode::Bounded)
    }

    /// The checker the text `value` names: an error bound in any spelling of
    /// a number, as `from_error` reads it. None for any other text. The
    /// entry points that read the checker as text read it through this.
    #[must_use]
    pub fn from_value(value: &str) -> Option<CheckerMode> {
        value.parse().ok().and_then(CheckerMode::from_error)
    }
}

/// The checker's error bound ε, a float in [`ErrorBound::FLOOR`, 1). A
/// smaller ε is `CheckerMode::Exact`.
#[derive(Clone, Copy, Debug)]
pub struct ErrorBound(f64);

impl ErrorBound {
    /// The bytes of the seed the checker's draws are expanded from.
    pub const SEED_BYTES: usize = 32;

    /// 2^−n, n the seed's bits. Over a seed of n bits every probability is
    /// a multiple of 2^−n, so an input that one seed certifies wrongly is
    /// certified with at least 2^−n, and no bound below it holds whatever
    /// the generator.
    pub const FLOOR: f64 = {
        let mut floor = 1.0;
        let mut bit = 0;
        while bit < u8::BITS as usize * Self::SEED_BYTES {
            floor /= 2.0;
            bit += 1;
        }
        floor
    };

    /// The bound `error`; None where it is not a float in [`FLOOR`, 1).
    #[must_use]
    pub fn new(error: f64) -> Option<ErrorBound> {
        (Self::FLOOR..1.0)
            .contains(&error)
            .then_some(ErrorBound(error))
    }

    /// Whether `error` is above 0 and below `FLOOR`: a bound the checker
    /// keeps by ruling exactly.
    #[must_use]
    pub fn below_floor(error: f64) -> bool {
        error > 0.0 && error < Self::FLOOR
    }

    #[must_use]
    pub fn error(self) -> f64 {
        self.0
    }
}

// A bound in (0, 1) is neither NaN nor −0, so its bits are its value.
impl PartialEq for ErrorBound {
    fn eq(&self, other: &ErrorBound) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for ErrorBound {}

/// A flag another thread raises to stop a call.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    #[must_use]
    pub fn new() -> Cancel {
        Cancel::default()
    }

    pub fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The writer `Options::report_sink` names.
#[derive(Clone)]
pub struct ReportSink(Arc<Mutex<dyn Write + Send>>);

impl ReportSink {
    pub fn new(writer: impl Write + Send + 'static) -> ReportSink {
        ReportSink(Arc::new(Mutex::new(writer)))
    }

    /// Writes `line` and flushes.
    pub(crate) fn put(&self, line: &str) -> std::io::Result<()> {
        let mut w = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("report sink poisoned"))?;
        w.write_all(line.as_bytes())?;
        w.flush()
    }

    /// As `put`, where the writer is free: the allocator writes its lines
    /// (`blocks::heard`) by this, since its thread may hold the writer as
    /// the request comes, and waiting for it would never end. A busy
    /// writer is `None`.
    pub(crate) fn try_put(&self, line: &str) -> Option<std::io::Result<()>> {
        let mut w = self.0.try_lock().ok()?;
        Some(w.write_all(line.as_bytes()).and_then(|()| w.flush()))
    }
}

impl fmt::Debug for ReportSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReportSink")
    }
}

/// What a call returns: its basis, its cofactors, and its derivation, the
/// canonical texts for `groebner` and terms for `groebner_terms`. A bound
/// that stops the call and the checker's rejection are errors,
/// `Error::Stopped` and `Error::Rejected`, so an outcome always holds a
/// basis, one the checker accepted where the call asked for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome<B = String, C = String, D = String> {
    pub basis: B,
    /// The cofactor matrix, where the call asked for it.
    pub cofactors: Option<C>,
    /// The derivation of the basis from the generators (`OBJECTIVES.md`,
    /// _Derivation_), where the call asked for it (`Options::derivation`).
    pub derivation: Option<D>,
    /// What the run did; zero where the run did not reach a round.
    pub stats: Stats,
    /// The call report where the call asked for it (`Options::report`): a
    /// line per event of the call, in the order the call met them, from
    /// its `call` line to its `end` line. A call that returns an error
    /// other than `Error::Stopped` and `Error::Rejected` returns no report.
    pub report: Option<String>,
    // silent-fallbacks.5 design-checked -- the sink's first write error rides the outcome as text beside the report, not an error of the call at the failed write, a Stop, or an io::ErrorKind
    /// The first error `Options::report_sink`'s writer returned, after which
    /// the call wrote no line to it; None where every line reached it, or
    /// the call had no sink or no report.
    pub sink_error: Option<String>,
}

/// What a run ends with, which the call turns into its outcome or the
/// error of a stop or a rejection (`call::settle`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ended {
    /// The canonical basis text, None where a bound stopped the run or the
    /// call asked for terms (`Params::output`).
    pub(crate) basis: Option<String>,
    /// The basis as terms where the call asked for them, None where a
    /// bound stopped the run.
    pub(crate) terms: Option<terms::Basis>,
    pub(crate) stopped: Option<Stop>,
    /// The cofactor matrix as text, where the call asked for it and for the
    /// basis text.
    pub(crate) cofactors: Option<String>,
    /// The cofactor matrix as terms, where the call asked for it and for
    /// terms.
    pub(crate) cofactor_terms: Option<terms::Cofactors>,
    /// The derivation as text, where the call asked for it and for the basis
    /// text.
    pub(crate) derivation: Option<String>,
    /// The derivation as terms, where the call asked for it and for terms;
    /// boxed, so that every call's `Ended` grows by a word.
    pub(crate) derivation_terms: Option<Box<terms::Derivation>>,
    /// The checker's reason where it rejected the result; None where it
    /// accepted it or did not rule.
    pub(crate) flaw: Option<String>,
    pub(crate) stats: Stats,
    pub(crate) report: Option<String>,
    pub(crate) sink_error: Option<String>,
}

// signature-pruning.19 design-checked -- the outcome carries the counts of its rounds (not measured)
/// What a run did, counted over its rounds; the inter-reduction's matrix is
/// not counted. A run a bound stopped counts the rounds whose matrices it
/// reduced. A lex
/// call counts the run that made its basis: the grevlex run where FGLM
/// changed its basis, the lex run where the call started over. A call that
/// starts over in a wider monomial format counts its last run, and one
/// whose signature run hands over the run it hands over to, both where the
/// plain run goes on from the signature run's work. A call over Q
/// counts the learn run whose record its replays replayed, and one a bound
/// stopped the run the bound stopped, or that learn run where the stop came
/// between two primes or after the last, and zero where no record stood at
/// the stop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// The matrices the rounds reduced.
    pub rounds: u32,
    /// The reductions run: each row on its own where the run replays a
    /// record, the trace listens, or the call tracks cofactors, and in a
    /// learn's signature run. A learn's plain run reduces its rows and the
    /// random combinations of its tests where p, the first lane's prime, is
    /// above 3. Else the plain run reduces random combinations of rows
    /// where p is 46341 or more, and the signature run its rows and the
    /// random combinations of its tests where the field has one lane and p
    /// is above 3, each combination a reduction.
    pub reduced: u64,
    /// The reductions of those that reduced to zero.
    pub zero: u64,
}

impl Stats {
    /// The counts of two runs that made one basis, each count summed and
    /// held at its type's largest value.
    pub(crate) fn and(self, other: Stats) -> Stats {
        Stats {
            rounds: self.rounds.saturating_add(other.rounds),
            reduced: self.reduced.saturating_add(other.reduced),
            zero: self.zero.saturating_add(other.zero),
        }
    }
}

/// The bound that stopped a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Deadline,
    Cancel,
    Memory,
}

impl Stop {
    /// The bound's name, as the call report, the CLI, and the Python
    /// module write it: "deadline", "cancel", or "memory".
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Stop::Deadline => "deadline",
            Stop::Cancel => "cancel",
            Stop::Memory => "memory",
        }
    }
}

/// Where an instance text breaks the grammar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// At a line before the generators, counted from 1: the variables' or
    /// the characteristic's.
    Line(usize),
    /// In a generator.
    Generator(BadGenerator),
}

/// Why a call returns no outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The instance text breaks the grammar at `place`, where `expected`
    /// should stand.
    Syntax {
        place: Place,
        expected: &'static str,
    },
    /// The generator `at` names `name`, no variable of the instance.
    UnknownVariable {
        at: BadGenerator,
        name: String,
    },
    RepeatedVariable {
        name: String,
    },
    /// Neither 0, for Q, nor a prime below 2^64; or 0 where the call learns
    /// or replays.
    Characteristic {
        value: String,
    },
    /// A degree past the widest monomial format, 2^31 − 1: in the generator
    /// `at`, or in the run (`None`), the cofactors included.
    Overflow {
        at: Option<BadGenerator>,
    },
    /// More variables, generators, terms, numeric factors, or monomials in
    /// the instance, or monomials, rows, terms, elements, or record steps in
    /// the run, than a u32 id numbers, 2^32 − 1.
    Size,
    // q-zero-denominator.1 design-checked -- over Q a denominator 0 is NoInverse, the error a denominator 0 mod p is over GF(p), not a variant of its own or a syntax error (not measured)
    /// A denominator in the generator `at` that is 0 mod p over GF(p), or 0
    /// over Q.
    NoInverse {
        at: BadGenerator,
    },
    /// `name` names no order of the family (`MonomialOrder::from_str`), or
    /// it is a block order whose sizes do not fit the instance's variables,
    /// which the call finds once the variables are read.
    Order {
        name: String,
    },
    /// A memory ceiling in a program whose global allocator is not
    /// `Allocator`.
    Memory,
    /// A deadline or the call report where the system has no clock: wasm32
    /// in a browser.
    Clock,
    // trace-replay.7 design-checked -- a replay that does not fit is an error that names its step, not an outcome without a basis whose field says why (not measured)
    /// A replay's record does not fit the instance over its prime: at the
    /// inputs, under another order than the record's, or where the replay
    /// tracks cofactors of a record whose learn run took the echelon, step
    /// 0, or at the step of the record counted from 1. A
    /// changed record whose replayed basis FGLM cannot change does not fit
    /// at the step one past its last.
    Misfit {
        step: u32,
    },
    // lift-misfit-loop.5 design-checked -- the lift's drops at the bound are an error of their own that counts them by why, not Error::Misfit again, an outcome without a basis whose stopped names a new Stop, or the variant without its counts (not measured)
    /// The lift over Q dropped `DROPS` records in the call: `misfits` after
    /// two misfits in a row, `leads` at a verification whose leading
    /// monomials differ, and `verification` at one at which an element
    /// differs. Random primes make it improbable, and a defect of the lift
    /// makes it certain.
    Drops {
        misfits: u32,
        leads: u32,
        verification: u32,
    },
    /// The call asks for the cofactors or the derivation, the checker, or
    /// threads other than `Threads::Count(1)`, and the crate was built
    /// without the Cargo feature `feature` that provides them.
    NotBuilt {
        feature: &'static str,
    },
    /// The call asks for what its form of the instance does not offer,
    /// which `what` names: an instance of terms on no variable, or, on
    /// FLINT's polynomials, a call without a generator or one that asks for
    /// the derivation (`flint::groebner`).
    Unsupported {
        what: &'static str,
    },
    /// `Threads::All` where the system cannot tell its threads, or a thread
    /// the call asks for that the system refuses to start.
    Threads,
    /// The bound `stop` stopped the call. The run's counts, the call report
    /// where the call asked for it, and the sink's first write error, as an
    /// outcome carries them (`Outcome`).
    Stopped {
        stop: Stop,
        stats: Stats,
        report: Option<String>,
        sink_error: Option<String>,
    },
    /// The checker rejected the basis for the reason `flaw`; the rest as
    /// `Stopped`. The call returns no basis.
    Rejected {
        flaw: String,
        stats: Stats,
        report: Option<String>,
        sink_error: Option<String>,
    },
    /// The generator `at` of a call on polynomials is of another ring than
    /// the first generator's.
    Ring {
        at: BadGenerator,
    },
}

impl Error {
    /// The generator that causes the error, None where none does. A caller
    /// that writes its polynomials otherwise than the call did replaces the
    /// string (`BadGenerator::new`).
    pub fn generator_mut(&mut self) -> Option<&mut BadGenerator> {
        match self {
            Error::Syntax {
                place: Place::Generator(at),
                ..
            }
            | Error::UnknownVariable { at, .. }
            | Error::Overflow { at: Some(at) }
            | Error::NoInverse { at }
            | Error::Ring { at } => Some(at),
            Error::Syntax {
                place: Place::Line(_),
                ..
            }
            | Error::Overflow { at: None }
            | Error::RepeatedVariable { .. }
            | Error::Characteristic { .. }
            | Error::Size
            | Error::Order { .. }
            | Error::Memory
            | Error::Clock
            | Error::Misfit { .. }
            | Error::Drops { .. }
            | Error::NotBuilt { .. }
            | Error::Unsupported { .. }
            | Error::Threads
            | Error::Stopped { .. }
            | Error::Rejected { .. } => None,
        }
    }

    /// The variant's name, which the call report's `error` line and the
    /// Python module's `grobx.Error` give.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::Syntax { .. } => "Syntax",
            Error::UnknownVariable { .. } => "UnknownVariable",
            Error::RepeatedVariable { .. } => "RepeatedVariable",
            Error::Characteristic { .. } => "Characteristic",
            Error::Overflow { .. } => "Overflow",
            Error::Size => "Size",
            Error::NoInverse { .. } => "NoInverse",
            Error::Order { .. } => "Order",
            Error::Memory => "Memory",
            Error::Clock => "Clock",
            Error::Misfit { .. } => "Misfit",
            Error::Drops { .. } => "Drops",
            Error::NotBuilt { .. } => "NotBuilt",
            Error::Unsupported { .. } => "Unsupported",
            Error::Threads => "Threads",
            Error::Stopped { .. } => "Stopped",
            Error::Rejected { .. } => "Rejected",
            Error::Ring { .. } => "Ring",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Syntax { place, expected } => match place {
                Place::Line(line) => write!(f, "line {line}: expected {expected}"),
                Place::Generator(at) => write!(f, "expected {expected} in {at}"),
            },
            Error::UnknownVariable { at, name } => {
                write!(f, "unknown variable {name} in {at}")
            }
            Error::RepeatedVariable { name } => write!(f, "variable {name} named twice"),
            Error::Characteristic { value } => write!(
                f,
                "characteristic {value}: the engine takes 0 for Q and the primes below 2^64, \
                 and learns and replays over the primes alone"
            ),
            Error::Overflow { at: Some(at) } => {
                write!(f, "a degree past the widest monomial format in {at}")
            }
            Error::Overflow { at: None } => write!(f, "a degree past the widest monomial format"),
            Error::Size => write!(
                f,
                "more variables, generators, terms, numeric factors, monomials, rows, elements, \
                 or record steps than a u32 id numbers, 2^32 - 1"
            ),
            Error::NoInverse { at } => {
                write!(f, "a denominator that is 0, or 0 mod p, in {at}")
            }
            Error::Order { name } => {
                write!(
                    f,
                    "monomial order {name:?}: no order of the family on these variables"
                )
            }
            Error::Memory => write!(
                f,
                "a memory ceiling where the global allocator is not grobx::Allocator"
            ),
            Error::Clock => write!(
                f,
                "a deadline or the call report where the system has no clock"
            ),
            Error::Misfit { step } => write!(f, "the record does not fit at step {step}"),
            Error::Drops {
                misfits,
                leads,
                verification,
            } => {
                let n = u64::from(*misfits) + u64::from(*leads) + u64::from(*verification);
                write!(
                    f,
                    "the lift over Q dropped {n} records: {misfits} after two misfits in a row, \
                     {leads} at a verification whose leading monomials differ, and \
                     {verification} at one at which an element differs"
                )
            }
            Error::NotBuilt { feature } => write!(
                f,
                "{feature}: not implemented in this build, which leaves out the Cargo feature \
                 {feature}"
            ),
            Error::Unsupported { what } => write!(f, "{what}: not offered"),
            Error::Threads => write!(f, "threads the system cannot tell or refuses to start"),
            Error::Stopped { stop, .. } => {
                write!(f, "the {name} bound stopped the call", name = stop.name())
            }
            Error::Rejected { flaw, .. } => write!(f, "the checker rejected the basis: {flaw}"),
            Error::Ring { at } => write!(f, "another ring than the first generator's in {at}"),
        }
    }
}

impl std::error::Error for Error {}
