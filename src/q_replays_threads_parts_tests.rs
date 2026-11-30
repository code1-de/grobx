//! q-replays-threads, sub-item 1's test code: the parts the lift's workers take, unwired: the
//! threads a call counts, a job's budget with the call's bounds and its record's abandon flag, a
//! job's report appended to the call's in order, and a header and a shape that cross threads
//! (`iterations/0184-q-replays-threads/plan.md`, _Test code_, `q_replays_threads_parts_tests.rs`,
//! 1 to 4).

use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::budget::{
    Budget, CHECKED, CHECKS_FORCED, STOP_FORCED, Site, extend_checked, take_checked,
};
use crate::entry::{Imaged, image_in};
use crate::field::Gf31;
use crate::report::Report;
use crate::report_tests::lines;
use crate::shape::Kept;
use crate::shape_tests::replay;
use crate::shared_tests::{L1, L2, L3, budget, learn, params};
use crate::systems::random_square;
use crate::text::Header;
use crate::trace::{NoLearner, NoTrace};
use crate::{Cancel, Error, ReportSink, Stop, Threads};

/// Test 1, q-replays-threads.12: `Count(n)` gives n and `All` the machine's parallelism;
/// `Error::Threads` has its name and its message.
#[test]
fn threads_count() {
    for n in [1, 2, 8, 64] {
        let n = NonZeroUsize::new(n).expect("a count of 1 or more");
        assert_eq!(Threads::Count(n).count(), Ok(n));
    }
    let all = thread::available_parallelism().expect("the test machine tells its threads");
    assert_eq!(Threads::All.count(), Ok(all));
    assert_eq!(Error::Threads.name(), "Threads");
    assert_eq!(
        Error::Threads.to_string(),
        "threads the system cannot tell or refuses to start"
    );
}

/// The call budget of `params(1)` with the bounds `with` sets, started now.
fn call_budget(with: impl FnOnce(&mut crate::Params)) -> Budget {
    let mut p = params(1);
    with(&mut p);
    Budget::new(Instant::now(), &p).expect("a budget")
}

/// Test 2, q-replays-threads.6 and .8: a job's budget keeps the call's bounds at its own full
/// checks, on another thread: the call's deadline, its cancel, the abandon flag of its record,
/// and the memory ceiling; a stop forced on the call's budget stops the job's at the same site,
/// and the sites the job's checks record come back by `take_checked` and join the call's thread's
/// by `extend_checked`.
#[test]
fn a_job_budget_keeps_the_calls_bounds() {
    let abandon = Cancel::new();
    let free = budget().job(&abandon);
    let got = thread::spawn(move || {
        let mut b = free;
        b.check(|| {}, Site::Prime)
    })
    .join()
    .expect("no panic");
    assert_eq!(got, Ok(()));

    let late = call_budget(|p| p.options.deadline = Some(Duration::from_millis(1)));
    thread::sleep(Duration::from_millis(5));
    let mut job = late.job(&Cancel::new());
    assert_eq!(job.check(|| {}, Site::Prime), Err(Stop::Deadline));

    let cancel = Cancel::new();
    let call = call_budget(|p| p.options.cancel = Some(cancel.clone()));
    let mut job = call.job(&Cancel::new());
    assert_eq!(job.check(|| {}, Site::Prime), Ok(()));
    cancel.set();
    assert_eq!(job.check(|| {}, Site::Prime), Err(Stop::Cancel));

    let abandon = Cancel::new();
    let mut job = budget().job(&abandon);
    assert_eq!(job.check(|| {}, Site::Prime), Ok(()));
    abandon.set();
    let got = thread::spawn(move || job.check(|| {}, Site::Prime))
        .join()
        .expect("no panic");
    assert_eq!(got, Err(Stop::Cancel));

    let call = call_budget(|p| p.options.memory = Some(4096));
    let mut job = call.job(&Cancel::new());
    let mut released = false;
    assert_eq!(
        job.check(|| released = true, Site::Prime),
        Err(Stop::Memory)
    );
    assert!(
        released,
        "the check gives the shape back before the memory stop"
    );

    CHECKED.with_borrow_mut(Vec::clear);
    CHECKS_FORCED.set(true);
    STOP_FORCED.set(Some(Site::Images));
    let call = budget();
    CHECKS_FORCED.set(false);
    STOP_FORCED.set(None);
    let job = call.job(&Cancel::new());
    let (stops, sites) = thread::spawn(move || {
        let mut job = job;
        let stops = (
            job.check(|| {}, Site::Prime),
            job.check(|| {}, Site::Images),
            job.check(|| {}, Site::Prime),
        );
        (stops, take_checked())
    })
    .join()
    .expect("no panic");
    assert_eq!(stops, (Ok(()), Err(Stop::Deadline), Err(Stop::Deadline)));
    assert_eq!(sites, [Site::Prime, Site::Images, Site::Prime]);
    assert!(
        CHECKED.with_borrow(Vec::is_empty),
        "the job's sites stay on its thread"
    );
    extend_checked(sites.clone());
    assert_eq!(
        take_checked(),
        sites,
        "the job's sites join the call's thread's"
    );
}

/// A sink that keeps what it takes.
#[derive(Clone, Default)]
struct Sunk(Arc<Mutex<Vec<u8>>>);

impl Write for Sunk {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().expect("no panic").extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 3, q-replays-threads.7: two job reports of two runs each, written on other threads before
/// the call's own lines, appended to a call report of one run, hold their lines in the order of
/// the appends, the runs numbered 2 to 5, every appended line timed at its append and the times
/// never decreasing; the sink takes the same text. A job's budget holds a report of its own where
/// the call's budget holds one, which `Budget::append` takes into the call's, and none where the
/// call's holds none.
#[test]
fn job_reports_append_in_order() {
    let sink = Sunk::default();
    let mut call = Report::new(Instant::now(), Some(ReportSink::new(sink.clone())));
    call.run(format_args!(" role=learn"));
    let jobs: Vec<Report> = (0..2)
        .map(|k| {
            let mut job = call.job();
            thread::spawn(move || {
                for r in 0..2 {
                    job.run(format_args!(" role=replay job={k} run={r}"));
                    let number = job.runs();
                    job.line("ran", format_args!(" number={number} outcome=basis"));
                }
                job
            })
            .join()
            .expect("no panic")
        })
        .collect();
    thread::sleep(Duration::from_millis(2));
    call.line("learn", format_args!(" outcome=recorded"));
    for job in jobs {
        call.append(job);
    }
    let (text, error) = call.finish();
    assert_eq!(error, None);
    let got = lines(&text);
    let numbered: Vec<(String, String)> = got
        .iter()
        .filter(|l| l.kind == "run" || l.kind == "ran")
        .map(|l| {
            (
                l.kind.clone(),
                l.get("number").expect("a number").to_string(),
            )
        })
        .collect();
    let expected: Vec<(String, String)> = [
        ("run", "1"),
        ("run", "2"),
        ("ran", "2"),
        ("run", "3"),
        ("ran", "3"),
        ("run", "4"),
        ("ran", "4"),
        ("run", "5"),
        ("ran", "5"),
    ]
    .iter()
    .map(|&(k, n)| (k.to_string(), n.to_string()))
    .collect();
    assert_eq!(numbered, expected, "{text}");
    let learned = got
        .iter()
        .position(|l| l.kind == "learn")
        .expect("the learn line");
    assert!(
        got[learned + 1..]
            .iter()
            .all(|l| l.time >= got[learned].time),
        "{text}"
    );
    let jobs: Vec<String> = got
        .iter()
        .filter_map(|l| {
            l.get("job").map(|j| {
                let run = l.get("run").expect("a run");
                format!("{j}.{run}")
            })
        })
        .collect();
    assert_eq!(jobs, ["0.0", "0.1", "1.0", "1.1"], "{text}");
    let taken = String::from_utf8(sink.0.lock().expect("no panic").clone()).expect("UTF-8");
    assert_eq!(taken, text);

    let mut call = call_budget(|p| p.options.report = true);
    let mut job = call.job(&Cancel::new());
    let report = job.report().expect("the job's report");
    report.run(format_args!(" role=replay"));
    report.line("ran", format_args!(" number=1 outcome=basis"));
    call.append(job.take_report().expect("the job's report"));
    let (text, _) = call.take_report().expect("the call's report").finish();
    let got: Vec<(String, Option<String>)> = lines(&text)
        .iter()
        .map(|l| (l.kind.clone(), l.get("number").map(str::to_string)))
        .collect();
    let one = Some("1".to_string());
    assert_eq!(
        got,
        [("run".to_string(), one.clone()), ("ran".to_string(), one)],
        "{text}"
    );
    let mut job = budget().job(&Cancel::new());
    assert!(
        job.take_report().is_none(),
        "no report where the call's is off"
    );
}

/// Test 4, q-replays-threads.5: a header parsed on one thread serves a run on another, which
/// returns the image a run on the first returns; a shape a replay kept moves to another thread,
/// whose replay from it returns the full replay's image there.
#[test]
fn headers_and_shapes_cross_threads() {
    let text = random_square(0, 1);
    let p = params(7);
    let named = p.order.clone();
    let mut b = budget();
    let header = Header::read(&text, &mut b).unwrap_or_else(|_| panic!("a header"));
    let run = |header: &Header<'_>| {
        let mut b = Budget::new(Instant::now(), &p).expect("a budget");
        let got = image_in(
            Gf31::prime(L1),
            &p,
            None,
            &named,
            header,
            &mut b,
            &mut NoTrace,
            &mut NoLearner,
            None,
        );
        match got.expect("a run") {
            Imaged::Image(image) => image,
            Imaged::Lanes(_) | Imaged::Pair(_) | Imaged::Stopped(_) => {
                panic!("a run over GF(p) with no bound makes one image")
            }
        }
    };
    let here = run(&header);
    let there = thread::scope(|s| s.spawn(|| run(&header)).join().expect("no panic"));
    assert_eq!(there, here);

    let record = learn(&text, &p, L1);
    let mut kept = Kept::default();
    replay(&text, &p, &record, L2, Some(&mut kept)).expect("an image");
    assert!(kept.width().is_some(), "the replay kept its shape");
    let (shaped, full) = thread::scope(|s| {
        s.spawn(|| {
            let shaped = replay(&text, &p, &record, L3, Some(&mut kept));
            (shaped, replay(&text, &p, &record, L3, None))
        })
        .join()
        .expect("no panic")
    });
    assert_eq!(shaped, full);
    assert_eq!(
        kept.used, 1,
        "the replay on the other thread ran from the shape"
    );
}
