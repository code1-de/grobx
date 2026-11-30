//! unreached-test-paths, the item's test code through the CLI
//! (`iterations/0151-unreached-test-paths/plan.md`, _Test code_, test 4): a SIGINT that the
//! process inherited ignored stays ignored while its call runs (cli.20).

#![cfg(unix)]

use std::ffi::OsStr;
use std::fs;
use std::num::NonZeroUsize;
use std::time::Duration;

use grobx::{MonomialOrder, Params, Threads};

use crate::common::{crate_call, finish, ignoring_sigint, scratch, sigint, until, write_instance};
use crate::systems::dense;

// unreached-test-paths.2 design-checked -- test 4's SIGINT comes once the process has spent IN_THE_CALL of CPU time, not after a sleep from its start, which a loaded machine can leave inside the read, nor once the watch blocks SIGINT, which a process that inherited SIGINT ignored never does (cli.20) (log 0151-1)
/// The CPU time a process has spent once its call runs: its read of an instance file takes a
/// thousandth of it.
const IN_THE_CALL: Duration = Duration::from_millis(200);

/// The crate's call of `text` in grevlex on one thread under seed 7.
fn params() -> Params {
    Params::new(MonomialOrder::Grevlex, Threads::Count(NonZeroUsize::MIN), 7)
}

/// The CPU time, user and system, that process `pid` has spent: fields 14 and 15 of
/// `/proc/<pid>/stat`, which count clock ticks.
fn cpu_time(pid: u32) -> Duration {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
    // The fields after the command name, which stands in parentheses and may hold spaces, start
    // with field 3.
    let (_, rest) = stat
        .rsplit_once(')')
        .expect("the command name's parenthesis");
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let ticks: u64 = fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap();
    // SAFETY: sysconf reads a configuration value and changes nothing.
    let per_second = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let per_second = u64::try_from(per_second).expect("clock ticks a second");
    Duration::from_millis(ticks * 1000 / per_second)
}

/// Test 4, cli.20: a process that inherited SIGINT ignored, on an instance file of
/// `dense(7, 3, 65521, 1)`, whose call outlasts `IN_THE_CALL` in the test profile, takes a SIGINT
/// once it has spent `IN_THE_CALL` of CPU time, inside its call. The call goes on: exit 0, the
/// crate's basis, and nothing on standard error. `dense(8, 3, 65521, 1)` took past two minutes in
/// a debug build, `dense(6, 3, 65521, 1)` ended before `IN_THE_CALL` in the test profile.
#[test]
fn an_inherited_ignored_sigint_stays_ignored_in_the_call() {
    let text = dense(7, 3, 65521, 1);
    let long = write_instance(&scratch("sigint-ignored-call"), "long", &text);
    let child = ignoring_sigint(&[OsStr::new("--seed"), "1".as_ref(), long.as_os_str()])
        .spawn()
        .expect("the binary starts");
    let pid = child.id();
    until("the call running", || cpu_time(pid) >= IN_THE_CALL);
    sigint(&child);
    let ran = finish(child, Duration::from_secs(120));
    let mut p = params();
    p.options.seed = 1;
    assert_eq!(ran.code(), 0, "{ran:?}");
    assert_eq!(ran.stderr, "", "{ran:?}");
    assert_eq!(ran.stdout, crate_call(&text, &p).basis);
}
