//! q-text-threads' spread under a panic: a job of a spread text that panics, on the calling thread
//! or on a helper, raises the text's abort flag as it leaves, so the other jobs leave and the crew
//! resumes the panic on the caller (gf2-packed-reach-threads.14), not a call left waiting
//! forever for a piece the panicked job never writes or joins.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, ThreadId};

use crate::Stop;
use crate::budget::{Budget, Spend};
use crate::crew::Crew;
use crate::pieces::{Pieces, join};
use crate::reduce_threads_crew_tests::{PATIENCE, message, wait_for};

/// The helpers of the test's crew.
const HELPERS: usize = 3;

/// The pieces of the test's text: more than the ring of a crew of `HELPERS` helpers holds.
const SPREAD_PIECES: usize = 64;

/// A text of `SPREAD_PIECES` pieces of a byte each. The first piece written on the calling thread, where
/// `helper` is false, or on a helper, where it holds, panics; every piece written on the other
/// side waits until it has.
struct Panicking {
    caller: ThreadId,
    helper: bool,
    panicked: AtomicBool,
}

impl Pieces for Panicking {
    type Scratch = ();

    fn count(&self) -> usize {
        SPREAD_PIECES
    }

    fn write<S: Spend>(
        &self,
        k: usize,
        out: &mut Vec<u8>,
        (): &mut (),
        _: &mut S,
    ) -> Result<(), Stop> {
        let on_helper = thread::current().id() != self.caller;
        if on_helper == self.helper {
            // The first write on this side finds the flag down, and panics.
            assert!(
                self.panicked.swap(true, Ordering::SeqCst),
                "piece {k} panics"
            );
        } else {
            wait_for("the other side's panic", || {
                self.panicked.load(Ordering::SeqCst)
            });
        }
        out.push(b'x');
        Ok(())
    }
}

/// A spread text whose first piece on the calling thread panics, and one whose first piece on a
/// helper panics: the panic reaches the caller within `PATIENCE`.
#[test]
fn panics_in_the_spread() {
    for helper in [false, true] {
        let side = if helper {
            "a helper"
        } else {
            "the calling thread"
        };
        let (sent, got) = mpsc::channel();
        // A spread that hangs keeps its thread; the test fails past `PATIENCE` instead.
        thread::spawn(move || {
            let crew = Crew::spawn(HELPERS).expect("the system starts the helpers");
            let pieces = Panicking {
                caller: thread::current().id(),
                helper,
                panicked: AtomicBool::new(false),
            };
            let caught = panic::catch_unwind(AssertUnwindSafe(|| {
                join(
                    &pieces,
                    Some(&crew),
                    &mut Vec::new(),
                    &mut Budget::unbounded(),
                )
            }));
            sent.send(caught.map_err(|p| message(p.as_ref())))
                .expect("the test waits for the outcome");
        });
        let got = got
            .recv_timeout(PATIENCE)
            .unwrap_or_else(|_| panic!("a panic on {side}: the spread hangs"));
        let payload = got.expect_err("the panic reaches the caller");
        assert!(
            payload.starts_with("piece ") && payload.ends_with(" panics"),
            "a panic on {side}: {payload}"
        );
    }
}
