//! hard-memory-ceiling: a program whose global allocator is not
//! `grobx::Allocator`. A call with a memory ceiling refuses to start with
//! `Error::Memory`, a call without one returns its basis, and the
//! allocator holds nothing.

// the refusal under another global allocator is tested in a test binary of its own, which sets none, as the suite's global allocator is grobx's

use std::num::NonZeroUsize;

use grobx::{Error, MonomialOrder, Params, Threads};

#[test]
fn a_ceiling_under_another_allocator() {
    let text = "x,y\n65521\nx^2-y,\nx*y-1\n";
    let mut failed = Vec::new();
    let mut p = Params::new(MonomialOrder::Grevlex, Threads::Count(NonZeroUsize::MIN), 1);
    if let Err(e) = grobx::groebner(text, &p) {
        failed.push(format!("no ceiling: {e:?}"));
    }
    p.options.memory = Some(1 << 40);
    match grobx::groebner(text, &p) {
        Ok(outcome) => failed.push(format!("a ceiling: {outcome:?}")),
        Err(Error::Memory) => {}
        Err(e) => failed.push(format!("a ceiling: {e:?}")),
    }
    let held = grobx::held();
    if held != 0 {
        failed.push(format!("held {held} bytes"));
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
