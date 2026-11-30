//! The crew in a build without the feature `threads`, which starts no
//! thread: a type no value inhabits, so no task runs over it. A call that
//! asks for threads other than one is refused before it reads its instance
//! (`call::built`), so its budget holds one thread, and neither
//! `Budget::crew` nor a worker of the lift's replays is reached. A claim of
//! the crew is a type no value inhabits too.

use std::convert::Infallible;
use std::io;
use std::marker::PhantomData;
use std::thread::{Scope, ScopedJoinHandle};

use crate::crew::Part;
use crate::halt::Halt;

/// Its field is private, so outside this module rustc takes the crew for
/// inhabited: the test code that spawns a crew compiles without
/// unreachable-code warnings, and the code still knows no value of it.
pub(crate) struct Crew(Infallible);

impl Crew {
    pub(crate) fn spawn(_helpers: usize) -> Result<Crew, Halt> {
        Err(Halt::Threads)
    }

    pub(crate) fn helpers(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn claim(&self, _want: usize) -> Claim<'_> {
        match self.0 {}
    }
}

/// A claim of a crew no value inhabits: its field is private, as the
/// crew's is.
pub(crate) struct Claim<'a>(Infallible, PhantomData<&'a Crew>);

impl Claim<'_> {
    pub(crate) fn helpers(&self) -> usize {
        match self.0 {}
    }

    pub(crate) fn run<R>(self, _part: &Part<'_>, _own: impl FnOnce() -> R) -> R {
        match self.0 {}
    }
}

pub(crate) fn spawn_scoped<'scope, 'env, T: Send + 'scope>(
    _scope: &'scope Scope<'scope, 'env>,
    _f: impl FnOnce() -> T + Send + 'scope,
) -> io::Result<ScopedJoinHandle<'scope, T>> {
    Err(io::ErrorKind::Unsupported.into())
}
