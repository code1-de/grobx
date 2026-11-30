//! `grobx_params.error` through the C interface: with `GROBX_CHECKER_ON`,
//! 0 is the exact checker and a number in (0, 1) the checker at that error
//! bound, and each certifies a true result. `misuse.rs` has the bound the
//! interface refuses.

use grobx::{CheckerMode, MonomialOrder};
use grobxc::{GROBX_OK, GROBX_STOP_NONE};

use crate::common::{Args, drive, scratch};
use crate::systems::dense;

#[test]
fn zero_and_a_bound_certify() {
    let dir = scratch("checker-values");
    for error in [0.0, 1e-20, 0.5] {
        let mut args = Args::new(MonomialOrder::Grevlex, 7);
        args.checker = CheckerMode::from_error(error);
        let (got, _) = drive(&dir, &dense(3, 3, 65521, 1), &args);
        assert_eq!(
            (got.status, got.stopped),
            (GROBX_OK, GROBX_STOP_NONE),
            "{error}: {got:?}"
        );
        assert!(got.basis.is_some(), "{error}: {got:?}");
    }
}
