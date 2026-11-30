//! q-zero-denominator, the item's test code through the Python module: a
//! denominator 0 over ℚ raises `grobx.Invalid` naming `NoInverse` and its
//! generator, rather than run on, with and without a deadline (plan.md,
//! _Test code_).

use crate::wrapper::run;

/// The script ends itself after 20 s: the code before the item answered
/// none without a bound.
#[test]
fn a_denominator_0_raises() {
    run(r#"
import faulthandler
faulthandler.dump_traceback_later(20, exit=True)
for text, at in [("x\n0\nx+1/0\n", "0: x+1/0"), ("x,y\n0\nx+1/2,\ny-1/0\n", "1: y-1/0")]:
    for deadline in [None, 60000]:
        try:
            grobx.groebner(text, order="grevlex", threads=1, seed=1, deadline=deadline)
        except grobx.Invalid as e:
            want = f"NoInverse: a denominator that is 0, or 0 mod p, in generator {at}"
            assert str(e) == want, (str(e), text, deadline)
        else:
            raise AssertionError(f"no grobx.Invalid: {text!r}, deadline {deadline}")
"#);
}
