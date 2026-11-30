//! Sub-item 2: the F4 engine through `groebner`, without cofactors. Its
//! bases are compared with hand-computed texts (f4-gfp.41).

use grobx::{Error, MonomialOrder};

use crate::common::{P, TINY, basis, dense, params, run};

#[test]
fn the_tiny_instance() {
    assert_eq!(basis(TINY), "[y^2+65520*x,\nx*y+1,\nx^2+y]:\n");
}

#[test]
fn the_zero_ideal() {
    for text in [
        "x,y\n65521\n0\n",
        "x,y\n7\n0,\n0\n",
        "x,y\n65521\n",
        "x\n2\nx+x\n",
    ] {
        assert_eq!(basis(text), "[]:\n", "{text:?}");
    }
}

#[test]
fn the_unit_ideal() {
    for text in [
        "x,y\n65521\nx*y-1,\nx\n",
        "x\n2\nx,\nx+1\n",
        "x,y\n65521\n5\n",
        "x,y\n65521\nx^2+y,\nx*y+1,\n7\n",
        "x,y,z\n65521\nx*y-1,\nx*z,\ny*z-1,\nz^2\n",
    ] {
        assert_eq!(basis(text), "[1]:\n", "{text:?}");
    }
}

#[test]
fn input_already_a_groebner_basis() {
    assert_eq!(basis("x,y\n65521\nx+y,\ny^2+1\n"), "[x+y,\ny^2+1]:\n");
    assert_eq!(basis("x,y\n65521\ny^2+1,\nx+y\n"), "[x+y,\ny^2+1]:\n");
    // a reduced basis is its own reduced basis
    let text = dense(3, 3, P, 1);
    let reduced = basis(&text);
    let names = text.lines().next().unwrap();
    let elements = reduced
        .trim_end()
        .trim_start_matches('[')
        .trim_end_matches("]:");
    let again = format!("{names}\n{P}\n{elements}\n");
    assert_eq!(basis(&again), reduced);
}

#[test]
fn duplicates_and_scalar_multiples() {
    let want = basis(TINY);
    assert_eq!(basis("x,y\n65521\nx^2+y,\nx^2+y,\nx*y+1\n"), want);
    assert_eq!(basis("x,y\n65521\n2*x^2+2*y,\nx*y+1,\n3*x*y+3\n"), want);
    assert_eq!(basis("x,y\n65521\nx*y+1,\nx^2+y\n"), want);
}

#[test]
fn one_variable_gives_the_gcd() {
    assert_eq!(basis("x\n65521\nx^3-1,\nx^2-1\n"), "[x+65520]:\n");
    assert_eq!(basis("x\n7\nx^4-1,\nx^6-1\n"), "[x^2+6]:\n");
    assert_eq!(basis("x\n65521\nx^5+x+1\n"), "[x^5+x+1]:\n");
}

/// Coprime leading monomials, whose lcm x^20000·y^20000 `Dense16` cannot
/// hold: the plain run's product criterion drops the pair, and the
/// signature run the S-pair, whose Koszul signature it cannot hold either.
/// The input is its own basis. `formats.rs` holds x^20000·y − 1 and
/// x·y^20000 − 1, whose pair is not coprime (monomial-formats.7).
#[test]
fn a_coprime_pair_past_the_format() {
    for signatures in [true, false] {
        let mut p = params(1);
        p.options.signatures = signatures;
        let outcome = run("x,y\n65521\nx^20000-y,\ny^20000-x\n", &p);
        assert_eq!(
            outcome.basis, "[y^20000+65520*x,\nx^20000+65520*y]:\n",
            "signatures {signatures}"
        );
    }
}

#[test]
fn what_the_engine_refuses() {
    let order = |name: &str| name.parse::<MonomialOrder>();
    assert!(matches!(order("degneglex"), Err(Error::Order { .. })));
    assert!(matches!(order("degrevlex"), Err(Error::Order { .. })));
    // 0, Q, is taken since q-lift; 4 is composite, and 2^31 is no prime.
    for p in ["4", "2147483648"] {
        let text = format!("x,y\n{p}\nx^2+y,\nx*y+1\n");
        assert!(
            matches!(
                grobx::groebner(&text, &params(1)),
                Err(Error::Characteristic { .. })
            ),
            "characteristic {p}"
        );
    }
    assert!(matches!(
        grobx::groebner("x\n7\nx+y\n", &params(1)),
        Err(Error::UnknownVariable { .. })
    ));
}
