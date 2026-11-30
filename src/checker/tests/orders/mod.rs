//! Test code for the orders (`checker-orders`): the matrices of grevlex and
//! lex that the checker is told as `Order::Matrix`.

/// Grevlex's matrix on n variables, as monagan-2007 §2.1 writes it: a row of
/// ones, then −1 at the last variable, at the one before it, and so on to
/// the second.
pub fn grevlex_matrix(n: usize) -> Vec<Vec<i64>> {
    let mut rows = vec![vec![1; n]];
    for i in 1..n {
        let mut row = vec![0; n];
        row[n - i] = -1;
        rows.push(row);
    }
    rows
}

/// Lex's matrix on n variables, the identity.
pub fn lex_matrix(n: usize) -> Vec<Vec<i64>> {
    (0..n)
        .map(|i| (0..n).map(|j| i64::from(i == j)).collect())
        .collect()
}
