About
=====

[![Crates.io](https://img.shields.io/crates/v/faer_gmres)](https://crates.io/crates/faer_gmres)
![status](https://github.com/wgurecky/faer-gmres/actions/workflows/rust.yml/badge.svg)

GMRES in rust using [faer](https://github.com/sarah-ek/faer-rs).

Solves real (`f32`, `f64`) and complex (`c32`, `c64`) linear systems of the form: $`Ax=b`$, where $`A`$ implements the faer [LinOp](https://docs.rs/faer/latest/faer/matrix_free/trait.LinOp.html) trait for matrix-free computation.

Use
===

Example use:

    use faer_gmres::gmres;
    use faer::prelude::*;
    use faer::sparse::*;

    // create faer sparse mat from triplets
    let a_test_triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(1, 1, 2.0),
        Triplet::new(2, 2, 3.0),
        ];
    let a_test = SparseColMat::<usize, f64>::try_new_from_triplets(
        3, 3,
        &a_test_triplets).unwrap();

    // rhs
    let b = faer::mat![
        [2.0],
        [2.0],
        [2.0],
        ];

    // init sol guess
    // Note: x is modified in-place, the result is stored in x
    let mut x = faer::mat![
        [0.0],
        [0.0],
        [0.0],
        ];

    let par = faer::get_global_parallelism();
    // the None args mean no left or right preconditioning
    let (err, iters) = gmres(a_test.as_ref(), b.as_ref(), x.as_mut(), 10, 1e-8, 0.0, None, None, par).unwrap();
    println!("Result x: {:?}", x);
    println!("Error x: {:?}", err);
    println!("Iters : {:?}", iters);

## Preconditioned GMRES:

Optional left (`m_left`) and right (`m_right`) preconditioners can be supplied individually or together for split preconditioning ($`M_L^{-1} A M_R^{-1} u = M_L^{-1} (b - A x_0)`$, $`x = x_0 + M_R^{-1} u`$). Preconditioners must implement the faer [Precond](https://docs.rs/faer/latest/faer/matrix_free/trait.Precond.html) trait:

    // continued from above...
    use faer_gmres::JacobiPrecond;
    let jacobi_pre = JacobiPrecond::new(a_test.as_ref());
    // Left preconditioning (monitors ||M_L^{-1}(b - A x)||)
    let (err, iters) = gmres(a_test.as_ref(), b.as_ref(), x.as_mut(), 10, 1e-8, 0.0, Some(&jacobi_pre), None, par).unwrap();
    // Right preconditioning (monitors the true residual ||b - A x||)
    let (err, iters) = gmres(a_test.as_ref(), b.as_ref(), x.as_mut(), 10, 1e-8, 0.0, None, Some(&jacobi_pre), par).unwrap();

See the [faer-precond](https://crates.io/crates/faer-precond) crate for additional preconditioners.

## Restarted GMRES:

A restarted GMRES routine is provided:

    use faer_gmres::restarted_gmres;
    let max_inner = 30;
    let max_outer = 50;
    let (err, iters) = restarted_gmres(
        a_test.as_ref(), b.as_ref(), x.as_mut(), max_inner, max_outer, 1e-8, 0.0, None, None, par).unwrap();

This will repeatedly call the inner GMRES routine, using the previous outer iteration's solution as the inital guess for the next outer solve.  The current implementation of restarted GMRES in this package can reduce the memory requirements needed, but slow convergence.

TODO
====

- Python bindings
- Additional tests
- Benchmarks
- Performance improvements

Notes
=====

For best performance, it is recommended to add the following to your cargo `.config`:

    [target.x86_64-unknown-linux-gnu]
    rustflags=["-Ctarget-cpu=native"]

References and Credits
=======================

This package is an adaptation of GMRES implementation by RLando:

- https://github.com/RLado/GMRES
- https://crates.io/crates/gmres

License
=======

MIT
