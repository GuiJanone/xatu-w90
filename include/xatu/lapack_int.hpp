#pragma once
#include <cstdint>

/**
 * Integer type of the LAPACK/BLAS library Xatu is linked against, used by Xatu's own direct LAPACK calls.
 * Default (LP64): 32-bit. With an ILP64 library (64-bit integers) build with `make ILP64=1`, which defines
 * XATU_ILP64 together with ARMA_BLAS_64BIT_INT, so that Armadillo's calls and Xatu's own use the same width.
 *
 * The BSE eigensolvers (zhetrd + MRRR + zunmtr, Cholesky, triangular solves) need only O(N) workspace, so LP64
 * is enough for them; ILP64 matters for libraries built that way and for Armadillo's own dense routines.
 */
#ifdef XATU_ILP64
  #ifndef ARMA_BLAS_64BIT_INT
    #error "XATU_ILP64 requires ARMA_BLAS_64BIT_INT (Armadillo must pass 64-bit integers to the same library)"
  #endif
  typedef long long lapack_int;   // same type as Armadillo's blas_int under ARMA_BLAS_64BIT_INT
  static_assert(sizeof(lapack_int) == 8, "ILP64 needs a 64-bit lapack_int");
#else
  #ifdef ARMA_BLAS_64BIT_INT
    #error "ARMA_BLAS_64BIT_INT without XATU_ILP64: Xatu's own LAPACK calls would pass 32-bit integers (use make ILP64=1)"
  #endif
  typedef int lapack_int;
#endif
