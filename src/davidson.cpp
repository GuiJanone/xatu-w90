#include "xatu/davidson.hpp"
#include <limits>
#include <random>

extern "C" void dstebz_(char* range, char* order, arma::blas_int* n, double* vl, double* vu, arma::blas_int* il,
                        arma::blas_int* iu, double* abstol, double* d, double* e, arma::blas_int* m, arma::blas_int* nsplit,
                        double* w, arma::blas_int* iblock, arma::blas_int* isplit, double* work, arma::blas_int* iwork,
                        arma::blas_int* info, std::size_t, std::size_t);

extern "C" void zstein_(arma::blas_int* n, double* d, double* e, arma::blas_int* m, double* w, arma::blas_int* iblock,
                        arma::blas_int* isplit, std::complex<double>* z, arma::blas_int* ldz, double* work,
                        arma::blas_int* iwork, arma::blas_int* ifail, arma::blas_int* info);

extern "C" void zhetrd_(char* uplo, arma::blas_int* n, std::complex<double>* a, arma::blas_int* lda, double* d,
                        double* e, std::complex<double>* tau, std::complex<double>* work, arma::blas_int* lwork,
                        arma::blas_int* info, std::size_t);

extern "C" void zstemr_(char* jobz, char* range, arma::blas_int* n, double* d, double* e, double* vl, double* vu,
                        arma::blas_int* il, arma::blas_int* iu, arma::blas_int* m, double* w, std::complex<double>* z,
                        arma::blas_int* ldz, arma::blas_int* nzc, arma::blas_int* isuppz, arma::blas_int* tryrac, double* work,
                        arma::blas_int* lwork, arma::blas_int* iwork, arma::blas_int* liwork, arma::blas_int* info,
                        std::size_t, std::size_t);

extern "C" void zunmtr_(char* side, char* uplo, char* trans, arma::blas_int* m, arma::blas_int* n, std::complex<double>* a,
                        arma::blas_int* lda, std::complex<double>* tau, std::complex<double>* c, arma::blas_int* ldc,
                        std::complex<double>* work, arma::blas_int* lwork, arma::blas_int* info,
                        std::size_t, std::size_t, std::size_t);
#include "xatu/lapack_int.hpp"
#include <algorithm>

namespace xatu {

void davidson_method(
    arma::vec& eigval, 
    arma::cx_mat& eigvec, 
    const arma::cx_mat& mat, 
    int neigval, 
    double tol){

    int max_iterations = mat.n_rows/2;
    int k = neigval * 2;
        
    if(!mat.is_hermitian()){
        throw std::invalid_argument("davidson_method: provided matrix must be hermitian");
    }
    
    arma::cx_mat guess_eigvec = arma::eye<arma::cx_mat>(mat.n_rows, k);
    arma::cx_mat proyected_matrix;
    arma::vec aux_eigval = arma::ones(neigval);
    arma::cx_mat Q, R;

    for(int i = 0; i < max_iterations; i++){

        // QR decomposition
        Q.clear();
        arma::qr_econ(Q, R, guess_eigvec);

        // Proyect matrix on
        proyected_matrix = Q.t()*mat*Q;
        arma::eig_sym(eigval, eigvec, proyected_matrix);

        // Add new eigvec to guess
        eigvec = Q.cols(0, (i + 1)*k - 1) * eigvec.cols(0, k - 1);
        for (int j = 0; j < k; j++){
            arma::cx_mat w = (mat - eigval(j)*arma::eye<arma::cx_mat>(mat.n_rows, mat.n_cols))*eigvec.col(j);
            arma::cx_vec normalized_w = w/(eigval(j) - mat(j, j));
            Q.insert_cols(Q.n_cols, normalized_w);
        }

        // Check convergence
        if(arma::norm(eigval.subvec(0, neigval - 1) - aux_eigval) < tol){
            break;
        }

        // Prepare data for next iteration
        aux_eigval = eigval.subvec(0, neigval - 1);
        guess_eigvec.clear();
        guess_eigvec = Q;

        if (i == max_iterations - 1){
            std::cout << "Reached maximum number of iterations" << std::endl;
        }
    }

    // Store final eigenvectors
    eigval = eigval.subvec(0, neigval - 1);
    arma::cout << eigvec.n_rows << arma::endl;
    arma::cout << eigvec.n_cols << arma::endl;
};

// Restores the lower triangle and the diagonal that LAPACK overwrote, from the untouched upper triangle
static void restore_from_upper(arma::cx_mat& mat, const arma::cx_vec& diagonal){
    #pragma omp parallel for
    for (arma::uword j = 0; j < mat.n_cols; j++){
        mat(j, j) = diagonal(j);
        for (arma::uword i = j + 1; i < mat.n_rows; i++){
            mat(i, j) = std::conj(mat(j, i));
        }
    }
}

// MRRR (zstemr) for the eigenpairs il..iu of the tridiagonal matrix (d, e); d and e are overwritten
static arma::blas_int zstemr_range(arma::vec& d, arma::vec& e, arma::blas_int il, arma::blas_int iu,
                                   arma::blas_int& m, arma::vec& w, arma::cx_mat& z){
    char jobz = 'V', range = 'I';
    arma::blas_int n = d.n_elem, ldz = z.n_rows, nzc = z.n_cols, info = 0, lwork = -1, liwork = -1, iquery = 0;
    double vl = 0, vu = 0, rquery = 0;
    arma::blas_int tryrac = 1;
    arma::Col<arma::blas_int> isuppz(2*nzc);
    zstemr_(&jobz, &range, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, w.memptr(), z.memptr(), &ldz,
            &nzc, isuppz.memptr(), &tryrac, &rquery, &lwork, &iquery, &liwork, &info, 1, 1);
    if (info != 0) return info;
    arma::vec work(std::max<arma::blas_int>((arma::blas_int)rquery, 1));
    arma::Col<arma::blas_int> iwork(std::max<arma::blas_int>(iquery, 1));
    lwork = work.n_elem;
    liwork = iwork.n_elem;
    zstemr_(&jobz, &range, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, w.memptr(), z.memptr(), &ldz,
            &nzc, isuppz.memptr(), &tryrac, work.memptr(), &lwork, iwork.memptr(), &liwork, &info, 1, 1);
    return info;
}

/**
 * Lowest nstates eigenpairs of a Hermitian matrix.
 * @details eig_sym calls zheevd, whose workspace grows as N^2 and overflows the 32-bit LAPACK
 * integers above N = 32766. Here the workspace grows linearly with N, so the only N^2 array is
 * the matrix itself: zhetrd reduces it to tridiagonal form T (the costly, parallel step), zstemr
 * (MRRR) computes the lowest nstates eigenpairs of T, and zunmtr transforms the eigenvectors back.
 * LAPACK zheevr does the same only for the whole spectrum; for a subset it switches to bisection
 * and inverse iteration (dstebz + zstein), whose reorthogonalization of clustered eigenvalues is
 * serial and can take hours in a dense continuum.
 * MRRR can fail on very tight clusters (zstemr INFO = 2x, LAPACK Working Note 163), which exact
 * symmetry degeneracies produce. It is then retried on T with a fixed-seed relative perturbation
 * of 1e-12, then 1e-10: the eigenvectors are exact for a matrix within that distance of T, and the
 * eigenvalues, recomputed as Rayleigh quotients of the unperturbed T, are accurate to its square.
 * Bisection and inverse iteration on T are the last resort.
 * LAPACK overwrites the lower triangle and the diagonal of the matrix; both are restored from
 * the untouched upper triangle, so the matrix is unchanged on return without a second copy.
 * @param eigval Lowest nstates eigenvalues, ascending.
 * @param eigvec Corresponding eigenvectors, one per column.
 * @param mat Hermitian matrix, unchanged on return.
 * @param nstates Number of eigenpairs to compute.
 */
void lowest_eigenpairs(arma::vec& eigval, arma::cx_mat& eigvec, arma::cx_mat& mat, int nstates){

    if (mat.n_rows != mat.n_cols || mat.n_rows > (arma::uword)std::numeric_limits<arma::blas_int>::max()){
        throw std::invalid_argument("lowest_eigenpairs: the matrix must be square and fit the LAPACK integers.");
    }
    if (nstates < 1 || (arma::uword)nstates > mat.n_rows){
        throw std::invalid_argument("lowest_eigenpairs: nstates must be between 1 and the matrix dimension.");
    }

    char uplo = 'L', side = 'L', trans = 'N';
    arma::blas_int n = mat.n_rows, info = 0, m = 0;
    const arma::cx_vec diagonal = mat.diag();

    // Tridiagonal reduction
    arma::vec d(n), e(n);
    arma::cx_vec tau(std::max<arma::blas_int>(n - 1, 1));
    std::complex<double> query;
    arma::blas_int lwork = -1;
    zhetrd_(&uplo, &n, mat.memptr(), &n, d.memptr(), e.memptr(), tau.memptr(), &query, &lwork, &info, 1);
    arma::cx_vec work(std::max<arma::blas_int>((arma::blas_int)std::real(query), 1));
    lwork = work.n_elem;
    zhetrd_(&uplo, &n, mat.memptr(), &n, d.memptr(), e.memptr(), tau.memptr(), work.memptr(), &lwork, &info, 1);
    if (info != 0){
        restore_from_upper(mat, diagonal);
        throw std::runtime_error("lowest_eigenpairs: zhetrd failed, info = " + std::to_string(info));
    }
    const arma::vec d0 = d, e0 = e;

    // MRRR for the lowest nstates
    arma::vec w(n);
    eigvec.set_size(n, nstates);
    info = zstemr_range(d, e, 1, nstates, m, w, eigvec);

    // Retry on T perturbed, eigenvalues as Rayleigh quotients of the unperturbed T
    bool perturbed = false;
    for (double delta : {1E-12, 1E-10}){
        if (info == 0 && m == nstates) break;
        std::cout << "\nzstemr failed (info = " << info << ", " << m << " of " << nstates
                  << " eigenpairs); retrying with T perturbed by a relative " << delta << "... " << std::flush;
        std::mt19937_64 gen(12345);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        for (arma::blas_int i = 0; i < n; i++){
            d(i) = d0(i)*(1.0 + delta*uniform(gen));
            e(i) = e0(i)*(1.0 + delta*uniform(gen));
        }
        info = zstemr_range(d, e, 1, nstates, m, w, eigvec);
        perturbed = info == 0 && m == nstates;
    }
    if (perturbed){
        // zstemr returns real vectors in the complex Z
        #pragma omp parallel for
        for (arma::blas_int j = 0; j < m; j++){
            const std::complex<double>* z = eigvec.colptr(j);
            double num = 0, den = 0;
            for (arma::blas_int i = 0; i < n; i++){
                double tz = d0(i)*z[i].real();
                if (i > 0) tz += e0(i - 1)*z[i - 1].real();
                if (i < n - 1) tz += e0(i)*z[i + 1].real();
                num += z[i].real()*tz;
                den += z[i].real()*z[i].real();
            }
            w(j) = num/den;
        }
    }

    // Last resort: bisection and inverse iteration on T, as zheevr does for a subset (slow for large clusters)
    const bool bisection = info != 0 || m != nstates;
    if (bisection){
        std::cout << "\nzstemr failed again (info = " << info << "); using bisection and inverse iteration, "
                  << "which can be much slower... " << std::flush;
        char range = 'I', order = 'B';
        arma::blas_int il = 1, iu = nstates, nsplit = 0;
        double vl = 0, vu = 0, abstol = 0;
        d = d0;
        e = e0;
        arma::Col<arma::blas_int> iblock(n), isplit(n), iwork(3*n);
        arma::vec rwork(5*n);
        dstebz_(&range, &order, &n, &vl, &vu, &il, &iu, &abstol, d.memptr(), e.memptr(), &m, &nsplit, w.memptr(),
                iblock.memptr(), isplit.memptr(), rwork.memptr(), iwork.memptr(), &info, 1, 1);
        if (info == 0){
            // Eigenvalues tied with number nstates are all returned, so m can exceed nstates
            eigvec.set_size(n, m);
            arma::Col<arma::blas_int> ifail(std::max<arma::blas_int>(m, 1));
            zstein_(&n, d.memptr(), e.memptr(), &m, w.memptr(), iblock.memptr(), isplit.memptr(), eigvec.memptr(), &n,
                    rwork.memptr(), iwork.memptr(), ifail.memptr(), &info);
        }
        if (info != 0){
            restore_from_upper(mat, diagonal);
            throw std::runtime_error("lowest_eigenpairs: bisection and inverse iteration failed, info = " + std::to_string(info));
        }
    }

    // Back to the original basis with the reflectors left by zhetrd
    arma::blas_int ncols = m;
    lwork = -1;
    zunmtr_(&side, &uplo, &trans, &n, &ncols, mat.memptr(), &n, tau.memptr(), eigvec.memptr(), &n,
            &query, &lwork, &info, 1, 1, 1);
    work.set_size(std::max<arma::blas_int>((arma::blas_int)std::real(query), 1));
    lwork = work.n_elem;
    zunmtr_(&side, &uplo, &trans, &n, &ncols, mat.memptr(), &n, tau.memptr(), eigvec.memptr(), &n,
            work.memptr(), &lwork, &info, 1, 1, 1);
    restore_from_upper(mat, diagonal);
    if (info != 0){
        throw std::runtime_error("lowest_eigenpairs: zunmtr failed, info = " + std::to_string(info));
    }

    eigval = w.head(m);
    if ((perturbed || bisection) && !eigval.is_sorted()){
        // Bisection orders by split block, and Rayleigh quotients can swap tied pairs. Columns are
        // permuted in place, cycle by cycle, since a copy of the eigenvectors could double their memory.
        const arma::uvec order = arma::stable_sort_index(eigval);
        eigval = eigval(order);
        std::vector<char> done(m, 0);
        arma::cx_vec column(n);
        for (arma::blas_int start = 0; start < m; start++){
            if (done[start]) continue;
            column = eigvec.col(start);
            arma::blas_int j = start;
            while (true){
                done[j] = 1;
                const arma::blas_int source = order(j);
                if (source == start){ eigvec.col(j) = column; break; }
                eigvec.col(j) = eigvec.col(source);
                j = source;
            }
        }
    }
    if (m > nstates){
        eigval.resize(nstates);
        eigvec.resize(n, nstates);
    }
}


// Attempt at optimizing davidson_method with claude
void davidson_method_new(
    arma::vec&          eigval,
    arma::cx_mat&       eigvec,
    const arma::cx_mat& mat,
    int                 neigval,
    double              tol)
{
    const int n       = mat.n_rows;
    const int max_sub = std::min(n, std::max(neigval * 10, 50));
    const int max_iter = 300;
    
    if (!mat.is_hermitian(1e-10))
        throw std::invalid_argument("davidson_method: matrix must be Hermitian");
    
    // Cache diagonal for preconditioner
    arma::cx_vec diag = mat.diag();
    
    // ----------------------------------------------------------------
    // Initial subspace: use neigval unit vectors (not 2*neigval).
    // Starting with the identity columns biases toward the natural
    // basis which can break degeneracies — use a random unitary start
    // for robustness with degenerate eigenvalues.
    // ----------------------------------------------------------------
    arma::cx_mat V(n, neigval, arma::fill::zeros);
    {
        arma::cx_mat rnd = arma::randn<arma::cx_mat>(n, neigval);
        arma::cx_mat Qinit, Rinit;
        arma::qr_econ(Qinit, Rinit, rnd);
        V = Qinit;
    }
    
    arma::vec    ritz_old = arma::vec(neigval, arma::fill::value(1e10));
    arma::cx_mat AV(n, 0);       // mat*V, grown incrementally
    arma::vec    theta;
    arma::cx_mat s;
    
    for (int iter = 0; iter < max_iter; iter++) {
        
        // ----------------------------------------------------------------
        // V is orthonormal by construction: the start is a thin QR, a restart takes Ritz vectors
        // (V s with s unitary), and each correction vector is orthogonalised against the current V
        // (double Gram-Schmidt) and normalised before it is appended, or dropped if it is negligible.
        // No re-orthonormalisation here: a QR of V rewrites its columns (a phase per column, and the
        // dropped columns of a rank cut) while AV below keeps A times the OLD columns, so V^H AV was
        // no longer the projected matrix and the Ritz values were wrong (hBN 20x20: -5.3357 eV
        // returned for an exact lowest eigenvalue of +5.3357 eV).
        // ----------------------------------------------------------------
        
        // ----------------------------------------------------------------
        // Incremental mat-vec: only multiply columns added since last iter
        // ----------------------------------------------------------------
        int old_cols = (int)AV.n_cols;
        int new_cols = (int)V.n_cols;
        AV.resize(n, new_cols);
        for (int c = old_cols; c < new_cols; c++)
            AV.col(c) = mat * V.col(c);
        
        // ----------------------------------------------------------------
        // Rayleigh-Ritz projection and diagonalisation
        // H_proj is Hermitian by construction (V^H A V with A Hermitian)
        // ----------------------------------------------------------------
        arma::cx_mat H_proj = V.t() * AV;
        // Enforce exact Hermitian symmetry to avoid eig_sym drift
        H_proj = 0.5 * (H_proj + H_proj.t());
        arma::eig_sym(theta, s, H_proj);
        
        // Ritz vectors in full space for all neigval targets
        arma::cx_mat ritz = V * s.cols(0, neigval - 1);
        
        // ----------------------------------------------------------------
        // Convergence: check residual norm for each target vector,
        // not just eigenvalue difference. This correctly handles
        // degenerate subspaces where eigenvalues converge before
        // eigenvectors are properly separated.
        // ----------------------------------------------------------------
        arma::cx_mat AX = AV * s.cols(0, neigval - 1);
        arma::vec res_norms(neigval);
        for (int j = 0; j < neigval; j++){
            arma::cx_vec r = AX.col(j) - theta(j) * ritz.col(j);
            res_norms(j) = arma::norm(r);
        }
        
        if (iter > 0 && arma::max(res_norms) < tol) {
            eigval = theta.subvec(0, neigval - 1);
            eigvec = ritz;
            return;
        }
        ritz_old = theta.subvec(0, neigval - 1);
        
        // ----------------------------------------------------------------
        // Subspace restart: collapse to neigval Ritz vectors
        // ----------------------------------------------------------------
        if ((int)V.n_cols >= max_sub) {
            AV = AV * s.cols(0, neigval - 1);  // A*(V*s) = (AV)*s
            V  = ritz;
            continue;
        }
        
        // ----------------------------------------------------------------
        // Correction vectors for ALL neigval targets (not k=2*neigval).
        // Using more targets than needed inflates the subspace and can
        // introduce spurious mixing of degenerate states.
        // Preconditioner: t_j = (D - theta_j I)^{-1} r_j
        // ----------------------------------------------------------------
        for (int j = 0; j < neigval; j++) {
            arma::cx_vec r = AX.col(j) - theta(j) * ritz.col(j);
            
            arma::cx_vec t(n);
            for (int row = 0; row < n; row++) {
                std::complex<double> denom = diag(row) - theta(j);
                t(row) = (std::abs(denom) > 1e-10) ? r(row) / denom : r(row);
            }
            
            // Orthogonalise against current V (double Gram-Schmidt for stability)
            t -= V * (V.t() * t);
            t -= V * (V.t() * t);
            double nt = arma::norm(t);
            if (nt > 1e-12)
                V.insert_cols(V.n_cols, t / nt);
        }
    }
    
    std::cerr << "davidson_method: did not converge in " << max_iter
    << " iterations. Returning best approximation." << std::endl;
    eigval = theta.subvec(0, neigval - 1);
    eigvec = V * s.cols(0, neigval - 1);
};


/**
 * Eigenpairs il..iu (1-based, ascending) of the Hermitian matrix H, which is destroyed: Householder reduction to
 * a real tridiagonal matrix (zhetrd), MRRR on that matrix for the index range il..iu only (zstemr), and
 * back-transformation of the eigenvectors (zunmtr).
 * @details This is the algorithm of LAPACK zheevr, except that zheevr uses MRRR only when the WHOLE spectrum is
 * requested: for an index subset it switches to bisection and inverse iteration (dstebz + zstein). zstein
 * reorthogonalises every eigenvector against all previous ones of its cluster (eigenvalues closer than
 * 1e-3 ||T||), single threaded and memory bound, so its cost grows as n m^2 when the wanted eigenvalues lie in a
 * dense continuum, where they form one cluster. Measured with LAPACK zheevr (OpenBLAS) on random Hermitian
 * matrices, 81% of the spectrum: 1.3x the cost of the whole spectrum at n = 2000, 8.8x at n = 8000; a full BSE of
 * dimension 71442 with 58200 wanted eigenvalues spent more than a day in zstein. MRRR keeps O(n m) for any index
 * range. If zstemr reports a failure, the same eigenpairs are recomputed with dstebz + zstein (the zheevr path) on
 * a saved copy of the tridiagonal matrix.
 * @param H Hermitian matrix (upper triangle referenced), overwritten.
 * @param il, iu 1-based index range, 1 <= il <= iu <= n.
 * @param eigval On return the m_found eigenvalues, ascending.
 * @param eigvec On return the corresponding orthonormal eigenvectors (n x m_found).
 */
static void hermitian_eig_index_range(arma::cx_mat& H, lapack_int il, lapack_int iu,
                                      arma::vec& eigval, arma::cx_mat& eigvec){

    lapack_int n = H.n_rows, lda = n, info = 0;
    lapack_int nwant = iu - il + 1;
    char U = 'U', V = 'V', I = 'I', B = 'B', L = 'L', N = 'N';

    // 1. Tridiagonal reduction H = Q T Q^H
    arma::vec d(n), e(n);                                   // e(n) is used as workspace by zstemr
    arma::cx_vec tau(std::max<lapack_int>(1, n - 1));
    lapack_int lwork = -1;
    std::complex<double> wquery;
    zhetrd_(&U, &n, H.memptr(), &lda, d.memptr(), e.memptr(), tau.memptr(), &wquery, &lwork, &info, 1);
    if(info != 0) throw std::runtime_error("zhetrd workspace query failed with info=" + std::to_string(info));
    lwork = std::max<lapack_int>(1, (lapack_int)wquery.real());
    {
        arma::cx_vec work(lwork);
        zhetrd_(&U, &n, H.memptr(), &lda, d.memptr(), e.memptr(), tau.memptr(), work.memptr(), &lwork, &info, 1);
    }
    if(info != 0) throw std::runtime_error("zhetrd failed with info=" + std::to_string(info));
    const arma::vec d0 = d, e0 = e;                         // zstemr overwrites d and e

    // 2. Eigenpairs il..iu of T by MRRR. W must have length n.
    eigval.set_size(n);
    eigvec.set_size(n, nwant);
    lapack_int m = 0, ldz = n, nzc = nwant, tryrac = 1;
    std::vector<lapack_int> isuppz(2*std::max<lapack_int>(1, nwant));
    double vl = 0.0, vu = 0.0, rquery = 0.0;
    lapack_int iquery = 0, lrwork = -1, liwork = -1;
    zstemr_(&V, &I, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, eigval.memptr(), eigvec.memptr(), &ldz,
            &nzc, isuppz.data(), &tryrac, &rquery, &lrwork, &iquery, &liwork, &info, 1, 1);
    if(info != 0) throw std::runtime_error("zstemr workspace query failed with info=" + std::to_string(info));
    lrwork = std::max<lapack_int>(1, (lapack_int)rquery);
    liwork = std::max<lapack_int>(1, iquery);
    {
        arma::vec rwork(lrwork);
        std::vector<lapack_int> iwork(liwork);
        zstemr_(&V, &I, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, eigval.memptr(), eigvec.memptr(), &ldz,
                &nzc, isuppz.data(), &tryrac, rwork.memptr(), &lrwork, iwork.data(), &liwork, &info, 1, 1);
    }

    // 2b. MRRR can fail on very tight clusters, eigenvalues equal to almost working precision (Dhillon, Parlett and
    // Voemel, LAPACK Working Note 163; INFO = 2x from zlarrv: no relatively robust representation for a child of
    // the cluster). Exact degeneracies of the full matrix (lattice symmetry) become such clusters of the tridiagonal
    // matrix when it does not split. A random relative perturbation of d and e of size delta separates them; the
    // eigenvectors are then exact for a matrix within delta ||T|| of T and the eigenvalues, recomputed below as
    // Rayleigh quotients with the unperturbed T, are accurate to O(delta^2). Fixed seed: reproducible.
    bool perturbed = false;
    for(double delta : {1E-12, 1E-10}){
        if(info == 0 && m == nwant) break;
        std::cerr << std::endl << "Note: MRRR (zstemr) failed for eigenvalues " << il << ".." << iu << " (info = " << info
                  << ", " << m << " found); retrying on the tridiagonal matrix perturbed by a relative " << delta
                  << "." << std::endl;
        std::mt19937_64 gen(12345);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);
        for(lapack_int i = 0; i < n; i++){
            d(i) = d0(i)*(1.0 + delta*uni(gen));
            e(i) = e0(i)*(1.0 + delta*uni(gen));
        }
        arma::vec rwork(lrwork);
        std::vector<lapack_int> iwork(liwork);
        tryrac = 1;
        zstemr_(&V, &I, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, eigval.memptr(), eigvec.memptr(), &ldz,
                &nzc, isuppz.data(), &tryrac, rwork.memptr(), &lrwork, iwork.data(), &liwork, &info, 1, 1);
        perturbed = (info == 0 && m == nwant);
    }
    if(perturbed){
        // Rayleigh quotients with the unperturbed T (zstemr returns real vectors in the complex Z)
        #pragma omp parallel for
        for(lapack_int j = 0; j < m; j++){
            const std::complex<double>* z = eigvec.colptr(j);
            double num = 0.0, den = 0.0;
            for(lapack_int i = 0; i < n; i++){
                double zi = z[i].real();
                double tz = d0(i)*zi;
                if(i > 0) tz += e0(i - 1)*z[i - 1].real();
                if(i < n - 1) tz += e0(i)*z[i + 1].real();
                num += zi*tz;
                den += zi*zi;
            }
            eigval(j) = num/den;
        }
        std::cerr << "Note: the perturbed MRRR succeeded." << std::endl;
    }

    // 2c. Last resort: bisection + inverse iteration, as zheevr does for an index subset (slow for large clusters)
    const bool fallback = (info != 0 || m != nwant);
    if(fallback){
        std::cerr << std::endl << "Note: MRRR (zstemr) failed for eigenvalues " << il << ".." << iu << " (info = " << info
                  << ", " << m << " found); recomputing them with bisection and inverse iteration (dstebz + zstein), "
                  << "which can be much slower." << std::endl;
        d = d0;
        e = e0;
        double abstol = 0.0;
        lapack_int nsplit = 0;
        std::vector<lapack_int> iblock(n), isplit(n), iwork(3*n);
        arma::vec work(5*n);
        dstebz_(&I, &B, &n, &vl, &vu, &il, &iu, &abstol, d.memptr(), e.memptr(), &m, &nsplit, eigval.memptr(),
                iblock.data(), isplit.data(), work.memptr(), iwork.data(), &info, 1, 1);
        if(info != 0) throw std::runtime_error("dstebz failed with info=" + std::to_string(info));
        if(m > nwant) eigvec.set_size(n, m);
        std::vector<lapack_int> ifail(std::max<lapack_int>(1, m));
        d = d0;
        e = e0;
        zstein_(&n, d.memptr(), e.memptr(), &m, eigval.memptr(), iblock.data(), isplit.data(), eigvec.memptr(), &ldz,
                work.memptr(), iwork.data(), ifail.data(), &info);
        if(info < 0) throw std::runtime_error("zstein failed with info=" + std::to_string(info));
        if(info > 0) std::cerr << "Warning: zstein: " << info << " eigenvector(s) did not converge." << std::endl;
    }

    // 3. Back-transformation Z <- Q Z
    lapack_int ncol = m, ldc = n;
    lwork = -1;
    zunmtr_(&L, &U, &N, &n, &ncol, H.memptr(), &lda, tau.memptr(), eigvec.memptr(), &ldc, &wquery, &lwork, &info, 1, 1, 1);
    if(info != 0) throw std::runtime_error("zunmtr workspace query failed with info=" + std::to_string(info));
    lwork = std::max<lapack_int>(1, (lapack_int)wquery.real());
    {
        arma::cx_vec work(lwork);
        zunmtr_(&L, &U, &N, &n, &ncol, H.memptr(), &lda, tau.memptr(), eigvec.memptr(), &ldc, work.memptr(), &lwork,
                &info, 1, 1, 1);
    }
    if(info != 0) throw std::runtime_error("zunmtr failed with info=" + std::to_string(info));

    eigval.resize(m);
    if((lapack_int)eigvec.n_cols != m) eigvec.resize(n, m);
    if((fallback || perturbed) && !eigval.is_sorted()){
        // dstebz with ORDER = 'B' groups the eigenvalues by split block; Rayleigh quotients can swap tied pairs.
        // Permute the columns in place (cycle by cycle, one column of scratch): a copy of Z would double its memory.
        arma::uvec order = arma::stable_sort_index(eigval);
        eigval = eigval(order);
        std::vector<char> done(m, 0);
        arma::cx_vec tmp(n);
        for(lapack_int start = 0; start < m; start++){
            if(done[start] || (lapack_int)order(start) == start){ done[start] = 1; continue; }
            tmp = eigvec.col(start);
            lapack_int j = start;
            while(true){
                lapack_int src = order(j);
                done[j] = 1;
                if(src == start){ eigvec.col(j) = tmp; break; }
                eigvec.col(j) = eigvec.col(src);
                j = src;
            }
        }
    }
}

/**
 * The nstates lowest eigenpairs of the Hermitian matrix H (all of them for nstates <= 0 or > dimension), see
 * hermitian_eig_index_range. H is destroyed unless preserve_H.
 */
void diagonalize_partial(arma::vec& eigval, arma::cx_mat& eigvec, 
                         arma::cx_mat& H, int nstates, bool preserve_H){
    
    arma::cx_mat* Hptr = &H;
    arma::cx_mat  Hcopy;
    if(preserve_H){
        Hcopy = H;
        Hptr  = &Hcopy;
    }
    lapack_int n = Hptr->n_rows;
    // nstates = 0 (the -n 0 convention for "all states") or more than the dimension: return every eigenpair.
    if(nstates <= 0 || nstates > n) nstates = n;
    hermitian_eig_index_range(*Hptr, 1, nstates, eigval, eigvec);
    if((int)eigval.n_elem < nstates)
        std::cerr << "Warning: the eigensolver found only " << eigval.n_elem
        << " of " << nstates << " requested eigenvalues." << std::endl;
}
                         


/**
 * Eigenpairs il..iu (1-based, ascending) of the Hermitian matrix H, see hermitian_eig_index_range. H is
 * destroyed. Used by the full BSE, whose wanted eigenvalues sit in the middle of the spectrum.
 */
void diagonalize_partial_range(arma::vec& eigval, arma::cx_mat& eigvec, arma::cx_mat& H, int il_in, int iu_in){

    lapack_int il = il_in, iu = iu_in;
    lapack_int nwant = iu - il + 1;
    hermitian_eig_index_range(H, il, iu, eigval, eigvec);
    if((lapack_int)eigval.n_elem < nwant)
        std::cerr << "Warning: the eigensolver found only " << eigval.n_elem << " of " << nwant
                  << " requested eigenvalues." << std::endl;
}

#ifdef XATU_ILP64
/**
 * Stops unless the linked LAPACK really uses 64-bit integers (ILP64 build). A 32-bit library handed 64-bit
 * integers reads the low half of every scalar argument on a little-endian machine, so a wrong link can run and
 * return wrong results (integer arrays such as pivots are misread) instead of failing. The zheevd workspace query
 * for N = 40000 must report a real workspace of at least 1 + 5N + 2N^2 = 3200200001 > 2^31 - 1, which a 32-bit
 * LAPACK cannot represent.
 */
void check_lapack_ilp64(){
    static bool checked = false;
    if(checked) return;
    char V = 'V', U = 'U';
    lapack_int n = 40000, lwork = -1, lrwork = -1, liwork = -1, info = 0;
    std::complex<double> a[1], work[1];
    double w[1], rwork[1] = {0.0};
    lapack_int iwork[1] = {0};
    arma::lapack::heevd(&V, &U, &n, a, &n, w, work, &lwork, rwork, &lrwork, iwork, &liwork, &info);
    const double expected = 1.0 + 5.0*(double)n + 2.0*(double)n*(double)n;
    if(info != 0 || rwork[0] < expected - 0.5){
        throw std::runtime_error("Xatu was built with ILP64=1 but the linked LAPACK does not use 64-bit integers "
                                 "(zheevd workspace query for N = 40000 returned " + std::to_string(rwork[0]) +
                                 ", info = " + std::to_string(info) + "). Relink against an ILP64 LAPACK/BLAS.");
    }
    checked = true;
}
#endif


// ---------------------------------------------------------------------------------------------------------------
// Lowest states from the inverse of a positive definite matrix (TDA: H = L L^H; full BSE: K = L L^H, S^-1 = L^-1 s3 L^-H)
// ---------------------------------------------------------------------------------------------------------------
extern "C" {
    void zpotrf_(char* uplo, lapack_int* n, std::complex<double>* a, lapack_int* lda, lapack_int* info);
    void ztrsm_(char* side, char* uplo, char* transa, char* diag, lapack_int* m, lapack_int* n, std::complex<double>* alpha,
                std::complex<double>* a, lapack_int* lda, std::complex<double>* b, lapack_int* ldb);
    void ztrmm_(char* side, char* uplo, char* transa, char* diag, lapack_int* m, lapack_int* n, std::complex<double>* alpha,
                std::complex<double>* a, lapack_int* lda, std::complex<double>* b, lapack_int* ldb);
    void zgemm_(char* transa, char* transb, lapack_int* m, lapack_int* n, lapack_int* k, std::complex<double>* alpha,
                std::complex<double>* a, lapack_int* lda, std::complex<double>* b, lapack_int* ldb,
                std::complex<double>* beta, std::complex<double>* c, lapack_int* ldc);
}

long long cholesky_lower_inplace(arma::cx_mat& A){
    char lo = 'L';
    lapack_int n = A.n_rows, info = 0;
    zpotrf_(&lo, &n, A.memptr(), &n, &info);
    return info;
}

// Recursive triangular solve on the n x n leading block of L (leading dimension ld) and the first n rows of X:
// L = [L11 0; L21 L22] splits into two half-size solves and one zgemm with L21, so almost all the work runs in zgemm.
// OpenBLAS ztrsm on the whole factor runs at about a third of the zgemm rate (measured: n = 14400, 256 columns,
// 32 threads, two solves 1.12 s against 0.32 s for one n x n zgemm; the recursive form takes 0.78 s). Same arithmetic
// as ztrsm, reordered.
static void solve_lower_rec(std::complex<double>* L, lapack_int ld, lapack_int n, std::complex<double>* X, lapack_int ldx,
                            lapack_int b, bool conjtrans){
    const lapack_int leaf = 2048;
    std::complex<double> one(1.0, 0.0), mone(-1.0, 0.0);
    if (n <= leaf){
        char sd = 'L', lo = 'L', tr = conjtrans ? 'C' : 'N', dg = 'N';
        ztrsm_(&sd, &lo, &tr, &dg, &n, &b, &one, L, &ld, X, &ldx);
        return;
    }
    lapack_int n1 = n/2, n2 = n - n1;
    std::complex<double>* L21 = L + n1;
    std::complex<double>* L22 = L + n1 + (long long)n1*ld;
    char nt = 'N', ct = 'C';
    if (!conjtrans){
        // X1 <- L11^-1 X1;  X2 <- L22^-1 (X2 - L21 X1)
        solve_lower_rec(L, ld, n1, X, ldx, b, false);
        zgemm_(&nt, &nt, &n2, &b, &n1, &mone, L21, &ld, X, &ldx, &one, X + n1, &ldx);
        solve_lower_rec(L22, ld, n2, X + n1, ldx, b, false);
    }
    else{
        // X2 <- L22^-H X2;  X1 <- L11^-H (X1 - L21^H X2)
        solve_lower_rec(L22, ld, n2, X + n1, ldx, b, true);
        zgemm_(&ct, &nt, &n1, &b, &n2, &mone, L21, &ld, X + n1, &ldx, &one, X, &ldx);
        solve_lower_rec(L, ld, n1, X, ldx, b, true);
    }
}

void solve_lower(const arma::cx_mat& L, arma::cx_mat& X, bool conjtrans){
    lapack_int n = L.n_rows, b = X.n_cols;
    solve_lower_rec(const_cast<std::complex<double>*>(L.memptr()), n, n, X.memptr(), n, b, conjtrans);
}

void multiply_lower(const arma::cx_mat& L, arma::cx_mat& X){
    char sd = 'L', lo = 'L', tr = 'N', dg = 'N';
    lapack_int n = L.n_rows, b = X.n_cols;
    std::complex<double> one(1.0, 0.0);
    ztrmm_(&sd, &lo, &tr, &dg, &n, &b, &one, const_cast<std::complex<double>*>(L.memptr()), &n, X.memptr(), &n);
}

// Block size: the operator is two triangular solves with an n x n factor, whose cost is dominated by reading the
// factor once per block, so blocks are as wide as the subspace allows (measured: 64 -> 256 halves the time).
long long krylov_block_size(long long n){
    return std::max(16LL, std::min(256LL, n/16));
}

// Worth it (and safe) only when the subspace is a small part of the space; otherwise dense LAPACK is used.
bool krylov_applicable(long long n, long long nwanted){
    long long b = krylov_block_size(n);
    return nwanted > 0 && 4*(nwanted + 4*b) <= n;
}

/**
 * Extremal eigenpairs of a Hermitian operator A, given only X <- A X on blocks: the nlow algebraically smallest and
 * the nhigh largest eigenvalues (ascending in mu) with orthonormal eigenvectors X.
 * @details Thick-restart block Krylov (Rayleigh-Ritz on a basis expanded with the residuals of the unconverged
 * wanted Ritz pairs, filled up to the block size with those of the pairs just beyond them; the residuals lie in the
 * next Krylov block). Converged when ||A x - mu x|| <= tol |mu| for every wanted
 * pair; the eigenvalue error is then O(tol^2 |mu|). Used with A = H^-1 (TDA, lowest states = largest mu) and
 * A = S^-1 = L^-1 s3 L^-H (full BSE, the modes closest to zero frequency = both ends of the spectrum of S^-1), where
 * A X costs two triangular solves with a Cholesky factor that is already available, so the tridiagonal reduction of
 * a dense eigensolver (memory bound, poor thread scaling) is avoided.
 */
bool block_krylov_extremal(const std::function<void(arma::cx_mat&)>& op, long long n, long long nlow, long long nhigh,
                           arma::vec& mu, arma::cx_mat& X, double tol, KrylovReport& report){
    const long long b = krylov_block_size(n);
    const long long kl = nlow > 0 ? nlow + b : 0, kh = nhigh > 0 ? nhigh + b : 0;
    // The basis grows by up to 6 blocks between thick restarts: with 2 (the first version) the Krylov space was too
    // shallow for wanted states next to a dense continuum (25x25 ferromagnet, -n 50: no convergence in 300
    // iterations; 18x18: 65 -> 32 iterations, 21x21: did not converge -> 45).
    const long long keep = std::min(n, kl + kh), Dmax = std::min(n, keep + 6*b);
    const long long nw = nlow + nhigh;
    const int maxit = 300, patience = 40;   // give up after 40 iterations without halving the worst residual
    double best = 1E300;
    int lastGain = 0;
    report = KrylovReport();
    report.block = b;

    // The basis V, its image AV = A V and the projection P = V^H A V are allocated once at their largest size (Dmax
    // columns): the basis grows in place and only the new rows and columns of P are computed each iteration (a basis
    // rebuilt by appending columns copied V and AV every iteration and recomputed all of P).
    arma::cx_mat V(n, Dmax), AV(n, Dmax), P(Dmax, Dmax);
    long long D = keep;
    // Applies the operator to columns [c0, c0 + nc) of AV in place (the alias shares AV's memory)
    auto applyOp = [&](long long c0, long long nc){
        arma::cx_mat block(AV.colptr(c0), n, nc, false, true);
        op(block);
    };

    // Deterministic random start (a local generator: Armadillo's global RNG is left alone)
    std::mt19937_64 gen(20261010);
    std::normal_distribution<double> nd(0.0, 1.0);
    {
        arma::cx_mat start(n, keep), Q0, Rq;
        for (arma::uword j = 0; j < start.n_cols; j++)
            for (arma::uword i = 0; i < start.n_rows; i++) start(i, j) = std::complex<double>(nd(gen), nd(gen));
        arma::qr_econ(Q0, Rq, start);
        V.cols(0, keep - 1) = Q0;
    }
    AV.cols(0, keep - 1) = V.cols(0, keep - 1);
    applyOp(0, keep);
    P.submat(0, 0, keep - 1, keep - 1) = V.cols(0, keep - 1).t()*AV.cols(0, keep - 1);
    report.applications = keep;

    for (int it = 1; it <= maxit; it++){
        report.iterations = it;
        arma::cx_mat H = P.submat(0, 0, D - 1, D - 1);
        H = 0.5*(H + H.t());
        arma::vec th;
        arma::cx_mat Y;
        arma::eig_sym(th, Y, H);
        // Wanted Ritz pairs (both ends) and, to fill the expansion block, the pairs just beyond them
        arma::uvec w(nw);
        for (long long a = 0; a < nlow; a++){
            w(a) = a;
        }
        for (long long a = 0; a < nhigh; a++){
            w(nlow + a) = D - nhigh + a;
        }
        arma::cx_mat Xw = V.cols(0, D - 1)*Y.cols(w);
        arma::cx_mat R = AV.cols(0, D - 1)*Y.cols(w);
        for (long long c = 0; c < nw; c++){
            R.col(c) -= th(w(c))*Xw.col(c);
        }
        std::vector<std::pair<double, arma::uword>> unc;
        double worst = 0.0;
        for (long long c = 0; c < nw; c++){
            double rel = arma::norm(R.col(c))/std::max(std::abs(th(w(c))), 1E-300);
            worst = std::max(worst, rel);
            if (rel > tol) unc.push_back({rel, (arma::uword)c});
        }
        report.residual = worst;
        report.basis = D;
        if (unc.empty()){
            mu = th(w);
            X = std::move(Xw);
            return true;
        }
        if (worst < 0.5*best){ best = worst; lastGain = it; }
        if (it - lastGain > patience) break;   // stagnation (e.g. an ill-conditioned operator)

        // Expansion block: residuals of the least converged wanted pairs, filled up to b with the residuals of the
        // pairs just beyond the wanted ones. With few wanted states the block would otherwise be narrower than b,
        // and the wanted states next to a dense part of the spectrum converge much faster with the buffer included.
        std::sort(unc.rbegin(), unc.rend());
        long long nb = std::min<long long>(b, unc.size());
        arma::uvec pick(nb);
        for (long long a = 0; a < nb; a++){
            pick(a) = unc[a].second;
        }
        arma::cx_mat Wn = R.cols(pick);
        if (nb < b){
            long long extra = std::min<long long>(b - nb, D - nw);
            long long el = nlow > 0 ? (nhigh > 0 ? extra/2 : extra) : 0, eh = extra - el;
            arma::uvec ib(el + eh);
            for (long long a = 0; a < el; a++){
                ib(a) = nlow + a;
            }
            for (long long a = 0; a < eh; a++){
                ib(el + a) = D - nhigh - 1 - a;
            }
            if (ib.n_elem > 0){
                arma::cx_mat Rb = AV.cols(0, D - 1)*Y.cols(ib) - V.cols(0, D - 1)*Y.cols(ib)*arma::diagmat(arma::cx_vec(th(ib), arma::zeros<arma::vec>(ib.n_elem)));
                Wn = arma::join_rows(Wn, Rb);
            }
        }
        if (D + (long long)Wn.n_cols > Dmax){
            // Thick restart: keep the kl lowest and kh highest Ritz vectors
            arma::uvec kk(keep);
            for (long long a = 0; a < kl; a++){
                kk(a) = a;
            }
            for (long long a = 0; a < kh; a++){
                kk(kl + a) = D - kh + a;
            }
            const arma::cx_mat Yk = Y.cols(kk);
            arma::cx_mat T = V.cols(0, D - 1)*Yk;
            V.cols(0, keep - 1) = T;
            T = AV.cols(0, D - 1)*Yk;
            AV.cols(0, keep - 1) = T;
            arma::cx_mat Pk = Yk.t()*P.submat(0, 0, D - 1, D - 1)*Yk;
            P.submat(0, 0, keep - 1, keep - 1) = Pk;
            D = keep;
        }
        for (int pass = 0; pass < 2; pass++){
            Wn -= V.cols(0, D - 1)*(V.cols(0, D - 1).t()*Wn);
        }
        arma::cx_mat Q, Rq;
        arma::qr_econ(Q, Rq, Wn);
        arma::vec rd = arma::abs(Rq.diag());
        arma::uvec good = arma::find(rd > 1E-10*std::max(1E-300, rd.max()));
        const long long g = good.n_elem;
        if (g == 0 || D + g > Dmax) break;
        V.cols(D, D + g - 1) = Q.cols(good);
        AV.cols(D, D + g - 1) = V.cols(D, D + g - 1);
        applyOp(D, g);
        report.applications += g;
        // New columns and rows of P = V^H A V; the old block is unchanged
        P.submat(0, D, D + g - 1, D + g - 1) = V.cols(0, D + g - 1).t()*AV.cols(D, D + g - 1);
        P.submat(D, 0, D + g - 1, D - 1) = V.cols(D, D + g - 1).t()*AV.cols(0, D - 1);
        D += g;
    }
    return false;
}

}
