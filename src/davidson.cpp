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
                        arma::blas_int* ldz, arma::blas_int* nzc, arma::blas_int* isuppz, int* tryrac, double* work,
                        arma::blas_int* lwork, arma::blas_int* iwork, arma::blas_int* liwork, arma::blas_int* info,
                        std::size_t, std::size_t);

extern "C" void zunmtr_(char* side, char* uplo, char* trans, arma::blas_int* m, arma::blas_int* n, std::complex<double>* a,
                        arma::blas_int* lda, std::complex<double>* tau, std::complex<double>* c, arma::blas_int* ldc,
                        std::complex<double>* work, arma::blas_int* lwork, arma::blas_int* info,
                        std::size_t, std::size_t, std::size_t);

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
    int tryrac = 1;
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

}
