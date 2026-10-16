#include "xatu/davidson.hpp"
#include <limits>

extern "C" void zheevr_(char* jobz, char* range, char* uplo, arma::blas_int* n, std::complex<double>* a,
                        arma::blas_int* lda, double* vl, double* vu, arma::blas_int* il, arma::blas_int* iu,
                        double* abstol, arma::blas_int* m, double* w, std::complex<double>* z, arma::blas_int* ldz,
                        arma::blas_int* isuppz, std::complex<double>* work, arma::blas_int* lwork, double* rwork,
                        arma::blas_int* lrwork, arma::blas_int* iwork, arma::blas_int* liwork, arma::blas_int* info,
                        std::size_t, std::size_t, std::size_t);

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

// Lowest nstates eigenpairs with zheevr. For a subset of the spectrum zheevr uses bisection and
// inverse iteration, which can be very slow in dense spectra, so it is only the fallback.
static arma::blas_int zheevr_lowest(arma::vec& w, arma::cx_mat& eigvec, arma::cx_mat& mat, int nstates){
    char jobz = 'V', range = 'I', uplo = 'L';
    arma::blas_int n = mat.n_rows, il = 1, iu = nstates, m = 0, info = 0;
    double vl = 0, vu = 0, abstol = 0;
    arma::Col<arma::blas_int> isuppz(2*nstates);

    std::complex<double> lworkQuery;
    double lrworkQuery;
    arma::blas_int liworkQuery, lwork = -1, lrwork = -1, liwork = -1;
    zheevr_(&jobz, &range, &uplo, &n, mat.memptr(), &n, &vl, &vu, &il, &iu, &abstol, &m,
            w.memptr(), eigvec.memptr(), &n, isuppz.memptr(), &lworkQuery, &lwork,
            &lrworkQuery, &lrwork, &liworkQuery, &liwork, &info, 1, 1, 1);
    if (info != 0) return info;

    lwork = (arma::blas_int)std::real(lworkQuery);
    lrwork = (arma::blas_int)lrworkQuery;
    liwork = liworkQuery;
    arma::cx_vec work(lwork);
    arma::vec rwork(lrwork);
    arma::Col<arma::blas_int> iwork(liwork);
    zheevr_(&jobz, &range, &uplo, &n, mat.memptr(), &n, &vl, &vu, &il, &iu, &abstol, &m,
            w.memptr(), eigvec.memptr(), &n, isuppz.memptr(), work.memptr(), &lwork,
            rwork.memptr(), &lrwork, iwork.memptr(), &liwork, &info, 1, 1, 1);
    return (info == 0 && m != nstates) ? -1 : info;
}

/**
 * Lowest nstates eigenpairs of a Hermitian matrix.
 * @details eig_sym calls zheevd, whose workspace grows as N^2 and overflows the 32-bit LAPACK
 * integers above N = 32767. Here the workspace grows linearly with N, so the only N^2 array is
 * the matrix itself: zhetrd reduces it to tridiagonal form (the costly, parallel step), zstemr
 * (MRRR) computes the lowest nstates eigenpairs of the tridiagonal matrix, and zunmtr transforms
 * the eigenvectors back. zheevr does the same only for the whole spectrum; for a subset it
 * switches to inverse iteration, whose reorthogonalization of clustered eigenvalues is serial
 * and can take hours in a dense continuum. It is kept as the fallback if zstemr fails, which
 * happens for very tight clusters.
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

    char uplo = 'L', side = 'L', trans = 'N', jobz = 'V', range = 'I';
    arma::blas_int n = mat.n_rows, il = 1, iu = nstates, ncols = nstates, m = 0, info = 0;
    double vl = 0, vu = 0;
    const arma::cx_vec diagonal = mat.diag();

    arma::vec w(n);
    eigvec.set_size(n, nstates);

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

    // MRRR on the tridiagonal matrix, lowest nstates
    arma::Col<arma::blas_int> isuppz(2*nstates);
    int tryrac = 1;
    double rquery;
    arma::blas_int iquery, liwork = -1;
    lwork = -1;
    zstemr_(&jobz, &range, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, w.memptr(), eigvec.memptr(), &n,
            &ncols, isuppz.memptr(), &tryrac, &rquery, &lwork, &iquery, &liwork, &info, 1, 1);
    if (info == 0){
        arma::vec rwork((arma::blas_int)rquery);
        arma::Col<arma::blas_int> iwork(iquery);
        lwork = rwork.n_elem;
        liwork = iwork.n_elem;
        zstemr_(&jobz, &range, &n, d.memptr(), e.memptr(), &vl, &vu, &il, &iu, &m, w.memptr(), eigvec.memptr(), &n,
                &ncols, isuppz.memptr(), &tryrac, rwork.memptr(), &lwork, iwork.memptr(), &liwork, &info, 1, 1);
    }

    if (info == 0 && m == nstates){
        // Back to the original basis with the reflectors left by zhetrd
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
    }
    else{
        std::cout << "\nzstemr failed (info = " << info << ", " << m << " of " << nstates
                  << " eigenpairs); falling back to the slower zheevr... " << std::flush;
        restore_from_upper(mat, diagonal);
        info = zheevr_lowest(w, eigvec, mat, nstates);
        restore_from_upper(mat, diagonal);
        if (info != 0){
            throw std::runtime_error("lowest_eigenpairs: zheevr failed too, info = " + std::to_string(info));
        }
    }
    eigval = w.head(nstates);
}

}
