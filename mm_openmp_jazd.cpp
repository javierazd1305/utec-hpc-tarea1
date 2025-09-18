#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <omp.h>

void matrix_multiply(const double* A, const double* B, double* C, int N) {
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double a_ik = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += a_ik * B[k * N + j]; // 1 mul + 1 add
            }
        }
    }
}

int main() {
    const int N = 4096;
    const int FLOP_PER_ITER = 2;  // mul + add
    const int P_MAX = 8;          // p = 1..8

    std::vector<double> A(N * N, 1.0);
    std::vector<double> B(N * N, 1.0);
    std::vector<double> C(N * N, 0.0);

    auto run_with_threads = [&](int threads) -> double {
        std::fill(C.begin(), C.end(), 0.0);
        omp_set_num_threads(threads);
        auto t0 = std::chrono::high_resolution_clock::now();
        matrix_multiply(A.data(), B.data(), C.data(), N);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = t1 - t0;
        volatile double keep = C[0]; (void)keep; // evita que el compilador “elimine” el cálculo
        return elapsed.count();                  // segundos
    };

    // Ts: 1 hilo
    double Ts = run_with_threads(1);

    std::ofstream csv("mediciones_omp_jazd.csv");
    csv << "N,p,Ts_s,Tp_s,Speedup_S,Eficiencia_E,GFLOPs\n";
    std::cout << std::fixed << std::setprecision(6);

    for (int p = 1; p <= P_MAX; ++p) {
        double Tp = run_with_threads(p);
        double total_flops = (double)N * N * N * FLOP_PER_ITER;
        double gflops = total_flops / 1e9 / Tp;
        double S = Ts / Tp;
        double E = S / p;

        std::cout << "[p=" << p << "] Tp=" << Tp
                  << " s  S=" << S
                  << "  E=" << E
                  << "  GFLOPs=" << gflops << "\n";

        csv << N << "," << p << "," << Ts << "," << Tp << ","
            << S << "," << E << "," << gflops << "\n";
    }

    std::cout << "CSV: mediciones_omp_jazd.csv\n";
    return 0;
}
