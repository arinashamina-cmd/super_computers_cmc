#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace std;
#ifdef _OPENMP
#include <omp.h>
#endif

const double X_LEFT = -4, X_RIGHT = 4;
const double Y_BOTTOM = -1, Y_TOP = 4;

int M, N;
double hx, hy, ax, ay;

struct Point {
    double x, y;
};

int index(int i, int j) {
    return i * (N + 1) + j;
}

vector<Point> clip(vector<Point> polygon, double a, double b, double c) {
    vector<Point> result;
    for (size_t k = 0; k < polygon.size(); k++) {
        Point u = polygon[k];
        Point v = polygon[(k + 1) % polygon.size()];
        double fu = a * u.x + b * u.y - c;
        double fv = a * v.x + b * v.y - c;

        if (fu <= 0) {
            result.push_back(u);
        }
        if ((fu <= 0) != (fv <= 0)) {
            double t = fu / (fu - fv);
            result.push_back({u.x + t * (v.x - u.x), u.y + t * (v.y - u.y)});
        }
    }
    return result;
}

double cell_area(double xl, double xr, double yl, double yr) {
    vector<Point> polygon = {{xl, yl}, {xr, yl}, {xr, yr}, {xl, yr}};
    polygon = clip(polygon, 1, 1.0 / 3, 3);
    polygon = clip(polygon, -1, 1.0 / 3, 3);
    polygon = clip(polygon, 0, -1, 0);
    polygon = clip(polygon, 0, 1, 3);

    double area = 0;
    for (size_t k = 1; k + 1 < polygon.size(); k++) {
        area += (polygon[k].x - polygon[0].x) * (polygon[k + 1].y - polygon[0].y)
              - (polygon[k].y - polygon[0].y) * (polygon[k + 1].x - polygon[0].x);
    }
    return max(0.0, min((xr - xl) * (yr - yl), 0.5 * abs(area)));
}

double cell_fraction(double xl, double xr, double yl, double yr) {
    double reach = 3 - max(0.0, yl) / 3;
    if (yr <= 0 || yl >= 3 || xl >= reach || xr <= -reach) {
        return 0;
    }
    if (yl >= 0 && yr <= 3) {
        if (max(-xl, xr) <= 3 - yr / 3) {
            return 1;
        }
    }
    double fraction = cell_area(xl, xr, yl, yr) / ((xr-xl) * (yr-yl));
    return max(0.0, min(1.0, fraction));
}

void multiply(const vector<double>& v, vector<double>& result, const vector<double>& diagonal) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            int k = index(i, j);
            result[k] = diagonal[k] * v[k]
                      - ax * (v[index(i - 1, j)] + v[index(i + 1, j)])
                      - ay * (v[index(i, j - 1)] + v[index(i, j + 1)]);
        }
    }
}

bool save_solution(const vector<double>& w, const string& name) {
    if (name.empty()) {
        return true;
    }
    ofstream file(name.c_str());
    if (!file) {
        return false;
    }
    file << "i,j,x,y,u,inside\n" << setprecision(17);
    for (int i = 0; i <= M; i++) {
        for (int j = 0; j <= N; j++) {
            double x = X_LEFT + i * hx;
            double y = Y_BOTTOM + j * hy;
            double value = w[index(i, j)];
            if (i == 0 || i == M || j == 0 || j == N) {
                value = sin(x + y);
            }
            file << i << ',' << j << ',' << x << ',' << y << ',' << value << ','
                 << (y >= 0 && y <= 3 && abs(x) + y / 3 <= 3 + 1e-13) << '\n';
        }
    }
    return file.good();
}

int main(int argc, char* argv[]) {
    auto begin = chrono::steady_clock::now();
    if (argc < 3) {
        cerr << "Usage: program M N [delta] [solution.csv]\n";
        return 1;
    }
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    double delta = 1e-10;
    string output;
    if (argc > 3) {
        delta = atof(argv[3]);
    }
    if (argc > 4) {
        if (string(argv[4]) != "-") {
            output = argv[4];
        }
    }
    if (M < 3 || N < 3 || !isfinite(delta) || delta <= 0 ||
        (M + 1LL) * (N + 1LL) > numeric_limits<int>::max()) {
        cerr << "Invalid arguments\n";
        return 1;
    }

    hx = (X_RIGHT - X_LEFT) / M;
    hy = (Y_TOP - Y_BOTTOM) / N;
    ax = 1 / (hx * hx);
    ay = 1 / (hy * hy);
    double h = max(hx, hy);
    double epsilon = h * h;
    double area = hx * hy;
    int size = (M + 1) * (N + 1);
    vector<double> w(size, 0), b(size, 0), diagonal(size, 0);
    vector<double> r(size, 0), z(size, 0), p(size, 0), ap(size, 0);

    int threads = 1;
    const char* mode = "serial";
#ifdef _OPENMP
    mode = "openmp";
#pragma omp parallel
    {
#pragma omp master
        threads = omp_get_num_threads();
    }
#endif

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            int k = index(i, j);
            double x = X_LEFT + i * hx;
            double y = Y_BOTTOM + j * hy;
            double fraction = cell_fraction(x - hx / 2, x + hx / 2, y - hy / 2, y + hy / 2);
            double q = (1 - fraction) / (epsilon * epsilon);
            diagonal[k] = 2 * ax + 2 * ay + q;
            b[k] = fraction;
            if (q > 0) {
                b[k] += q * sin(x + y);
            }
            if (i == 1) {
                b[k] += ax * sin(X_LEFT + y);
            }
            if (i == M - 1) {
                b[k] += ax * sin(X_RIGHT + y);
            }
            if (j == 1) {
                b[k] += ay * sin(x + Y_BOTTOM);
            }
            if (j == N - 1) {
                b[k] += ay * sin(x + Y_TOP);
            }
        }
    }

    double rho = 0, bnorm = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rho,bnorm)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            int k = index(i, j);
            r[k] = b[k];
            z[k] = r[k] / diagonal[k];
            p[k] = z[k];
            rho += r[k] * z[k];
            bnorm += b[k] * b[k];
        }
    }
    rho *= area;
    bnorm = sqrt(bnorm * area);

    int iterations = 0, restarts = 0;
    bool converged = false;
    double update = 0, functional = 0, previous = 0;
    auto start = chrono::steady_clock::now();

    int maxiter = (M - 1) * (N - 1);
    bool fixed = argc > 5;
    if (fixed) {
        maxiter = min(maxiter, atoi(argv[5]));
        if (maxiter < 1) {
            return 1;
        }
    }
    double init = chrono::duration<double>(start - begin).count();
    double multiply_time = 0, dot_time = 0, update_time = 0, direction_time = 0, restart_time = 0;
    for (int it = 1; it <= maxiter; it++) {
        auto phase = chrono::steady_clock::now();
        multiply(p, ap, diagonal);
        multiply_time += chrono::duration<double>(chrono::steady_clock::now() - phase).count();
        phase = chrono::steady_clock::now();
        double pap = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:pap)
#endif
        for (int i = 1; i < M; i++) {
            for (int j = 1; j < N; j++) {
                int k = index(i, j);
                pap += p[k] * ap[k];
            }
        }
        dot_time += chrono::duration<double>(chrono::steady_clock::now() - phase).count();
        pap *= area;
        if (!(pap > 0) || !isfinite(pap)) {
            cerr << "CG breakdown\n";
            return 1;
        }
        double alpha = rho / pap;
        phase = chrono::steady_clock::now();
        double step_norm = 0, rho_new = 0, energy = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:step_norm,rho_new,energy)
#endif
        for (int i = 1; i < M; i++) {
            for (int j = 1; j < N; j++) {
                int k = index(i, j);
                double change = alpha * p[k];
                w[k] += change;
                r[k] -= alpha * ap[k];
                z[k] = r[k] / diagonal[k];
                step_norm += change * change;
                rho_new += r[k] * z[k];
                energy += -0.5 * (b[k] + r[k]) * w[k];
            }
        }
        update_time += chrono::duration<double>(chrono::steady_clock::now() - phase).count();
        update = sqrt(step_norm * area);
        rho_new *= area;
        functional = energy * area;
        iterations = it;
        double allowance = max(128.0, 4.0 * M * N) * numeric_limits<double>::epsilon() * max(1.0, abs(previous));
        if (functional > previous + allowance) {
            phase = chrono::steady_clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 1; i < M; i++) {
                for (int j = 1; j < N; j++) {
                    w[index(i, j)] -= alpha * p[index(i, j)];
                }
            }
            multiply(w, ap, diagonal);
            rho = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rho)
#endif
            for (int i = 1; i < M; i++) {
                for (int j = 1; j < N; j++) {
                    int k = index(i, j);
                    r[k] = b[k] - ap[k];
                    z[k] = r[k] / diagonal[k];
                    p[k] = z[k];
                    rho += r[k] * z[k];
                }
            }
            rho *= area;
            functional = previous;
            restarts++;
            restart_time += chrono::duration<double>(chrono::steady_clock::now() - phase).count();
            continue;
        }
        previous = functional;
        if (!fixed && update < delta) {
            converged = true;
            break;
        }
        phase = chrono::steady_clock::now();
        double beta = rho_new / rho;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 1; i < M; i++) {
            for (int j = 1; j < N; j++) {
                int k = index(i, j);
                p[k] = z[k] + beta * p[k];
            }
        }
        direction_time += chrono::duration<double>(chrono::steady_clock::now() - phase).count();
        rho = rho_new;
    }

    double seconds = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    auto finish_start = chrono::steady_clock::now();
    multiply(w, ap, diagonal);
    double residual = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:residual)
#endif
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            int k = index(i, j);
            double value = b[k] - ap[k];
            residual += value * value;
        }
    }
    residual = sqrt(residual * area);
    if (!save_solution(w, output)) {
        cerr << "Cannot write solution file\n";
        return 1;
    }
    double finish = chrono::duration<double>(chrono::steady_clock::now() - finish_start).count();
    cout << "mode,M,N,threads,iterations,seconds,update_norm,relative_residual,functional,restarts,converged,epsilon,init,multiply,dot,update,direction,restart,halo,reduce,finish,fixed\n";
    cout << setprecision(17) << mode << ',' << M << ',' << N << ',' << threads << ','
         << iterations << ',' << seconds << ',' << update << ',' << residual / bnorm << ','
         << functional << ',' << restarts << ',' << converged << ',' << epsilon << ',' << init << ',' << multiply_time << ',' << dot_time << ','
         << update_time << ',' << direction_time << ',' << restart_time << ",0,0,"
         << finish << ',' << fixed << '\n';
    if (converged || fixed) {
        return 0;
    }
    return 2;
}
