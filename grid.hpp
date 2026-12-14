#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

struct Point {
    double x, y;
};

std::vector<Point> clip(const std::vector<Point>& p, double a, double b, double c) {
    std::vector<Point> out;
    for (size_t k = 0; k < p.size(); ++k) {
        Point u = p[k], v = p[(k + 1) % p.size()];
        double fu = a*u.x + b*u.y - c, fv = a*v.x + b*v.y - c;
        if (fu <= 0) {
            out.push_back(u);
        }
        if ((fu <= 0) != (fv <= 0)) {
            double t = fu / (fu - fv);
            out.push_back({u.x + t*(v.x-u.x), u.y + t*(v.y-u.y)});
        }
    }
    return out;
}

double intersection_area(double xl, double xr, double yl, double yr) {
    std::vector<Point> p = {{xl,yl}, {xr,yl}, {xr,yr}, {xl,yr}};
    p = clip(p, 1, 1.0/3, 3);
    p = clip(p, -1, 1.0/3, 3);
    p = clip(p, 0, -1, 0);
    p = clip(p, 0, 1, 3);
    double s = 0;
    for (size_t k = 1; k + 1 < p.size(); ++k)
        s += (p[k].x-p[0].x)*(p[k+1].y-p[0].y)
           - (p[k].y-p[0].y)*(p[k+1].x-p[0].x);
    return std::max(0.0, std::min((xr-xl)*(yr-yl), 0.5*std::abs(s)));
}

double cell_fraction(double xl, double xr, double yl, double yr) {
    double reach = 3 - std::max(0.0, yl) / 3;
    if (yr <= 0 || yl >= 3 || xl >= reach || xr <= -reach) {
        return 0;
    }
    if (yl >= 0 && yr <= 3) {
        if (std::max(-xl, xr) <= 3 - yr / 3) {
            return 1;
        }
    }
    double fraction = intersection_area(xl, xr, yl, yr) / ((xr-xl) * (yr-yl));
    return std::max(0.0, std::min(1.0, fraction));
}

struct Grid {
    int M, N, nx, ny, i0, j0, px, py, rank, processes;
    double hx, hy, epsilon, ax, ay;
    MPI_Comm comm;
    MPI_Datatype column;
    int left, right, down, up;
    mutable double halo_time = 0, reduce_time = 0, multiply_time = 0;
    int id(int i, int j) const {
        return i*(ny+2) + j;
    }

    int size() const {
        return (nx+2)*(ny+2);
    }

    Grid(int m, int n): M(m), N(n), px(1), py(1), rank(0), processes(1) {
        hx = 8.0/M; hy = 5.0/N;
        double h = std::max(hx, hy);
        epsilon = h*h;
        ax = 1/(hx*hx); ay = 1/(hy*hy);
        MPI_Comm_size(MPI_COMM_WORLD, &processes);
        double best = std::numeric_limits<double>::infinity();
        for (int x = 1; x <= processes; ++x) {
            if (processes % x) {
                continue;
            }
            int y = processes/x;
            if (x > M-1 || y > N-1) {
                continue;
            }
            double minx = M/x + 1, maxx = (M+x-1)/x + 1;
            double miny = N/y + 1, maxy = (N+y-1)/y + 1;
            double ratio = std::max(maxx/miny, maxy/minx);
            if (ratio <= 2.0 && ratio < best) {
                best=ratio;
                px=x;
                py=y;
            }
        }
        if (!std::isfinite(best)) {
            throw std::runtime_error("No rectangular decomposition with node ratio in [1/2,2]");
        }
        int dims[2] = {px,py}, periods[2] = {0,0}, coords[2];
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        MPI_Cart_coords(comm, rank, 2, coords);
        int ix = coords[0], iy = coords[1];
        int sx = ix*(M/px) + std::min(ix,M%px);
        int sy = iy*(N/py) + std::min(iy,N%py);
        int mx = M/px + (ix < M%px), my = N/py + (iy < N%py);
        i0 = sx+1; j0 = sy+1;
        nx = mx - (ix == px-1); ny = my - (iy == py-1);
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);
        MPI_Type_vector(nx, 1, ny+2, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
    }
    ~Grid() {
        MPI_Type_free(&column);
        MPI_Comm_free(&comm);
    }
    double sum(double local) const {
        double result;
        reduce(&local, &result, 1);
        return result;
    }
    void reduce(const double* local, double* result, int count) const {
        double start = MPI_Wtime();
        MPI_Allreduce(local, result, count, MPI_DOUBLE, MPI_SUM, comm);
        reduce_time += MPI_Wtime() - start;
    }

    double maximum(double local) const {
        double result;
        MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_MAX, comm);
        return result;
    }
    void barrier() const {
        MPI_Barrier(comm);
    }
    void exchange(std::vector<double>& v) const {
        double start = MPI_Wtime();
        MPI_Sendrecv(&v[id(1,1)], ny, MPI_DOUBLE, left, 10,
                     &v[id(nx+1,1)], ny, MPI_DOUBLE, right, 10, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[id(nx,1)], ny, MPI_DOUBLE, right, 11,
                     &v[id(0,1)], ny, MPI_DOUBLE, left, 11, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[id(1,1)], 1, column, down, 12,
                     &v[id(1,ny+1)], 1, column, up, 12, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[id(1,ny)], 1, column, up, 13,
                     &v[id(1,0)], 1, column, down, 13, comm, MPI_STATUS_IGNORE);
        halo_time += MPI_Wtime() - start;
    }
    void apply(std::vector<double>& v, std::vector<double>& av,
               const std::vector<double>& diagonal) const {
        exchange(v);
        double start = MPI_Wtime();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i=1; i<=nx; ++i)
            for (int j=1; j<=ny; ++j) {
                int k=id(i,j);
                av[k]=diagonal[k]*v[k]-ax*(v[id(i-1,j)]+v[id(i+1,j)])
                                           -ay*(v[id(i,j-1)]+v[id(i,j+1)]);
            }
        multiply_time += MPI_Wtime() - start;
    }
    void save(const std::vector<double>& w, const std::string& name) const {
        if (name.empty()) {
            return;
        }
        std::vector<double> packed;
        for (int i=1;i<=nx;++i)
            for (int j=1;j<=ny;++j) packed.push_back(w[id(i,j)]);
        std::vector<double> received;
        std::vector<int> counts(processes), offsets(processes), metadata(4*processes);
        int local[4]={i0,j0,nx,ny};
        int count=nx*ny;
        MPI_Gather(&count,1,MPI_INT,counts.data(),1,MPI_INT,0,comm);
        MPI_Gather(local,4,MPI_INT,metadata.data(),4,MPI_INT,0,comm);
        if (rank==0) {
            for(int r=1;r<processes;++r) offsets[r]=offsets[r-1]+counts[r-1];
            received.resize(offsets.back()+counts.back());
        }
        MPI_Gatherv(packed.data(),count,MPI_DOUBLE,received.data(),counts.data(),
                    offsets.data(),MPI_DOUBLE,0,comm);
        if (rank!=0) {
            return;
        }
        std::vector<double> full((M+1)*(N+1));
        for (int i=0;i<=M;++i)
            for (int j=0;j<=N;++j) full[i*(N+1)+j]=std::sin(-4+i*hx-1+j*hy);
        for (int r=0;r<processes;++r) {
            int start=offsets[r];
            for (int i=0;i<metadata[4*r+2];++i)
                for (int j=0;j<metadata[4*r+3];++j)
                    full[(metadata[4*r]+i)*(N+1)+metadata[4*r+1]+j]=received[start++];
        }
        std::ofstream f(name.c_str());
        if (!f) {
            throw std::runtime_error("Cannot write solution file");
        }
        f << "i,j,x,y,u,inside\n" << std::setprecision(17);
        for(int i=0;i<=M;++i)
            for(int j=0;j<=N;++j) {
                double x=-4+i*hx, y=-1+j*hy;
                f<<i<<','<<j<<','<<x<<','<<y<<','<<full[i*(N+1)+j]<<','
                 <<(y>=0 && y<=3 && std::abs(x)+y/3<=3+1e-13)<<'\n';
            }
    }
};


void prepare(const Grid& g, std::vector<double>& b, std::vector<double>& diagonal) {
    int M = g.M, N = g.N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for(int i=1;i<=g.nx;++i)
        for(int j=1;j<=g.ny;++j) {
            int gi=g.i0+i-1, gj=g.j0+j-1, k=g.id(i,j);
            double x=-4+gi*g.hx, y=-1+gj*g.hy;
            double fraction = cell_fraction(x-g.hx/2, x+g.hx/2, y-g.hy/2, y+g.hy/2);
            double q=(1-fraction)/(g.epsilon*g.epsilon);
            diagonal[k]=2*g.ax+2*g.ay+q;
            b[k] = fraction;
            if (q > 0) {
                b[k] += q * std::sin(x + y);
            }
            if(gi==1) {
                b[k]+=g.ax*std::sin(-4+y);
            }
            if(gi==M-1) {
                b[k]+=g.ax*std::sin(4+y);
            }
            if(gj==1) {
                b[k]+=g.ay*std::sin(x-1);
            }
            if(gj==N-1) {
                b[k]+=g.ay*std::sin(x+4);
            }
        }

}
