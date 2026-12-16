#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Geometry.h"
#include "Earth.h"

namespace {

constexpr double radians = 0.017453292519943295;
// Match the matter and distance conversions in NuFast-Earth's Oscillation.cpp.
constexpr double rho_to_a_over_e = 0.0001526493231029146; // eV²/GeV per g/cm³
constexpr double phase_conversion = 1.e-9 / 1.973269804e-7 * 1.e3 / 2.;

class EarthProfile : public NuFast::Earth_Density {
public:
    EarthProfile(const char* filename, double radial_step_km) {
        std::ifstream input(filename);
        if (!input) throw std::runtime_error(std::string("Cannot open ") + filename);
        double lower = 0.;
        for (std::string line; std::getline(input, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos || line[0] == '#') continue;
            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream row(line);
            Shell shell;
            if (!(row >> shell.upper >> shell.alpha >> shell.beta >> shell.gamma)
                || !(shell.upper > lower && shell.upper <= 1.)
                || !std::isfinite(shell.alpha) || !std::isfinite(shell.beta)
                || !std::isfinite(shell.gamma)) {
                throw std::runtime_error("Invalid density profile row: " + line);
            }
            shells.push_back(shell);
            const int count = std::ceil((shell.upper - lower) * r_E / radial_step_km);
            for (int i = 1; i < count; ++i) {
                discontinuities.push_back(r_E * (lower + (shell.upper - lower) * i / count));
            }
            discontinuities.push_back(r_E * shell.upper);
            lower = shell.upper;
        }
        if (lower != 1.) throw std::runtime_error("Density profile must end at the Earth surface");
        n_discontinuities = static_cast<int>(discontinuities.size());
        constant_shells = false;
    }

    double rhoYe(double radius_km) override {
        const double r = radius_km / r_E;
        const double r2 = r * r;
        for (const auto& shell : shells) {
            if (r <= shell.upper) return shell.alpha + r2 * (shell.beta + r2 * shell.gamma);
        }
        return 0.;
    }

private:
    struct Shell { double upper, alpha, beta, gamma; };
    std::vector<Shell> shells;
};

using Path = std::vector<std::pair<double, double>>;

double cosz(double eta_deg) {
    return -std::cos(eta_deg * radians);
}

Path make_path(double eta_deg, double depth_km, EarthProfile& profile) {
    Path entry, inner;
    NuFast::Mean_Densities(cosz(eta_deg), depth_km, &profile, entry, inner);
    // From surface to the detector radius, then inward and back to the detector.
    entry.insert(entry.end(), inner.begin(), inner.end());
    entry.insert(entry.end(), inner.rbegin(), inner.rend());
    return entry;
}

double reduced_I1(const Path& path, double s12, double c12, double c13sq,
                  double q_eV2_per_MeV) {
    using Complex = std::complex<double>;
    const double q_GeV = 1000. * q_eV2_per_MeV;
    const double x = q_GeV * 2. * s12 * c12;
    const double vacuum_z = q_GeV * (c12 * c12 - s12 * s12);
    // Incident vacuum mass state 1, expressed in the effective two-flavor basis.
    Complex electron = c12;
    Complex other = -s12;
    for (const auto& [length, rhoYe] : path) {
        const double z = rho_to_a_over_e * rhoYe * c13sq - vacuum_z;
        const double gap = std::hypot(x, z);
        const double phase = 0.5 * phase_conversion * length * gap;
        const double cosine = std::cos(phase);
        const double sine_over_gap = std::sin(phase) / gap;
        // The trace-free shell propagator is cos(phase) I - i sin(phase) (xσx+zσz)/gap.
        const Complex diagonal(cosine, -z * sine_over_gap);
        const Complex off_diagonal(0., -x * sine_over_gap);
        const Complex next_electron = diagonal * electron + off_diagonal * other;
        other = off_diagonal * electron + std::conj(diagonal) * other;
        electron = next_electron;
    }
    return c13sq * std::norm(electron);
}

double sin_squared_deg(double angle) {
    const double sine = std::sin(angle * radians);
    return sine * sine;
}

int report_error(const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}

} // namespace

extern "C" int generate_grid(
    const char* profile_path, double radial_step_km, double depth_km, double theta13_deg,
    const double* theta_deg, int n_theta, const double* q_eV2_per_MeV, int n_q,
    const double* eta_deg, int n_eta, double* output
) {
    try {
        EarthProfile profile(profile_path, radial_step_km);
        std::vector<Path> paths;
        for (int i = 0; i < n_eta; ++i) paths.push_back(make_path(eta_deg[i], depth_km, profile));
        const double c13sq = 1. - sin_squared_deg(theta13_deg);
        for (int i = 0; i < n_theta; ++i) {
            const double s12 = std::sin(theta_deg[i] * radians);
            const double c12 = std::cos(theta_deg[i] * radians);
            for (int j = 0; j < n_q; ++j) {
                for (const auto& path : paths) {
                    *output++ = reduced_I1(path, s12, c12, c13sq, q_eV2_per_MeV[j]);
                }
            }
        }
        return 0;
    } catch (const std::exception& error) {
        return report_error(error);
    }
}
