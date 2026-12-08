/* Exact small-register Copula evolution with precomputed real pair rotations. */
#include <complex.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void copula_probabilities(
    size_t states,
    size_t layers,
    size_t gates,
    const double *angles,
    const double *initial,
    const int64_t *profit,
    const int64_t *basis,
    const double *rotations,
    double *output
) {
    double complex state[64];
    const size_t blocks = states / 4;
    for (size_t i = 0; i < states; ++i) {
        state[i] = initial[i];
    }

    for (size_t layer = 0; layer < layers; ++layer) {
        const double gamma = angles[2 * layer];
        const double beta = angles[2 * layer + 1];
        for (size_t i = 0; i < states; ++i) {
            const double phase = gamma * profit[i];
            state[i] *= cos(phase) - I * sin(phase);
        }

        const double mixer_angle = 4 * beta;
        const double complex diagonal[4] = {
            cos(mixer_angle) - I * sin(mixer_angle), 1, 1,
            cos(mixer_angle) + I * sin(mixer_angle),
        };
        for (size_t gate = 0; gate < gates; ++gate) {
            const double *rotation = rotations + 16 * gate;
            for (size_t block = 0; block < blocks; ++block) {
                const int64_t *index = basis + states * gate + 4 * block;
                const double complex src[4] = {
                    state[index[0]], state[index[1]], state[index[2]], state[index[3]],
                };
                double complex middle[4];
                for (size_t j = 0; j < 4; ++j) {
                    middle[j] = diagonal[j] * (
                        rotation[j] * src[0]
                        + rotation[4+j] * src[1]
                        + rotation[8+j] * src[2]
                        + rotation[12+j] * src[3]
                    );
                }
                for (size_t j = 0; j < 4; ++j) {
                    const double *row = rotation + 4 * j;
                    state[index[j]] = row[0] * middle[0] + row[1] * middle[1]
                                    + row[2] * middle[2] + row[3] * middle[3];
                }
            }
        }
    }

    for (size_t i = 0; i < states; ++i) {
        const double real = creal(state[i]);
        const double imaginary = cimag(state[i]);
        output[i] = real * real + imaginary * imaginary;
    }
}
