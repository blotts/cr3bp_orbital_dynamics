"""Generate all figures and numerical results."""

import zero_velocity
import equilibrium_analysis
import orbit_correction
import orbit_continuation
import invariant_manifolds


def main():
    # Run the analyses in dependency order: equilibrium guess -> corrected orbit -> family -> manifolds.
    zero_velocity.main()
    equilibrium_analysis.main()
    orbit_correction.main()
    orbit_continuation.main()
    invariant_manifolds.main()


if __name__ == "__main__":
    main()
