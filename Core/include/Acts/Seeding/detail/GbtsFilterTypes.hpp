// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

#include "Acts/Seeding/detail/GbtsGraphTypes.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace Acts::Experimental::detail {

struct GbtsStripCalibration;

/// Frame rotated so that its x axis lies along the head edge of a chain.
struct GbtsEdgeFrame final {
  /// Cosine and sine of the direction of the head edge in x-y
  float cosAngle{1};
  float sinAngle{};

  /// @param x Global x
  /// @param y Global y
  /// @return (edgeFrameX, edgeFrameY)
  std::array<float, 2> transformToEdgeFrame(const float x,
                                            const float y) const {
    return {x * cosAngle + y * sinAngle, -x * sinAngle + y * cosAngle};
  }

  /// @param edgeFrameX Coordinate along the head edge
  /// @param edgeFrameY Coordinate across the head edge
  /// @return (x, y)
  std::array<float, 2> transformToGlobal(const float edgeFrameX,
                                         const float edgeFrameY) const {
    return {edgeFrameX * cosAngle - edgeFrameY * sinAngle,
            edgeFrameX * sinAngle + edgeFrameY * cosAngle};
  }
};

/// State of the GBTS tracking filter at the current node of a chain.
struct GbtsEdgeState final {
 public:
  GbtsEdgeState() = default;

  /// @param edge Head edge of the chain
  /// @param nodeView View of the node positions and layers
  /// @param initialTransverseVar Variance of (y' (edgeFrameY), phi, q/pT)
  /// @param initialLongitudinalVar Variance of (z, cot(theta))
  /// @param calibration Fit of the chain to calibrate the strip nodes along,
  ///                    in a second pass over the chain
  /// @param calibrateStrips Without a second pass, calibrate the strip ends
  ///                        of the head edge along the edge's direction
  /// @param maxStripLengthFraction How far along a strip such a crossing may
  ///                               land, in strip half lengths
  void initialize(const GbtsEdge& edge, const GbtsNodeView& nodeView,
                  const std::array<float, 3>& initialTransverseVar,
                  const std::array<float, 2>& initialLongitudinalVar,
                  const GbtsStripCalibration* calibration = nullptr,
                  bool calibrateStrips = false,
                  float maxStripLengthFraction = 1.1f);

  /// Score of the chain so far
  float score{};

  /// (edgeFrameY, phi against the head edge, q/pT)
  std::array<float, 3> transverse{};
  /// (z, cot(theta))
  std::array<float, 2> longitudinal{};
  /// Covariances as upper triangles by rows
  std::array<float, 6> transverseCov{};
  std::array<float, 3> longitudinalCov{};
  /// Position of the state along the head edge and in r
  float edgeFrameX{};
  float radius{};
  /// Frame of the head edge
  GbtsEdgeFrame edgeFrame{};
};

/// The fit of a chain that a second pass over it calibrates the strip nodes
/// along. Where a track crosses a stereo pair depends on its direction in the
/// transverse plane there, which the filter only knows once q/pT is measured:
/// the first pass takes a strip node at its nominal position, and the second
/// puts it where the circle of the first crosses the pair.
struct GbtsStripCalibration final {
  /// @param state Filter state at the end of the first pass
  /// @param bFieldInZ_ Magnetic field along z of the first pass
  /// @param maxStripLengthFraction_ How far along a strip a crossing may
  ///        land, in strip half lengths
  GbtsStripCalibration(const GbtsEdgeState& state, float bFieldInZ_,
                       float maxStripLengthFraction_);

  /// Direction of the fit at a point, along the chain (inwards).
  /// @param x Global x of the point
  /// @param y Global y of the point
  /// @param field Field that bends the track between the fitted state and
  ///        the point
  /// @return The direction, if the circle reaches the point
  std::optional<std::array<float, 3>> direction(float x, float y,
                                                float field) const;

  /// Frame of the head edge, as `GbtsEdgeState::edgeFrame`
  GbtsEdgeFrame edgeFrame{};
  /// edgeFrameX of the fitted state
  float edgeFrameX{};
  /// Sine of the direction of the fit against the head edge, at `edgeFrameX`
  float sinPhi{};
  /// Fitted q/pT
  float qOverPt{};
  /// Fitted cot(theta)
  float cotTheta{};
  /// Magnetic field along z of the first pass
  float bFieldInZ{};
  /// How far along a strip a crossing may land, in strip half lengths
  float maxStripLengthFraction{};
};

}  // namespace Acts::Experimental::detail
