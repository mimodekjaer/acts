// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "Acts/Seeding/GbtsTrackingFilter.hpp"

#include "Acts/Seeding/GbtsGeometry.hpp"
#include "Acts/SpacePointFormation/detail/StripSpacePointCalibrationImpl.hpp"
#include "Acts/Utilities/MathHelpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {

/// Jacobian of a circle step in (edgeFrameY, phi, q/pT), end by start: the
/// elements that are neither 0 nor 1. Y in the names is edgeFrameY.
struct CircleJacobian {
  float dYdPhi{};
  float dYdQOverPt{};
  float dPhiEnddPhi{};
  float dPhidQOverPt{};
};

/// J C J^T, covariances as upper triangles by rows: 00, 01, 02, 11, 12, 22.
inline std::array<float, 6> transportCovariance(const std::array<float, 6>& cov,
                                                const CircleJacobian& jac) {
  // C J^T first, then J (C J^T)
  const float cjt00 = cov[0] + jac.dYdPhi * cov[1] + jac.dYdQOverPt * cov[2];
  const float cjt10 = cov[1] + jac.dYdPhi * cov[3] + jac.dYdQOverPt * cov[4];
  const float cjt20 = cov[2] + jac.dYdPhi * cov[4] + jac.dYdQOverPt * cov[5];
  const float cjt01 = jac.dPhiEnddPhi * cov[1] + jac.dPhidQOverPt * cov[2];
  const float cjt11 = jac.dPhiEnddPhi * cov[3] + jac.dPhidQOverPt * cov[4];
  const float cjt21 = jac.dPhiEnddPhi * cov[4] + jac.dPhidQOverPt * cov[5];
  return {cjt00 + jac.dYdPhi * cjt10 + jac.dYdQOverPt * cjt20,
          cjt01 + jac.dYdPhi * cjt11 + jac.dYdQOverPt * cjt21,
          cjt20,
          jac.dPhiEnddPhi * cjt11 + jac.dPhidQOverPt * cjt21,
          cjt21,
          cov[5]};
}

/// Put a strip node where a track of the given direction crosses its stereo
/// pair. A pixel node and a direction that misses the strips are left as
/// they are.
/// @param nodeView View of the node positions and layers
/// @param node The node
/// @param direction Direction of the track at the node, if it has one
/// @param maxStripLengthFraction How far along a strip a crossing may land,
///        in strip half lengths
/// @param position Position of the node, replaced by the crossing
/// @return Whether the position was calibrated
inline bool calibrateStripNode(
    const Acts::Experimental::detail::GbtsNodeView& nodeView,
    const Acts::Experimental::detail::GbtsNodeProxy& node,
    const std::optional<std::array<float, 3>>& direction,
    const float maxStripLengthFraction, std::array<float, 3>& position) {
  const auto* strip = nodeView.strip(node.index());
  if (strip == nullptr || !direction.has_value()) {
    return false;
  }
  std::array<float, 3> calibrated{};
  if (!Acts::detail::calibrateOuterStripSpacePoint(
          *direction, *strip, calibrated, maxStripLengthFraction)) {
    return false;
  }
  position = calibrated;
  return true;
}

/// How well a calibrated strip node is known along its strip, as a fraction
/// of the strip half length: sqrt(2) sigmaAcross from the two strips and the
/// separation of the pair times the direction uncertainty, both over
/// sin(stereo angle). Never worse than the strip itself, 1 / sqrt(3).
/// @param strip Stereo pair of the node
/// @param sigmaAcross Resolution across the strips
/// @param sigmaPhi Uncertainty of the direction the node was calibrated along
/// @return The fraction
inline float calibratedStripFraction(
    const Acts::OuterStripSpacePointCalibrationDetailsDerived& strip,
    const float sigmaAcross, const float sigmaPhi) {
  const std::array<float, 3>& halfStrip = strip.outerHalfVector;
  const std::array<float, 3>& innerCrossOuterHalf =
      strip.innerCrossOuterHalfVector;
  const std::array<float, 3>& separationCrossOuterHalf =
      strip.innerToOuterSeparationCrossOuterHalfVector;
  const float halfLength2 = halfStrip[0] * halfStrip[0] +
                            halfStrip[1] * halfStrip[1] +
                            halfStrip[2] * halfStrip[2];
  const float halfLength = std::sqrt(halfLength2);
  const float sinStereo =
      Acts::fastHypot(innerCrossOuterHalf[0], innerCrossOuterHalf[1],
                      innerCrossOuterHalf[2]) /
      halfLength2;
  const float separation =
      Acts::fastHypot(separationCrossOuterHalf[0], separationCrossOuterHalf[1],
                      separationCrossOuterHalf[2]) /
      halfLength;
  const float sigmaAlong =
      Acts::fastHypot(std::numbers::sqrt2_v<float> * sigmaAcross,
                      separation * sigmaPhi) /
      sinStereo;
  return std::min(std::numbers::inv_sqrt3_v<float>, sigmaAlong / halfLength);
}

}  // namespace

namespace Acts::Experimental::detail {

GbtsStripCalibration::GbtsStripCalibration(const GbtsEdgeState& state,
                                           const float bFieldInZ_,
                                           const float maxStripLengthFraction_)
    : edgeFrame(state.edgeFrame),
      edgeFrameX(state.edgeFrameX),
      sinPhi(std::sin(state.transverse[1])),
      qOverPt(state.transverse[2]),
      cotTheta(state.longitudinal[1]),
      bFieldInZ(bFieldInZ_),
      maxStripLengthFraction(maxStripLengthFraction_) {}

std::optional<std::array<float, 3>> GbtsStripCalibration::direction(
    const float x, const float y, const float field) const {
  // on the circle sin(phi) grows linearly with edgeFrameX
  const float sinPhiAt =
      sinPhi +
      qOverPt * field * (edgeFrame.transformToEdgeFrame(x, y)[0] - edgeFrameX);
  if (std::abs(sinPhiAt) >= 1) {
    return std::nullopt;
  }
  const float cosPhiAt = std::sqrt(1 - sinPhiAt * sinPhiAt);
  const auto [directionX, directionY] =
      edgeFrame.transformToGlobal(cosPhiAt, sinPhiAt);
  // cot(theta) is taken outwards and the chain runs inwards
  return std::array<float, 3>{directionX, directionY, -cotTheta};
}

void detail::GbtsEdgeState::initialize(
    const detail::GbtsEdge& edge, const detail::GbtsNodeView& nodeView,
    const std::array<float, 3>& initialTransverseVar,
    const std::array<float, 2>& initialLongitudinalVar,
    const GbtsStripCalibration* calibration, const bool calibrateStrips,
    const float maxStripLengthFraction) {
  score = 0;

  // the state starts at the outer node of the head edge; edgeFrameX points
  // along the edge, inwards
  const detail::GbtsNodeProxy innerNode = nodeView[edge.n1];
  const detail::GbtsNodeProxy outerNode = nodeView[edge.n2];

  // in a second pass the strip nodes sit where the first fit crosses their
  // stereo pair
  std::array<float, 3> innerPosition = {innerNode.x(), innerNode.y(),
                                        innerNode.z()};
  std::array<float, 3> outerPosition = {outerNode.x(), outerNode.y(),
                                        outerNode.z()};
  float innerRadius = innerNode.r();
  float outerRadius = outerNode.r();
  if (calibration != nullptr) {
    const auto calibrate = [&](const detail::GbtsNodeProxy& node,
                               std::array<float, 3>& position,
                               float& nodeRadius) {
      if (calibrateStripNode(nodeView, node,
                             calibration->direction(position[0], position[1],
                                                    calibration->bFieldInZ),
                             calibration->maxStripLengthFraction, position)) {
        nodeRadius = fastHypot(position[0], position[1]);
      }
    };
    calibrate(innerNode, innerPosition, innerRadius);
    calibrate(outerNode, outerPosition, outerRadius);
  } else if (calibrateStrips) {
    // the chord turned by the azimuth difference of its ends gives the
    // direction at each end, as in the graph builder
    const float cross =
        innerNode.x() * outerNode.y() - innerNode.y() * outerNode.x();
    const float dot =
        innerNode.x() * outerNode.x() + innerNode.y() * outerNode.y();
    const float turn = std::atan2(cross, dot);
    const float chordX = outerNode.x() - innerNode.x();
    const float chordY = outerNode.y() - innerNode.y();
    const float chordZ = outerNode.z() - innerNode.z();
    if (calibrateStripNode(nodeView, innerNode,
                           std::array<float, 3>{chordX + chordY * turn,
                                                chordY - chordX * turn, chordZ},
                           maxStripLengthFraction, innerPosition)) {
      innerRadius = fastHypot(innerPosition[0], innerPosition[1]);
    }
    if (calibrateStripNode(nodeView, outerNode,
                           std::array<float, 3>{chordX - chordY * turn,
                                                chordY + chordX * turn, chordZ},
                           maxStripLengthFraction, outerPosition)) {
      outerRadius = fastHypot(outerPosition[0], outerPosition[1]);
    }
  }

  const float dx = innerPosition[0] - outerPosition[0];
  const float dy = innerPosition[1] - outerPosition[1];
  const float edgeLength = std::sqrt(dx * dx + dy * dy);

  // a second pass keeps the frame of the first, in which its fit is given
  edgeFrame = calibration != nullptr
                  ? calibration->edgeFrame
                  : GbtsEdgeFrame{.cosAngle = dx / edgeLength,
                                  .sinAngle = dy / edgeLength};

  radius = outerRadius;
  const auto [outerEdgeFrameX, outerEdgeFrameY] =
      edgeFrame.transformToEdgeFrame(outerPosition[0], outerPosition[1]);
  edgeFrameX = outerEdgeFrameX;
  transverse[0] = outerEdgeFrameY;
  transverse[1] = 0;
  transverse[2] = 0;

  // cot(theta) over the chord of the edge, positive outwards
  longitudinal[0] = outerPosition[2];
  longitudinal[1] = (innerPosition[2] - outerPosition[2]) /
                    std::copysign(edgeLength, innerRadius - outerRadius);

  transverseCov = {initialTransverseVar[0], 0, 0,
                   initialTransverseVar[1], 0, initialTransverseVar[2]};
  longitudinalCov = {initialLongitudinalVar[0], 0, initialLongitudinalVar[1]};
}

}  // namespace Acts::Experimental::detail

namespace Acts::Experimental {

GbtsTrackingFilter::GbtsTrackingFilter(
    const Config& config, const std::shared_ptr<const GbtsGeometry>& geometry,
    std::unique_ptr<const Logger> logger)
    : m_cfg(config), m_geometry(geometry), m_logger(std::move(logger)) {
  const float highland = 0.0136f * Acts::UnitConstants::GeV *
                         (1 + 0.038f * std::log(m_cfg.radLen));
  m_scattering = highland * highland * m_cfg.radLen;
  if (!m_cfg.fieldGrid.empty()) {
    if (m_cfg.fieldGridNBinsZ == 0 ||
        m_cfg.fieldGrid.size() % m_cfg.fieldGridNBinsZ != 0 ||
        m_cfg.fieldGridStep <= 0) {
      throw std::invalid_argument(
          "GbtsTrackingFilter: the field grid does not match its size");
    }
    m_fieldGridNBinsR = static_cast<std::int64_t>(m_cfg.fieldGrid.size() /
                                                  m_cfg.fieldGridNBinsZ);
    m_invFieldGridStep = 1 / m_cfg.fieldGridStep;
  }
}

bool GbtsTrackingFilter::update(
    const detail::GbtsNodeView& nodeView, const detail::GbtsEdge& edge,
    detail::GbtsEdgeState& state, const float bFieldInZ, const float maxInvPt,
    const detail::GbtsStripCalibration* calibration) const {
  // scattering at the outer node, prediction to the inner node, chi2 cuts and
  // score, Kalman update, then the q/pT and z0 cuts
  const detail::GbtsNodeProxy innerNode = nodeView[edge.n1];
  const detail::GbtsNodeProxy outerNode = nodeView[edge.n2];

  // Highland scattering widens the direction in both planes; cot(theta) moves
  // by dtheta / sin^2(theta)
  const float cotTheta2 = state.longitudinal[1] * state.longitudinal[1];
  const float invSin2Theta = 1 + cotTheta2;
  // squared path over thickness: 1 / sin^2 barrel, 1 / cos^2 endcap
  const float pathOverThickness2 =
      getLayerType(outerNode.layer()) == GbtsLayerType::Barrel
          ? invSin2Theta
          : invSin2Theta / cotTheta2;
  // until q/pT is measured, scatter like the softest track that passes the cut
  float invPt = std::abs(state.transverse[2]);
  if (state.transverseCov[5] > maxInvPt * maxInvPt) {
    invPt = std::max(invPt, maxInvPt);
  }
  const float scatteringVar =
      m_scattering * invPt * invPt * std::sqrt(pathOverThickness2);
  state.transverseCov[3] += scatteringVar;
  state.longitudinalCov[2] += scatteringVar * invSin2Theta;

  // with a grid, the bending field averaged over the two nodes of the step
  float stepField = bFieldInZ;
  if (m_fieldGridNBinsR != 0) {
    stepField = 0.5f * (bendingField(innerNode, state.longitudinal[1]) +
                        bendingField(outerNode, state.longitudinal[1]));
  }
  const float stepCurvature = state.transverse[2] * stepField;

  // in a second pass a strip node sits where the first fit crosses its stereo
  // pair
  std::array<float, 3> position = {innerNode.x(), innerNode.y(), innerNode.z()};
  const bool calibrated =
      calibration != nullptr &&
      calibrateStripNode(
          nodeView, innerNode,
          calibration->direction(position[0], position[1], stepField),
          calibration->maxStripLengthFraction, position);
  // while searching, a strip node sits where the fit so far crosses its pair
  bool calibratedWhileSearching = false;
  if (calibration == nullptr && m_cfg.calibrateStrips &&
      nodeView.strip(innerNode.index()) != nullptr) {
    const detail::GbtsStripCalibration fitSoFar(state, stepField,
                                                m_cfg.maxStripLengthFraction);
    calibratedWhileSearching = calibrateStripNode(
        nodeView, innerNode,
        fitSoFar.direction(position[0], position[1], stepField),
        m_cfg.maxStripLengthFraction, position);
  }

  const float nodeX = position[0];
  const float nodeY = position[1];
  const float radius = calibrated || calibratedWhileSearching
                           ? fastHypot(nodeX, nodeY)
                           : innerNode.r();
  const auto [edgeFrameX, measuredY] =
      state.edgeFrame.transformToEdgeFrame(nodeX, nodeY);
  const float measuredZ = position[2];
  const float edgeFrameStep = edgeFrameX - state.edgeFrameX;

  // on the circle sin(phi) grows linearly with edgeFrameX; a track turning past
  // 90 degrees to the head edge before the end of the step is rejected
  const float sinPhiStart = std::sin(state.transverse[1]);
  const float cosPhiStart = std::cos(state.transverse[1]);
  const float sinPhiEnd = sinPhiStart + stepCurvature * edgeFrameStep;
  if (cosPhiStart <= 0 || std::abs(sinPhiEnd) >= 1) {
    return false;
  }
  const float phiEnd = std::asin(sinPhiEnd);
  const float cosPhiEnd = std::sqrt(1 - sinPhiEnd * sinPhiEnd);
  // edgeFrameY moves along the mean direction, also for a straight line
  const float tanMeanPhi =
      (sinPhiStart + sinPhiEnd) / (cosPhiStart + cosPhiEnd);
  const std::array<float, 3> predictedTransverse = {
      state.transverse[0] + edgeFrameStep * tanMeanPhi, phiEnd,
      state.transverse[2]};
  // Jacobian of the step, for the covariance
  const float dPhiEnddPhi = cosPhiStart / cosPhiEnd;
  const float dPhidQOverPt = edgeFrameStep * stepField / cosPhiEnd;
  const float halfStepSec2 =
      0.5f * edgeFrameStep * (1 + tanMeanPhi * tanMeanPhi);
  const std::array<float, 6> predictedTransverseCov = transportCovariance(
      state.transverseCov, {.dYdPhi = halfStepSec2 * (1 + dPhiEnddPhi),
                            .dYdQOverPt = halfStepSec2 * dPhidQOverPt,
                            .dPhiEnddPhi = dPhiEnddPhi,
                            .dPhidQOverPt = dPhidQOverPt});

  // z follows the transverse arc, 2 asin(chord k / 2) / k to second order,
  // signed with the step in r; calibrated strip nodes are not at the node
  // positions, so the chord is that of the step itself
  const float chord =
      calibration != nullptr || calibratedWhileSearching
          ? std::abs(edgeFrameStep) * std::sqrt(1 + tanMeanPhi * tanMeanPhi)
          : fastHypot(innerNode.x() - outerNode.x(),
                      innerNode.y() - outerNode.y());
  const float arc =
      chord * (1 + chord * chord * stepCurvature * stepCurvature * (1.f / 24));
  const float arcStep = std::copysign(arc, radius - state.radius);

  const std::array<float, 2> predictedLongitudinal = {
      state.longitudinal[0] + state.longitudinal[1] * arcStep,
      state.longitudinal[1]};
  const std::array<float, 3> predictedLongitudinalCov = {
      state.longitudinalCov[0] + 2 * state.longitudinalCov[1] * arcStep +
          arcStep * arcStep * state.longitudinalCov[2],
      state.longitudinalCov[1] + arcStep * state.longitudinalCov[2],
      state.longitudinalCov[2]};

  const float residualY = measuredY - predictedTransverse[0];
  const float residualZ = measuredZ - predictedLongitudinal[0];

  // measurement errors in y (edgeFrameY) and along the layer, sigmaZ (z in the
  // barrel, r in an endcap); the config's X terms are the y ones, its Y terms
  // the z ones
  const GbtsLayerType layerType = getLayerType(innerNode.layer());
  float sigmaY = m_cfg.sigmaX;
  float sigmaZ = m_cfg.sigmaY;
  if (const auto* strip = nodeView.strip(innerNode.index()); strip != nullptr) {
    // along its outer strip the node is uniform over the strip length, unless
    // it was calibrated along a direction of known uncertainty
    float alongFraction = std::numbers::inv_sqrt3_v<float>;
    if (calibrated) {
      alongFraction = calibratedStripFraction(*strip, m_cfg.sigmaXStrip,
                                              m_cfg.stripCalibrationSigmaPhi);
    } else if (calibratedWhileSearching && m_cfg.stripCalibrationErrorFromFit) {
      alongFraction = calibratedStripFraction(
          *strip, m_cfg.sigmaXStrip, std::sqrt(predictedTransverseCov[3]));
    }
    const std::array<float, 3>& halfStrip = strip->outerHalfVector;
    const float halfStripEdgeFrameY =
        state.edgeFrame.transformToEdgeFrame(halfStrip[0], halfStrip[1])[1];
    sigmaY = fastHypot(m_cfg.sigmaXStrip, halfStripEdgeFrameY * alongFraction);
    sigmaZ = (layerType == GbtsLayerType::Barrel
                  ? std::abs(halfStrip[2])
                  : fastHypot(halfStrip[0], halfStrip[1])) *
             alongFraction;
  }

  // variance of the measured z as scaledVarZ / rCosPsi2, so that the update
  // needs one division and stays finite at cos(psi) = 0
  float rCosPsi2 = 1;
  float scaledVarZ = sigmaZ * sigmaZ;
  if (layerType == GbtsLayerType::Endcap) {
    // an endcap node measures r, which turns into z with
    // dz/dr = cot(theta) / cos(psi), psi between the track and the radius
    const auto [directionX, directionY] =
        state.edgeFrame.transformToGlobal(cosPhiEnd, sinPhiEnd);
    const float rCosPsi = nodeX * directionX + nodeY * directionY;
    const float sigmaZTimesRCosPsi = sigmaZ * state.longitudinal[1] * radius;
    rCosPsi2 = rCosPsi * rCosPsi;
    scaledVarZ = sigmaZTimesRCosPsi * sigmaZTimesRCosPsi;
  } else if (layerType != GbtsLayerType::Barrel) {
    throw std::runtime_error("invalid layer type");
  }

  const float varY = sigmaY * sigmaY;
  const float invResidualVarY = 1.0f / (predictedTransverseCov[0] + varY);
  const float invResidualVarZScaled =
      1.0f / (rCosPsi2 * predictedLongitudinalCov[0] + scaledVarZ);
  const float invResidualVarZ = rCosPsi2 * invResidualVarZScaled;

  const float chi2Y = residualY * residualY * invResidualVarY;
  const float chi2Z = residualZ * residualZ * invResidualVarZ;
  if (chi2Y > m_cfg.maxDChi2X || chi2Z > m_cfg.maxDChi2Y) {
    return false;
  }

  // GraphBasedTrackSeeder::extractBestPathPerEdge assumes a hit adds at most
  // addHit to the score
  state.score += m_cfg.addHit - chi2Y * m_cfg.weightX - chi2Z * m_cfg.weightY;

  const std::array<float, 3> gainY = {
      invResidualVarY * predictedTransverseCov[0],
      invResidualVarY * predictedTransverseCov[1],
      invResidualVarY * predictedTransverseCov[2]};
  const std::array<float, 2> gainZ = {
      invResidualVarZ * predictedLongitudinalCov[0],
      invResidualVarZ * predictedLongitudinalCov[1]};

  for (std::uint32_t i = 0; i < 3; ++i) {
    state.transverse[i] = predictedTransverse[i] + gainY[i] * residualY;
  }
  if (std::abs(state.transverse[2]) > maxInvPt) {
    return false;
  }
  for (std::uint32_t i = 0; i < 2; ++i) {
    state.longitudinal[i] = predictedLongitudinal[i] + gainZ[i] * residualZ;
  }

  const float z0 = state.longitudinal[0] - radius * state.longitudinal[1];
  const GbtsZ0Range& z0Range = m_geometry->z0Range();
  if (z0 < z0Range.min || z0 > z0Range.max) {
    return false;
  }

  // C - K C for the measured first element; the measured row is scaled by
  // R / (C00 + R) instead of subtracted, which keeps its precision in float
  const float keepY = varY * invResidualVarY;
  state.transverseCov = {
      predictedTransverseCov[0] * keepY,
      predictedTransverseCov[1] * keepY,
      predictedTransverseCov[2] * keepY,
      predictedTransverseCov[3] - gainY[1] * predictedTransverseCov[1],
      predictedTransverseCov[4] - gainY[1] * predictedTransverseCov[2],
      predictedTransverseCov[5] - gainY[2] * predictedTransverseCov[2]};
  const float keepZ = scaledVarZ * invResidualVarZScaled;
  state.longitudinalCov = {
      predictedLongitudinalCov[0] * keepZ, predictedLongitudinalCov[1] * keepZ,
      predictedLongitudinalCov[2] - gainZ[1] * predictedLongitudinalCov[1]};
  state.edgeFrameX = edgeFrameX;
  state.radius = radius;
  return true;
}

float GbtsTrackingFilter::bendingField(const detail::GbtsNodeProxy& node,
                                       const float cotTheta) const {
  const auto nBinsZ = static_cast<std::int64_t>(m_cfg.fieldGridNBinsZ);
  const std::int64_t idxBinsR =
      std::min(static_cast<std::int64_t>(node.r() * m_invFieldGridStep),
               m_fieldGridNBinsR - 1);
  const std::int64_t idxBinsZ = std::min(
      static_cast<std::int64_t>(std::abs(node.z()) * m_invFieldGridStep),
      nBinsZ - 1);
  const std::array<float, 2>& bzBr =
      m_cfg.fieldGrid[idxBinsR * nBinsZ + idxBinsZ];
  // Br changes sign with z
  return bzBr[0] - (node.z() < 0 ? -cotTheta : cotTheta) * bzBr[1];
}

GbtsLayerType GbtsTrackingFilter::getLayerType(
    const GbtsLayerIndex layerIndex) const {
  return m_geometry->layerDescription(layerIndex).type;
}

}  // namespace Acts::Experimental
