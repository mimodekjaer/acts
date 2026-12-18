// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "ActsExamples/Traccc/TracccDeviceGbtsSeedingAlg.hpp"

#include "Acts/Geometry/GeometryContext.hpp"
#include "Acts/Seeding/GbtsBinConnection.hpp"
#include "Acts/Seeding/GbtsLayerDescription.hpp"
#include "Acts/Seeding/GbtsLayerDescriptions.hpp"
#include "Acts/Surfaces/Surface.hpp"
#include "ActsExamples/Framework/AlgorithmContext.hpp"
#include "ActsPlugins/Json/GbtsConfigJsonConverter.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ActsExamples {

using namespace Acts::Experimental;

TracccDeviceGbtsSeedingAlg::TracccDeviceGbtsSeedingAlg(
    const Config& cfg, std::unique_ptr<const Acts::Logger> logger)
    : IAlgorithm("TracccDeviceGbtsSeedingAlg", std::move(logger)), m_cfg(cfg) {
  if (m_cfg.detector == nullptr) {
    throw std::invalid_argument(
        "TracccDeviceGbtsSeedingAlg: detector is not set");
  }
  if (m_cfg.layerMappingFile.empty() || m_cfg.connectionTableFile.empty()) {
    throw std::invalid_argument(
        "TracccDeviceGbtsSeedingAlg: layer map or connection table file is "
        "not set");
  }

  m_algorithm = m_cfg.detector->backend().makeGbtsSeeding(
      makeGbtsConfig(), this->logger().clone("TracccGbtsSeeding"));

  m_inputSpacepoints.initialize(m_cfg.inputSpacepoints);
  m_inputMeasurements.initialize(m_cfg.inputMeasurements);
  m_outputSeeds.initialize(m_cfg.outputSeeds);
}

traccc::gbts_seedfinder_config TracccDeviceGbtsSeedingAlg::makeGbtsConfig()
    const {
  const TracccDetector& detector = *m_cfg.detector;
  const auto gctx = Acts::GeometryContext::dangerouslyDefaultConstruct();

  const GbtsLayerMap layerMap =
      makeGbtsLayerMap(readGbtsLayers(m_cfg.layerMappingFile));
  auto [etaBinWidth, useLayerTilt, connections] =
      readGbtsConnections(m_cfg.connectionTableFile);
  if (useLayerTilt) {
    ACTS_WARNING(
        "The connection table bins along the layer tilt, the traccc GBTS "
        "bins in plain eta");
  }

  // traccc only makes spacepoints from pixel measurements, keep the pixel
  // layers and the connections between them
  std::map<GbtsExperimentLayerId, GbtsLayerTechnology> layerTechnology;
  for (const GbtsLayerInfo& layerInfo : layerMap) {
    layerTechnology.emplace(layerInfo.layerId, layerInfo.technology);
  }
  const auto isPixel = [&](GbtsExperimentLayerId id) {
    const auto it = layerTechnology.find(id);
    return it != layerTechnology.end() &&
           it->second == GbtsLayerTechnology::Pixel;
  };
  std::erase_if(connections, [&](const GbtsBinConnection& connection) {
    return !isPixel(connection.src.layer) || !isPixel(connection.dst.layer);
  });

  std::vector<GbtsLayerDescription> layerDescriptions =
      makeGbtsLayerDescriptions(detector.trackingGeometry(), layerMap, gctx,
                                useLayerTilt, logger());
  std::erase_if(layerDescriptions, [](const GbtsLayerDescription& layer) {
    return layer.technology != GbtsLayerTechnology::Pixel;
  });
  if (layerDescriptions.empty()) {
    throw std::invalid_argument(
        "TracccDeviceGbtsSeedingAlg: no pixel surface of the tracking "
        "geometry is in the GBTS layer map, is it keyed by the identifiers "
        "of this geometry?");
  }

  if (m_cfg.useAdaptiveCuts) {
    assignAdaptiveTauRatioCuts(connections, layerDescriptions);
  }

  // detray identifier of every sensitive surface of a GBTS pixel layer, with
  // the id of its layer
  std::vector<std::pair<std::uint64_t, GbtsExperimentLayerId>> detrayLayers;
  std::size_t nUnmapped = 0;
  detector.trackingGeometry().visitSurfaces([&](const Acts::Surface* surface) {
    const Acts::GeometryIdentifier geoId = surface->geometryId();
    const auto layer = layerMap.find(geoId);
    if (layer == layerMap.end() || !isPixel(layer->layerId)) {
      return;
    }
    const auto detrayId = detector.surfaceIds().toDetray(geoId);
    if (!detrayId.has_value()) {
      ++nUnmapped;
      return;
    }
    detrayLayers.emplace_back(detrayId->value(), layer->layerId);
  });
  if (nUnmapped > 0) {
    ACTS_WARNING(nUnmapped << " GBTS surfaces have no detray surface");
  }
  if (detrayLayers.empty()) {
    throw std::invalid_argument(
        "TracccDeviceGbtsSeedingAlg: no detray surface on a GBTS layer");
  }

  traccc::gbts_seedfinder_config config = m_cfg.gbtsConfig;
  // the linking is filled here, from scratch
  config.binTables.clear();
  config.volumeToLayerMap.clear();
  config.surfaceToLayerMap.clear();
  config.n_eta_bins = 0;

  // traccc works in mm and MeV
  auto& edges = config.gbts_make_graph_edges_params;
  edges.min_z0 =
      static_cast<float>(m_cfg.collisionRegionMin / Acts::UnitConstants::mm);
  edges.max_z0 =
      static_cast<float>(m_cfg.collisionRegionMax / Acts::UnitConstants::mm);
  edges.cut_zMinU = edges.min_z0 - edges.maxOuterRadius * edges.tau_roi;
  edges.cut_zMaxU = edges.max_z0 + edges.maxOuterRadius * edges.tau_roi;

  ACTS_INFO("GBTS: " << layerDescriptions.size() << " pixel layers, "
                     << connections.size() << " connections, "
                     << detrayLayers.size() << " surfaces");

  // the per-link minimum seed level, field and material reach the GPU only
  // through the ACTS GBTS geometry that setGbtsGeometry builds
  if (!config.setGbtsGeometry(
          layerDescriptions, connections, etaBinWidth, detrayLayers,
          static_cast<float>(m_cfg.minPt / Acts::UnitConstants::MeV),
          logger().clone("TracccGbtsConfig"))) {
    throw std::runtime_error(
        "TracccDeviceGbtsSeedingAlg: failed to set up the GBTS layer linking");
  }
  return config;
}

ProcessCode TracccDeviceGbtsSeedingAlg::execute(
    const AlgorithmContext& ctx) const {
  TracccDeviceSeeds seeds =
      (**m_algorithm)(m_inputSpacepoints(ctx), m_inputMeasurements(ctx));
  m_cfg.detector->backend().synchronize();

  ACTS_DEBUG("Found " << m_algorithm->copy().get_size(seeds) << " seeds");

  m_outputSeeds(ctx, std::move(seeds));
  return ProcessCode::SUCCESS;
}

}  // namespace ActsExamples
