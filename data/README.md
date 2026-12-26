# Benchmark instances and OSM attribution

The nine benchmark JSON files (`*_nodes.json`, 10/60/90/120 nodes for three
cities) combine real OpenStreetMap-derived LOD1 building prisms with
semi-synthetic customer demands and service dwells.

- Building footprints, heights and city geometry: © OpenStreetMap contributors,
  licensed under the Open Database License (ODbL),
  <https://www.openstreetmap.org/copyright>. These files are not relicensed by
  the repository's MIT licence.
- Scenario modifications (documented in the paper and
  `results/logs/instance_geometry_audit.json`): LOD1 extrusion, coordinate
  recentering, and deterministic clearance repair of customer points outside
  inflated footprints. No synthetic building geometry is added.
- Demand, service-time and fleet parameters are scenario assumptions, not OSM
  attributes.
