"""Use an adapted UDF as a world-space filter for an existing SDF/MC mesh.

This does *not* mesh the UDF.  The input Marching-Cubes mesh remains the
geometry source.  The adapted UDF is queried at the MC triangle centroid and
three edge midpoints using the same target/accessory handles and the same
adaptation YAML.  Connected high-UDF face patches are removed as likely false
caps across intentional openings.

Because the UDF is evaluated directly at the MC vertices in world space, there
is no independent UDF extraction cube, bbox normalization, or post-hoc scale
alignment.
"""

from __future__ import annotations

import json
import os
import os.path as op
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import trimesh

from agent_3dvec_udf import AgentUDF
from seam_optimization import build_seam_plan
from udf_cut_boundary_cleanup import (
    boundary_point_cloud,
    cleanup_cut_boundary,
)
from shared_deformation_0117 import BINDING, seam_plan_from_items, configure_query
from snug_field_io import (
    load_shared_snug_field,
    resolve_shared_snug_field_path,
    snug_field_stats,
)
from udf_cut_subtriangle import clip_accepted_udf_components
from udf_cut_combined_transfer import transfer_udf_cut_to_combined_mesh
from root_leaf_combination import build_root_leaf_plan
from udf_cut_root_leaf_transfer import transfer_udf_cut_root_leaves
from udf_cut_cap_guard_0071 import (
    calibrate_p95_from_final_faces, endcap_face_evidence, filter_cap_components,
)
from udf_cut_evidence_0074 import export_evidence, classify_face_evidence
from udf_cut_curve_local_0081 import (
    LocalExpansionSettings, project_faces_to_curve_arclength, expand_face_mask,
)
from udf_cut_reconcile_0079 import vote_agreement, keep_largest_edge_component
from udf_cut_final_root_leaves import (
    load_final_root_leaf_meshes, export_direct_root_leaf_results,
    curve_interval_owner_masks,
)


@dataclass
class _ComponentDecision:
    component_id: int
    face_count: int
    seed_count: int
    seed_fraction: float
    area: float
    score_min: float
    score_median: float
    score_max: float
    ring_face_count: int
    ring_score_median: Optional[float]
    touches_existing_boundary: bool
    reference_distance: Optional[float]
    accepted: bool
    reason: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "component_id": self.component_id,
            "face_count": self.face_count,
            "seed_count": self.seed_count,
            "seed_fraction": self.seed_fraction,
            "area": self.area,
            "score_min": self.score_min,
            "score_median": self.score_median,
            "score_max": self.score_max,
            "ring_face_count": self.ring_face_count,
            "ring_score_median": self.ring_score_median,
            "touches_existing_boundary": self.touches_existing_boundary,
            "reference_distance": self.reference_distance,
            "accepted": self.accepted,
            "reason": self.reason,
        }


class AgentUDFCut(AgentUDF):
    """Direct adapted-UDF cap removal for an already reconstructed MC mesh."""

    @staticmethod
    def _auto_candidate_rejection_reasons(
        *,
        accepted_components: int,
        removed_faces: int,
        removed_fraction: float,
        min_removed_fraction: float,
        max_removed_fraction: float,
        topology_preserved: bool,
        require_topology_preserved: bool,
        median_ring_contrast: Optional[float],
        min_ring_contrast_world: float,
        positive_ring_fraction: float,
        min_positive_ring_fraction: float,
    ) -> List[str]:
        """Explain why an auto-threshold candidate is ineligible.

        Diagnostic only: this mirrors the existing ``eligible`` predicate and
        must not participate in candidate selection.
        """
        reasons: List[str] = []
        if int(accepted_components) <= 0:
            reasons.append("no_accepted_components")
        if int(removed_faces) <= 0:
            reasons.append("removed_faces_zero")
        if float(removed_fraction) < float(min_removed_fraction):
            reasons.append("removed_fraction_below_min")
        if float(removed_fraction) > float(max_removed_fraction):
            reasons.append("removed_fraction_above_max")
        if bool(require_topology_preserved) and not bool(topology_preserved):
            reasons.append("topology_changed")
        if median_ring_contrast is None:
            reasons.append("no_ring_contrast")
        elif float(median_ring_contrast) < float(min_ring_contrast_world):
            reasons.append("ring_contrast_below_min")
        if float(positive_ring_fraction) < float(min_positive_ring_fraction):
            reasons.append("ring_positive_fraction_below_min")
        return reasons

    @staticmethod
    def _absolute_hysteresis_with_saturation_guard(
        usable_scores: np.ndarray,
        *,
        seed_world: float,
        grow_world: float,
        far_world: float,
        far_band_world: float,
        min_informative_fraction: float,
        min_informative_faces: int,
    ) -> Tuple[float, float, Dict[str, object]]:
        """Use metric UDF thresholds, abstaining only on a far-value plateau.

        The UDF value is already a world-space distance-like signal.  Do not
        recalibrate that distance from the SDF mesh's own score distribution;
        otherwise a mesh with lots of unsupported geometry teaches the cutter
        to tolerate that same geometry.  The only distributional decision here
        is whether the queried UDF contains enough non-sentinel information to
        trust the absolute thresholds at all.
        """
        scores = np.asarray(usable_scores, dtype=np.float64).reshape(-1)
        scores = scores[np.isfinite(scores)]
        if len(scores) == 0:
            raise RuntimeError(
                "absolute UDF hysteresis needs at least one usable finite score"
            )

        seed_world = float(seed_world)
        grow_world = float(grow_world)
        far_world = float(far_world)
        far_band_world = float(far_band_world)
        min_informative_fraction = float(min_informative_fraction)
        min_informative_faces = max(0, int(min_informative_faces))

        if seed_world <= 0.0 or grow_world < 0.0:
            raise ValueError(
                "absolute UDF hysteresis requires seed > 0 and grow >= 0"
            )
        if grow_world >= seed_world:
            raise ValueError(
                "absolute UDF hysteresis requires grow_world < seed_world"
            )
        if far_band_world < 0.0:
            raise ValueError("far_value_band_world must be >= 0")
        if not (0.0 <= min_informative_fraction <= 1.0):
            raise ValueError(
                "min_informative_fraction must be in [0, 1]"
            )

        far_cutoff = far_world - far_band_world
        informative = scores < far_cutoff
        informative_faces = int(np.sum(informative))
        required_informative = max(
            min_informative_faces,
            int(np.ceil(min_informative_fraction * len(scores))),
        )
        saturated = informative_faces < required_informative
        far_like_fraction = float(np.mean(~informative))

        selected_seed = seed_world
        selected_grow = grow_world
        if saturated:
            score_max = float(np.max(scores))
            margin = max(1.0e-6, abs(score_max) * 1.0e-6)
            selected_seed = score_max + margin
            selected_grow = selected_seed

        report = {
            "enabled": True,
            "mode": "absolute_hysteresis",
            "configured_seed_world": seed_world,
            "configured_grow_world": grow_world,
            "far_value": far_world,
            "far_value_band_world": far_band_world,
            "far_cutoff_world": far_cutoff,
            "far_like_fraction": far_like_fraction,
            "informative_faces": informative_faces,
            "usable_faces": int(len(scores)),
            "required_informative_faces": int(required_informative),
            "saturated": bool(saturated),
            "seed_world": selected_seed,
            "grow_world": selected_grow,
        }
        return selected_seed, selected_grow, report

    def _estimate_udf_metric_calibration(
        self,
        mesh: trimesh.Trimesh,
        *,
        face_scores: np.ndarray,
        usable_faces: np.ndarray,
        avatar_curve,
        adapt_arg: dict,
        accessory_key: str,
        model_batch_size: int,
        far_world: float,
        seed_world: float,
        grow_world: float,
        max_samples: int = 256,
        min_samples: int = 32,
        epsilon_edge_fraction: float = 0.05,
        band_low_fraction: float = 0.25,
        band_high_fraction: float = 0.75,
        far_band_world: float = 0.002,
    ) -> Dict[str, object]:
        """Estimate the local metric distortion of the adapted UDF.

        The network is trained in accessory/query coordinates.  After the
        inverse adaptation warp, ``g(x) = f(T^-1(x))`` has the right zero set
        but is generally no longer an exact world-space distance field. Near
        a supported surface, ``g / ||grad_x g||`` is the first-order
        re-distance approximation.

        This calibration samples a small number of already-computed low-UDF
        MC face centroids and estimates ``||grad_x g||`` with central
        differences.  Its proposed seed/grow values are the raw-model
        thresholds corresponding to the configured world-space tolerances
        under one robust per-adaptation metric scale.
        """
        scores = np.asarray(face_scores, dtype=np.float64).reshape(-1)
        usable = np.asarray(usable_faces, dtype=bool).reshape(-1)
        finite = usable & np.isfinite(scores)

        edge_lengths = np.asarray(mesh.edges_unique_length, dtype=np.float64)
        edge_lengths = edge_lengths[np.isfinite(edge_lengths) & (edge_lengths > 0.0)]
        if len(edge_lengths) == 0:
            return {
                "enabled": True,
                "status": "no_finite_edges",
                "sample_count": 0,
            }

        median_edge = float(np.median(edge_lengths))
        epsilon_world = max(1.0e-6, float(epsilon_edge_fraction) * median_edge)

        seed_world = float(seed_world)
        grow_world = float(grow_world)
        band_lo = max(1.0e-6, float(band_low_fraction) * seed_world)
        band_hi = max(band_lo, float(band_high_fraction) * seed_world)

        candidate = np.flatnonzero(
            finite & (scores >= band_lo) & (scores <= band_hi)
        )
        fallback = False
        if len(candidate) < int(min_samples):
            fallback = True
            candidate = np.flatnonzero(
                finite & (scores > 1.0e-6) & (scores <= seed_world)
            )

        if len(candidate) == 0:
            return {
                "enabled": True,
                "status": "no_near_surface_candidates",
                "sample_count": 0,
                "median_edge_world": median_edge,
                "epsilon_world": epsilon_world,
                "score_band_world": [band_lo, band_hi],
                "fallback_band": fallback,
            }

        # Deterministic coverage across the candidate score range.
        order = candidate[np.argsort(scores[candidate])]
        take = min(max(1, int(max_samples)), len(order))
        if take < len(order):
            positions = np.linspace(0, len(order) - 1, take).astype(np.int64)
            selected = order[positions]
        else:
            selected = order

        centers = np.asarray(mesh.triangles_center, dtype=np.float64)[selected]
        offsets = np.repeat(centers[None, :, :], 6, axis=0)
        for axis in range(3):
            offsets[2 * axis, :, axis] += epsilon_world
            offsets[2 * axis + 1, :, axis] -= epsilon_world

        values, valid = self._query_adapted_raw_udf(
            offsets.reshape(-1, 3),
            avatar_curve=avatar_curve,
            adapt_arg=adapt_arg,
            accessory_key=accessory_key,
            batch_size=int(model_batch_size),
            far_world=float(far_world),
            return_valid=True,
        )
        values = np.asarray(values, dtype=np.float64).reshape(6, -1)
        valid = np.asarray(valid, dtype=bool).reshape(6, -1)

        far_cutoff = float(far_world) - max(0.0, float(far_band_world))
        valid &= np.isfinite(values) & (values < far_cutoff)
        sample_valid = np.all(valid, axis=0)

        grad = np.full((len(selected), 3), np.nan, dtype=np.float64)
        for axis in range(3):
            axis_valid = valid[2 * axis] & valid[2 * axis + 1]
            rows = np.flatnonzero(axis_valid)
            if len(rows):
                grad[rows, axis] = (
                    values[2 * axis, rows] - values[2 * axis + 1, rows]
                ) / (2.0 * epsilon_world)

        grad_norm = np.linalg.norm(grad, axis=1)
        grad_valid = (
            sample_valid
            & np.all(np.isfinite(grad), axis=1)
            & np.isfinite(grad_norm)
            & (grad_norm > 1.0e-3)
            & (grad_norm < 100.0)
        )
        good = grad_norm[grad_valid]

        report: Dict[str, object] = {
            "enabled": True,
            "status": "ok" if len(good) >= int(min_samples) else "too_few_valid_gradients",
            "candidate_faces": int(len(candidate)),
            "sample_count": int(len(selected)),
            "valid_gradient_count": int(len(good)),
            "median_edge_world": median_edge,
            "epsilon_world": epsilon_world,
            "score_band_world": [band_lo, band_hi],
            "fallback_band": fallback,
            "configured_seed_world": seed_world,
            "configured_grow_world": grow_world,
        }
        if len(good):
            qs = np.percentile(good, [10, 25, 50, 75, 90])
            metric_scale = float(qs[2])
            report.update(
                {
                    "gradient_norm_percentiles": {
                        "10": float(qs[0]),
                        "25": float(qs[1]),
                        "50": metric_scale,
                        "75": float(qs[3]),
                        "90": float(qs[4]),
                    },
                    "metric_scale": metric_scale,
                    "proposed_seed_raw": seed_world * metric_scale,
                    "proposed_grow_raw": grow_world * metric_scale,
                }
            )
        return report

    @staticmethod
    def _safe_label(text: str) -> str:
        return str(text).replace("|", "_").replace("/", "_")

    @staticmethod
    def _resolve_path_spec(
        spec: str,
        *,
        root_path: str,
        item_index: int,
        mode: str,
        accessory_key: str,
        target_key: str,
    ) -> str:
        if not spec:
            raise ValueError("A mesh path specification is required.")

        formatted = str(spec).format(
            index=item_index,
            mode=mode,
            accessory=AgentUDFCut._safe_label(accessory_key),
            target=AgentUDFCut._safe_label(target_key),
        )
        path = formatted if op.isabs(formatted) else op.join(root_path, formatted)
        path = op.abspath(op.expanduser(path))
        if not op.isfile(path):
            raise FileNotFoundError(f"Mesh file not found: {path}")
        return path

    @staticmethod
    def _mesh_from_face_mask(mesh: trimesh.Trimesh, mask: np.ndarray) -> trimesh.Trimesh:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.shape[0] != len(mesh.faces):
            raise ValueError(
                f"Face mask length mismatch: {mask.shape[0]} vs {len(mesh.faces)}"
            )
        if not np.any(mask):
            return trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )
        out = trimesh.Trimesh(
            vertices=np.asarray(mesh.vertices, dtype=np.float64).copy(),
            faces=np.asarray(mesh.faces, dtype=np.int64)[mask].copy(),
            process=False,
        )
        out.remove_unreferenced_vertices()
        return out

    @staticmethod
    def _topology_stats(mesh: trimesh.Trimesh) -> Dict[str, object]:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(faces) == 0:
            return {
                "vertices": int(len(mesh.vertices)),
                "faces": 0,
                "boundary_edges": 0,
                "nonmanifold_edges": 0,
                "components": 0,
            }

        edges = np.sort(
            np.concatenate(
                [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
                axis=0,
            ),
            axis=1,
        )
        _unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

        # Vertex-connected component count.  This works even for non-manifold
        # intermediate meshes and does not require trimesh.split().
        n_vertices = len(mesh.vertices)
        parent = np.arange(n_vertices, dtype=np.int64)
        rank = np.zeros(n_vertices, dtype=np.int8)

        def find(x: int) -> int:
            x = int(x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

        for tri in faces:
            union(int(tri[0]), int(tri[1]))
            union(int(tri[1]), int(tri[2]))
            union(int(tri[2]), int(tri[0]))

        roots = {find(int(v)) for v in np.unique(faces)}
        return {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(faces)),
            "boundary_edges": int(np.sum(counts == 1)),
            "nonmanifold_edges": int(np.sum(counts > 2)),
            "components": int(len(roots)),
        }

    @classmethod
    def _cleanup_tiny_vertex_components(
        cls,
        mesh: trimesh.Trimesh,
        *,
        min_faces: int,
        min_fraction_of_largest: float = 0.0,
        keep_largest_only: bool = False,
    ) -> Tuple[trimesh.Trimesh, trimesh.Trimesh, Dict[str, object]]:
        """Remove vertex-connected leftovers after a UDF cut.

        A legitimate opening can leave isolated triangle islands in the kept
        mesh. Those islands should not inflate post-cut topology statistics or
        be used as kept evidence during combined transfer. Connectivity is
        vertex-based (not ``trimesh.split`` face adjacency) so non-manifold
        junctions still count as connected.
        """
        base_min_faces = max(int(min_faces), 0)
        min_fraction_of_largest = float(min_fraction_of_largest)
        if min_fraction_of_largest < 0.0:
            raise ValueError("min_fraction_of_largest must be >= 0")

        before = cls._topology_stats(mesh)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(faces) == 0:
            empty = trimesh.Trimesh(
                vertices=np.zeros((0, 3), dtype=np.float64),
                faces=np.zeros((0, 3), dtype=np.int64),
                process=False,
            )
            return mesh.copy(), empty, {
                "enabled": (
                    base_min_faces > 0 or min_fraction_of_largest > 0.0
                ),
                "base_min_faces": base_min_faces,
                "min_fraction_of_largest": min_fraction_of_largest,
                "largest_component_faces": 0,
                "effective_min_faces": base_min_faces,
                "keep_largest_only": bool(keep_largest_only),
                "component_face_counts": [],
                "kept_components": int(before["components"]),
                "removed_components": 0,
                "removed_faces": 0,
                "before": before,
                "after": before,
            }

        n_vertices = len(mesh.vertices)
        parent = np.arange(n_vertices, dtype=np.int64)
        rank = np.zeros(n_vertices, dtype=np.int8)

        def find(x: int) -> int:
            x = int(x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

        for tri in faces:
            union(int(tri[0]), int(tri[1]))
            union(int(tri[1]), int(tri[2]))
            union(int(tri[2]), int(tri[0]))

        face_roots = np.asarray(
            [find(int(tri[0])) for tri in faces], dtype=np.int64
        )
        roots, counts = np.unique(face_roots, return_counts=True)
        order = np.argsort(counts)[::-1]
        component_face_counts = [int(v) for v in counts[order]]
        largest_component_faces = (
            int(component_face_counts[0]) if component_face_counts else 0
        )
        relative_min_faces = int(
            np.ceil(min_fraction_of_largest * largest_component_faces)
        )
        effective_min_faces = max(base_min_faces, relative_min_faces)

        if keep_largest_only and roots.size:
            # Final combined garment must remain one connected surface.  Keep
            # exactly the largest vertex-connected component; unlike the
            # per-piece cleanup, do not preserve substantial secondary islands.
            keep_roots = np.asarray([roots[int(np.argmax(counts))]], dtype=np.int64)
        else:
            keep_roots = roots[counts >= effective_min_faces]
            # Conservative guard: never let cleanup erase an entire non-empty mesh.
            if keep_roots.size == 0 and roots.size:
                keep_roots = np.asarray([roots[int(np.argmax(counts))]], dtype=np.int64)

        keep_root_mask = np.isin(roots, keep_roots)
        keep_mask = np.isin(face_roots, keep_roots)
        cleaned = cls._mesh_from_face_mask(mesh, keep_mask)
        removed = cls._mesh_from_face_mask(mesh, ~keep_mask)
        after = cls._topology_stats(cleaned)
        report = {
            "enabled": (
                base_min_faces > 0 or min_fraction_of_largest > 0.0
            ),
            "base_min_faces": base_min_faces,
            "min_fraction_of_largest": min_fraction_of_largest,
            "largest_component_faces": largest_component_faces,
            "effective_min_faces": effective_min_faces,
            "keep_largest_only": bool(keep_largest_only),
            "component_face_counts": component_face_counts,
            "kept_components": int(np.sum(keep_root_mask)),
            "removed_components": int(np.sum(~keep_root_mask)),
            "removed_faces": int(np.sum(~keep_mask)),
            "before": before,
            "after": after,
        }
        return cleaned, removed, report

    @staticmethod
    def _existing_boundary_faces(mesh: trimesh.Trimesh) -> np.ndarray:
        faces = np.asarray(mesh.faces, dtype=np.int64)
        result = np.zeros(len(faces), dtype=bool)
        if len(faces) == 0:
            return result

        face_ids = np.tile(np.arange(len(faces), dtype=np.int64), 3)
        edges = np.concatenate(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
        )
        edges = np.sort(edges, axis=1)
        _, inverse, counts = np.unique(
            edges, axis=0, return_inverse=True, return_counts=True
        )
        result[face_ids[counts[inverse] == 1]] = True
        return result

    @staticmethod
    def _face_components_fast(
        mask: np.ndarray, adjacency: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Return active face components using SciPy's compiled graph traversal.

        The automatic percentile search evaluates the same large MC mesh many
        times.  The old helper ran a Python union/find loop over every face
        adjacency for every candidate pair, which dominates runtime on 512+
        meshes.  This helper preserves the same face-adjacency notion of a
        component while moving the graph traversal into scipy.sparse.csgraph.

        The returned ``labels`` array is indexed by global face id.  Inactive
        faces are -1; active faces contain a compact component id matching the
        returned component list.
        """
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        active = np.flatnonzero(mask)
        labels_out = np.full(mask.shape[0], -1, dtype=np.int64)
        if active.size == 0:
            return [], labels_out

        adjacency = np.asarray(adjacency, dtype=np.int64)
        if adjacency.size == 0:
            labels_out[active] = np.arange(active.size, dtype=np.int64)
            return [np.asarray([f], dtype=np.int64) for f in active], labels_out

        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except Exception:
            # Keep the historical implementation as a correctness fallback.
            components = AgentUDFCut._face_components(mask, adjacency)
            for component_id, face_ids in enumerate(components):
                labels_out[face_ids] = component_id
            return components, labels_out

        # Work only on active faces so the sparse graph scales with the grow
        # region rather than with the complete mesh.
        local = np.full(mask.shape[0], -1, dtype=np.int64)
        local[active] = np.arange(active.size, dtype=np.int64)
        a = adjacency[:, 0]
        b = adjacency[:, 1]
        keep = mask[a] & mask[b]
        aa = local[a[keep]]
        bb = local[b[keep]]

        rows = np.concatenate([aa, bb])
        cols = np.concatenate([bb, aa])
        data = np.ones(rows.shape[0], dtype=np.uint8)
        graph = coo_matrix(
            (data, (rows, cols)), shape=(active.size, active.size)
        ).tocsr()
        _n_components, local_labels = connected_components(
            graph, directed=False, return_labels=True
        )

        # Group without a Python pass over every active face.  Stable sorting
        # also leaves face ids ascending inside a component, matching the old
        # helper's deterministic traversal closely.
        order = np.argsort(local_labels, kind="stable")
        sorted_faces = active[order]
        sorted_labels = local_labels[order]
        cuts = np.flatnonzero(np.diff(sorted_labels)) + 1
        components = [
            np.asarray(chunk, dtype=np.int64)
            for chunk in np.split(sorted_faces, cuts)
            if len(chunk)
        ]
        components.sort(key=lambda ids: int(ids[0]))
        for component_id, face_ids in enumerate(components):
            labels_out[face_ids] = component_id
        return components, labels_out

    @staticmethod
    def _component_rings_fast(
        grow_mask: np.ndarray,
        component_labels: np.ndarray,
        adjacency: np.ndarray,
        n_components: int,
    ) -> List[np.ndarray]:
        """Compute all one-face component rings in one vectorized pass."""
        rings = [np.zeros((0,), dtype=np.int64) for _ in range(n_components)]
        if n_components == 0:
            return rings

        grow_mask = np.asarray(grow_mask, dtype=bool).reshape(-1)
        adjacency = np.asarray(adjacency, dtype=np.int64)
        if adjacency.size == 0:
            return rings

        a = adjacency[:, 0]
        b = adjacency[:, 1]
        cross = grow_mask[a] ^ grow_mask[b]
        if not np.any(cross):
            return rings

        aa = a[cross]
        bb = b[cross]
        a_inside = grow_mask[aa]
        inside = np.where(a_inside, aa, bb)
        outside = np.where(a_inside, bb, aa)
        comp = component_labels[inside]
        valid = comp >= 0
        if not np.any(valid):
            return rings

        pairs = np.stack([comp[valid], outside[valid]], axis=1)
        pairs = np.unique(pairs, axis=0)
        order = np.argsort(pairs[:, 0], kind="stable")
        pairs = pairs[order]
        comp_ids = pairs[:, 0]
        cuts = np.flatnonzero(np.diff(comp_ids)) + 1
        for chunk in np.split(pairs, cuts):
            if len(chunk):
                rings[int(chunk[0, 0])] = np.asarray(chunk[:, 1], dtype=np.int64)
        return rings

    @staticmethod
    def _prepare_search_topology(mesh: trimesh.Trimesh) -> Dict[str, np.ndarray]:
        """Precompute immutable edge data reused by every threshold pair."""
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(faces) == 0:
            return {
                "faces": faces,
                "unique_edges": np.zeros((0, 2), dtype=np.int64),
                "face_edge_ids": np.zeros((0, 3), dtype=np.int64),
                "edge_total_counts": np.zeros((0,), dtype=np.int64),
                "n_vertices": np.asarray([len(mesh.vertices)], dtype=np.int64),
            }

        face_edges = np.stack(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1
        )
        flat_edges = np.sort(face_edges.reshape(-1, 2), axis=1)
        unique_edges, inverse, counts = np.unique(
            flat_edges, axis=0, return_inverse=True, return_counts=True
        )
        return {
            "faces": faces,
            "unique_edges": np.asarray(unique_edges, dtype=np.int64),
            "face_edge_ids": np.asarray(inverse, dtype=np.int64).reshape(-1, 3),
            "edge_total_counts": np.asarray(counts, dtype=np.int64),
            "n_vertices": np.asarray([len(mesh.vertices)], dtype=np.int64),
        }

    @staticmethod
    def _component_count_from_edge_counts(
        topology: Dict[str, np.ndarray], edge_counts: np.ndarray
    ) -> Tuple[int, int]:
        """Return (used vertex count, vertex-connected component count)."""
        edge_counts = np.asarray(edge_counts, dtype=np.int64).reshape(-1)
        selected_edges = topology["unique_edges"][edge_counts > 0]
        if len(selected_edges) == 0:
            return 0, 0

        used_vertices = np.unique(selected_edges.reshape(-1))
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except Exception:
            # Rare fallback: a compact union/find over only selected edges.
            parent = np.arange(used_vertices.size, dtype=np.int64)
            rank = np.zeros(used_vertices.size, dtype=np.int8)
            local = np.full(
                int(topology["n_vertices"][0]), -1, dtype=np.int64
            )
            local[used_vertices] = np.arange(used_vertices.size, dtype=np.int64)

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = int(parent[x])
                return x

            def union(a: int, b: int) -> None:
                ra, rb = find(a), find(b)
                if ra == rb:
                    return
                if rank[ra] < rank[rb]:
                    parent[ra] = rb
                elif rank[ra] > rank[rb]:
                    parent[rb] = ra
                else:
                    parent[rb] = ra
                    rank[ra] += 1

            for a, b in local[selected_edges]:
                union(int(a), int(b))
            roots = {find(i) for i in range(used_vertices.size)}
            return int(used_vertices.size), int(len(roots))

        local = np.full(int(topology["n_vertices"][0]), -1, dtype=np.int64)
        local[used_vertices] = np.arange(used_vertices.size, dtype=np.int64)
        local_edges = local[selected_edges]
        rows = np.concatenate([local_edges[:, 0], local_edges[:, 1]])
        cols = np.concatenate([local_edges[:, 1], local_edges[:, 0]])
        data = np.ones(rows.shape[0], dtype=np.uint8)
        graph = coo_matrix(
            (data, (rows, cols)),
            shape=(used_vertices.size, used_vertices.size),
        ).tocsr()
        n_components = connected_components(
            graph, directed=False, return_labels=False
        )
        return int(used_vertices.size), int(n_components)

    @classmethod
    def _topology_stats_from_remove_mask(
        cls,
        topology: Dict[str, np.ndarray],
        remove_mask: np.ndarray,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Compute kept/removed topology directly from a face mask.

        This avoids constructing two Trimesh objects and calling ``np.unique``
        on all triangle edges for every percentile candidate.
        """
        remove_mask = np.asarray(remove_mask, dtype=bool).reshape(-1)
        face_edge_ids = topology["face_edge_ids"]
        n_edges = len(topology["edge_total_counts"])
        if np.any(remove_mask):
            removed_edge_counts = np.bincount(
                face_edge_ids[remove_mask].reshape(-1), minlength=n_edges
            ).astype(np.int64, copy=False)
        else:
            removed_edge_counts = np.zeros(n_edges, dtype=np.int64)
        kept_edge_counts = topology["edge_total_counts"] - removed_edge_counts

        kept_vertices, kept_components = cls._component_count_from_edge_counts(
            topology, kept_edge_counts
        )
        removed_vertices, removed_components = cls._component_count_from_edge_counts(
            topology, removed_edge_counts
        )

        kept_stats = {
            "vertices": kept_vertices,
            "faces": int(np.sum(~remove_mask)),
            "boundary_edges": int(np.sum(kept_edge_counts == 1)),
            "nonmanifold_edges": int(np.sum(kept_edge_counts > 2)),
            "components": kept_components,
        }
        removed_stats = {
            "vertices": removed_vertices,
            "faces": int(np.sum(remove_mask)),
            "boundary_edges": int(np.sum(removed_edge_counts == 1)),
            "nonmanifold_edges": int(np.sum(removed_edge_counts > 2)),
            "components": removed_components,
        }
        return kept_stats, removed_stats

    @classmethod
    def _evaluate_cut_candidate_fast(
        cls,
        mesh: trimesh.Trimesh,
        *,
        face_scores: np.ndarray,
        usable_faces: np.ndarray,
        seed_world: float,
        grow_world: float,
        min_faces: int,
        min_seed_faces: int,
        min_seed_fraction: float,
        min_area_world2: float,
        preserve_existing_boundaries: bool,
        reference_tree,
        reference_max_distance_world: Optional[float],
        adjacency: np.ndarray,
        face_areas: np.ndarray,
        existing_boundary_faces: np.ndarray,
        centroids: np.ndarray,
        topology: Dict[str, np.ndarray],
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        List[_ComponentDecision],
        np.ndarray,
        Dict[str, object],
        Dict[str, object],
    ]:
        """Evaluate one seed/grow pair without materializing candidate meshes."""
        if grow_world > seed_world:
            raise ValueError(
                f"udf_cut_grow_world ({grow_world}) must be <= "
                f"udf_cut_seed_world ({seed_world})."
            )

        scores = np.asarray(face_scores, dtype=np.float64).reshape(-1)
        usable = np.asarray(usable_faces, dtype=bool).reshape(-1)
        seed_mask = usable & (scores >= float(seed_world))
        grow_mask = usable & (scores >= float(grow_world))

        components, labels = cls._face_components_fast(grow_mask, adjacency)
        rings = cls._component_rings_fast(
            grow_mask, labels, adjacency, len(components)
        )
        remove_mask = np.zeros(len(mesh.faces), dtype=bool)
        decisions: List[_ComponentDecision] = []

        for component_id, face_ids in enumerate(components):
            seed_count = int(np.sum(seed_mask[face_ids]))
            face_count = int(len(face_ids))
            seed_fraction = float(seed_count / max(face_count, 1))
            area = float(np.sum(face_areas[face_ids]))
            comp_scores = scores[face_ids]
            ring = rings[component_id]
            ring_valid = ring[np.isfinite(scores[ring])] if len(ring) else ring
            ring_median = (
                float(np.median(scores[ring_valid])) if len(ring_valid) else None
            )
            touches_boundary = bool(np.any(existing_boundary_faces[face_ids]))

            reference_distance = None
            if reference_tree is not None:
                probe_faces = ring if len(ring) else face_ids
                distances, _ = reference_tree.query(centroids[probe_faces], k=1)
                reference_distance = float(np.min(np.asarray(distances)))

            accepted = True
            reason = "accepted"
            if face_count < int(min_faces):
                accepted, reason = False, "too_few_faces"
            elif seed_count < int(min_seed_faces):
                accepted, reason = False, "too_few_seed_faces"
            elif seed_fraction < float(min_seed_fraction):
                accepted, reason = False, "seed_fraction_too_low"
            elif area < float(min_area_world2):
                accepted, reason = False, "area_too_small"
            elif preserve_existing_boundaries and touches_boundary:
                accepted, reason = False, "touches_existing_boundary"
            elif (
                reference_tree is not None
                and reference_max_distance_world is not None
                and reference_distance is not None
                and reference_distance > float(reference_max_distance_world)
            ):
                accepted, reason = False, "far_from_reference_boundary"

            if accepted:
                remove_mask[face_ids] = True

            decisions.append(
                _ComponentDecision(
                    component_id=component_id,
                    face_count=face_count,
                    seed_count=seed_count,
                    seed_fraction=seed_fraction,
                    area=area,
                    score_min=float(np.min(comp_scores)),
                    score_median=float(np.median(comp_scores)),
                    score_max=float(np.max(comp_scores)),
                    ring_face_count=int(len(ring)),
                    ring_score_median=ring_median,
                    touches_existing_boundary=touches_boundary,
                    reference_distance=reference_distance,
                    accepted=accepted,
                    reason=reason,
                )
            )

        kept_stats, removed_stats = cls._topology_stats_from_remove_mask(
            topology, remove_mask
        )
        return (
            seed_mask,
            grow_mask,
            decisions,
            remove_mask,
            kept_stats,
            removed_stats,
        )

    @staticmethod
    def _face_components(mask: np.ndarray, adjacency: np.ndarray) -> List[np.ndarray]:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        active = np.flatnonzero(mask)
        if active.size == 0:
            return []

        parent = np.arange(mask.shape[0], dtype=np.int64)
        rank = np.zeros(mask.shape[0], dtype=np.int8)

        def find(x: int) -> int:
            x = int(x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

        for pair in np.asarray(adjacency, dtype=np.int64):
            a, b = int(pair[0]), int(pair[1])
            if mask[a] and mask[b]:
                union(a, b)

        groups: Dict[int, List[int]] = {}
        for face_id in active:
            groups.setdefault(find(int(face_id)), []).append(int(face_id))
        return [np.asarray(ids, dtype=np.int64) for ids in groups.values()]

    @staticmethod
    def _component_ring(
        component_faces: np.ndarray,
        adjacency: np.ndarray,
        n_faces: int,
    ) -> np.ndarray:
        in_component = np.zeros(n_faces, dtype=bool)
        in_component[np.asarray(component_faces, dtype=np.int64)] = True
        ring = []
        for a, b in np.asarray(adjacency, dtype=np.int64):
            a, b = int(a), int(b)
            if in_component[a] and not in_component[b]:
                ring.append(b)
            elif in_component[b] and not in_component[a]:
                ring.append(a)
        if not ring:
            return np.zeros((0,), dtype=np.int64)
        return np.unique(np.asarray(ring, dtype=np.int64))

    @staticmethod
    def _exact_weld_for_boundary(mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(vertices) == 0 or len(faces) == 0:
            return vertices, faces
        unique_vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
        welded_faces = inverse[faces]
        repeated = (
            (welded_faces[:, 0] == welded_faces[:, 1])
            | (welded_faces[:, 1] == welded_faces[:, 2])
            | (welded_faces[:, 2] == welded_faces[:, 0])
        )
        return unique_vertices, welded_faces[~repeated]

    @classmethod
    def _large_reference_boundary_points(
        cls,
        reference_mesh: trimesh.Trimesh,
        *,
        min_edges: int,
        min_span_world: float,
    ) -> np.ndarray:
        vertices, faces = cls._exact_weld_for_boundary(reference_mesh)
        if len(faces) == 0:
            return np.zeros((0, 3), dtype=np.float64)

        edges = np.sort(
            np.concatenate(
                [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
                axis=0,
            ),
            axis=1,
        )
        unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
        boundary_edges = unique_edges[counts == 1]
        if len(boundary_edges) == 0:
            return np.zeros((0, 3), dtype=np.float64)

        boundary_vertices = np.unique(boundary_edges.reshape(-1))
        parent = {int(v): int(v) for v in boundary_vertices}

        def find(v: int) -> int:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for a, b in boundary_edges:
            union(int(a), int(b))

        edge_groups: Dict[int, List[Tuple[int, int]]] = {}
        for a, b in boundary_edges:
            edge_groups.setdefault(find(int(a)), []).append((int(a), int(b)))

        kept_points = []
        for group_edges in edge_groups.values():
            if len(group_edges) < int(min_edges):
                continue
            ids = np.unique(np.asarray(group_edges, dtype=np.int64).reshape(-1))
            points = vertices[ids]
            span = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
            if span < float(min_span_world):
                continue
            kept_points.append(points)

        if not kept_points:
            return np.zeros((0, 3), dtype=np.float64)
        return np.concatenate(kept_points, axis=0)

    def _query_face_scores(
        self,
        mesh: trimesh.Trimesh,
        *,
        avatar_curve,
        adapt_arg: dict,
        accessory_key: str,
        model_batch_size: int,
        query_batch_size: int,
        far_world: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        tri = vertices[faces]

        samples = np.stack(
            [
                tri.mean(axis=1),
                0.5 * (tri[:, 0] + tri[:, 1]),
                0.5 * (tri[:, 1] + tri[:, 2]),
                0.5 * (tri[:, 2] + tri[:, 0]),
            ],
            axis=1,
        )
        flat = samples.reshape(-1, 3)
        values = np.empty(flat.shape[0], dtype=np.float64)
        valid = np.zeros(flat.shape[0], dtype=bool)

        query_batch_size = max(1, int(query_batch_size))
        for start in range(0, flat.shape[0], query_batch_size):
            end = min(start + query_batch_size, flat.shape[0])
            value_chunk, valid_chunk = self._query_adapted_raw_udf(
                flat[start:end],
                avatar_curve=avatar_curve,
                adapt_arg=adapt_arg,
                accessory_key=accessory_key,
                batch_size=int(model_batch_size),
                far_world=float(far_world),
                return_valid=True,
            )
            values[start:end] = np.asarray(value_chunk, dtype=np.float64)
            valid[start:end] = np.asarray(valid_chunk, dtype=bool)

        values = values.reshape(len(faces), 4)
        valid = valid.reshape(len(faces), 4)
        masked = np.where(valid, values, np.nan)

        valid_counts = valid.sum(axis=1)

        # A face is usable only when its centroid is valid and at least one
        # additional sample is valid.
        candidate = valid[:, 0] & (valid_counts >= 2)

        scores = np.full(len(faces), np.nan, dtype=np.float64)

        # Do not pass all-NaN rows to np.nanmedian.
        if np.any(candidate):
            scores[candidate] = np.nanmedian(masked[candidate], axis=1)

        usable = candidate & np.isfinite(scores)
        scores[~usable] = np.nan
        return scores, usable, values, valid

    def _query_face_scores_for_ids(
        self,
        mesh: trimesh.Trimesh,
        face_ids: np.ndarray,
        *,
        avatar_curve,
        adapt_arg: dict,
        accessory_key: str,
        model_batch_size: int,
        query_batch_size: int,
        far_world: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Query UDF scores for a selected set of faces without remeshing.

        Combined direct-UDF mode first determines which adaptation item(s) can
        own each final combined face.  Only those faces are queried through a
        given item's exact seam-corrected mapping, avoiding an all-items x
        all-faces neural query.
        """
        face_ids = np.asarray(face_ids, dtype=np.int64).reshape(-1)
        if face_ids.size == 0:
            return (
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=bool),
            )

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        tri = vertices[faces[face_ids]]
        samples = np.stack(
            [
                tri.mean(axis=1),
                0.5 * (tri[:, 0] + tri[:, 1]),
                0.5 * (tri[:, 1] + tri[:, 2]),
                0.5 * (tri[:, 2] + tri[:, 0]),
            ],
            axis=1,
        )
        flat = samples.reshape(-1, 3)
        values = np.empty(flat.shape[0], dtype=np.float64)
        valid = np.zeros(flat.shape[0], dtype=bool)
        query_batch_size = max(1, int(query_batch_size))
        for start in range(0, flat.shape[0], query_batch_size):
            end = min(start + query_batch_size, flat.shape[0])
            value_chunk, valid_chunk = self._query_adapted_raw_udf(
                flat[start:end],
                avatar_curve=avatar_curve,
                adapt_arg=adapt_arg,
                accessory_key=accessory_key,
                batch_size=int(model_batch_size),
                far_world=float(far_world),
                return_valid=True,
            )
            values[start:end] = np.asarray(value_chunk, dtype=np.float64)
            valid[start:end] = np.asarray(valid_chunk, dtype=bool)

        values = values.reshape(face_ids.size, 4)
        valid = valid.reshape(face_ids.size, 4)
        valid_counts = valid.sum(axis=1)
        usable = valid[:, 0] & (valid_counts >= 2)
        masked = np.where(valid, values, np.nan)
        scores = np.full(face_ids.size, np.nan, dtype=np.float64)
        if np.any(usable):
            scores[usable] = np.nanmedian(masked[usable], axis=1)
        usable &= np.isfinite(scores)
        scores[~usable] = np.nan
        return scores, usable

    def _direct_metric_calibrate_owner_0073(
        self, mesh, *, face_scores, usable_faces, owner,
        model_batch_size, far_world, config,
    ):
        """Use the recovered 2026-10-18 gradient-based UDF metric calibration.

        Inputs are owned *final-mesh* faces; thus this restores the legacy
        mathematics, not the old intermediate surface sampling distribution.
        Refuse a saturated or uncalibratable owner rather than overcutting.
        """
        raw_seed = float(owner['seed_world'])
        raw_grow = float(owner['grow_world'])
        scores = np.asarray(face_scores, dtype=np.float64)
        usable = np.asarray(usable_faces, dtype=bool) & np.isfinite(scores)
        if not np.any(usable):
            return raw_seed, raw_grow, {'status': 'no_usable_faces'}
        band = float(config.get('udf_cut_direct_far_band_world', 0.002))
        seed, grow, saturation = self._absolute_hysteresis_with_saturation_guard(
            scores[usable], seed_world=raw_seed, grow_world=raw_grow,
            far_world=float(far_world), far_band_world=band,
            min_informative_fraction=float(config.get('udf_cut_direct_min_informative_fraction', .05)),
            min_informative_faces=int(config.get('udf_cut_direct_min_informative_faces', 128)),
        )
        if saturation['saturated']:
            return seed, grow, {'status': 'saturated', 'saturation': saturation}
        metric = self._estimate_udf_metric_calibration(
            mesh, face_scores=scores, usable_faces=usable,
            avatar_curve=owner['avatar_curve'],
            adapt_arg=owner['adapt_arg'],
            accessory_key=str(owner['accessory_key']),
            model_batch_size=int(model_batch_size), far_world=float(far_world),
            seed_world=raw_seed, grow_world=raw_grow,
            max_samples=int(config.get('udf_cut_metric_calibration_samples', 256)),
            min_samples=int(config.get('udf_cut_metric_calibration_min_samples', 32)),
            epsilon_edge_fraction=float(config.get('udf_cut_metric_calibration_epsilon_edges', .05)),
            far_band_world=band,
        )
        metric['saturation'] = saturation
        if metric['status'] == 'ok':
            return float(metric['proposed_seed_raw']), float(metric['proposed_grow_raw']), metric
        return raw_seed, raw_grow, metric

    @staticmethod
    def _normalize_owner_evidence(
        scores: np.ndarray,
        *,
        grow_world: float,
        seed_world: float,
    ) -> np.ndarray:
        """Map one owner's raw UDF score onto common grow=1 / seed=2 units.

        Different adaptations have very different UDF score scales.  The
        per-piece automatic search already calibrates a grow and seed threshold
        for each item.  This mapping preserves those thresholds while making
        evidence comparable across overlapping owners:

          raw == grow -> normalized == 1
          raw == seed -> normalized == 2

        A final face takes the minimum evidence across all relevant owners, so
        one legitimate owner is sufficient to support/keep the surface.
        """
        scores = np.asarray(scores, dtype=np.float64)
        grow = float(grow_world)
        seed = float(seed_world)
        eps = max(1.0e-12, 1.0e-9 * max(abs(grow), abs(seed), 1.0))
        out = np.full(scores.shape, np.nan, dtype=np.float64)
        finite = np.isfinite(scores)
        if not np.any(finite):
            return out

        x = scores[finite]
        if seed > grow + eps:
            out[finite] = 1.0 + (x - grow) / (seed - grow)
        else:
            # Equal seed/grow is a legitimate degenerate hysteresis choice
            # (several current pieces select P90/P90).  Keep the same binary
            # threshold semantics: below threshold is support, at/above is seed.
            scale = max(abs(grow), eps)
            out_x = x / scale
            out_x = np.where(x >= grow, 2.0 + (x - grow) / scale, out_x)
            out[finite] = out_x
        return out

    def _direct_udf_cut_combined_mesh(
        self,
        combined_mesh: trimesh.Trimesh,
        *,
        owners: Sequence[Dict[str, object]],
        config: dict,
        model_batch_size: int,
        query_batch_size: int,
        far_world: float,
        ownership_mode: str = "reference_points",
    ) -> Tuple[trimesh.Trimesh, trimesh.Trimesh, Dict[str, object], np.ndarray]:
        """Score and cut the *actual final combined SDF mesh* with UDFs.

        Ownership is inferred only to decide which learned adaptation mappings
        are relevant to a final face.  Removal evidence itself comes directly
        from those learned UDFs, not from proximity to previously removed/kept
        intermediate meshes.  In overlap regions, the minimum normalized UDF
        evidence is used: if any relevant owner supports the face, it is kept.
        """
        if not owners:
            raise ValueError("direct combined UDF cut requires at least one owner")

        from scipy.spatial import cKDTree

        faces = np.asarray(combined_mesh.faces, dtype=np.int64)
        centroids = np.asarray(combined_mesh.triangles_center, dtype=np.float64)
        n_faces = len(faces)
        edges = np.asarray(combined_mesh.edges_unique, dtype=np.int64)
        vertices = np.asarray(combined_mesh.vertices, dtype=np.float64)
        if len(edges) == 0:
            raise ValueError("combined mesh has no usable edges")
        edge_lengths = np.linalg.norm(
            vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1
        )
        edge_lengths = edge_lengths[np.isfinite(edge_lengths) & (edge_lengths > 1e-15)]
        if len(edge_lengths) == 0:
            raise ValueError("could not determine combined-mesh edge scale")
        edge_scale = float(np.median(edge_lengths))

        radius_edges = float(
            config.get("udf_cut_combined_direct_owner_radius_edges", 3.0)
        )
        fallback_edges = float(
            config.get("udf_cut_combined_direct_owner_fallback_radius_edges", 8.0)
        )
        radius_world = max(0.0, radius_edges) * edge_scale
        fallback_world = max(radius_world, max(0.0, fallback_edges) * edge_scale)

        # Historical combined mode uses individual surface reference points.
        # The final-root/leaf mode deliberately has NO individual meshes: the
        # root/leaf ownership manifest limits each mesh to its assigned UDFs.
        # A face belongs to an assigned UDF only when its direct query has
        # valid model support. Unknown evidence never triggers a cut.
        if ownership_mode not in {"reference_points", "udf_support", "curve_interval"}:
            raise ValueError(f"Unsupported UDF ownership mode: {ownership_mode}")
        owner_masks: List[np.ndarray] = []
        fallback = np.zeros(n_faces, dtype=bool)
        interval_summary = None
        if ownership_mode == "curve_interval":
            owner_masks, interval_summary = curve_interval_owner_masks(
                combined_mesh, owners,
                pad=float(config.get('udf_cut_direct_interval_pad_0069', 0.035)),
                samples=int(config.get('udf_cut_direct_curve_samples_0069', 1025)),
                preserve_overlaps=bool(config.get('udf_cut_reconcile_0079', False)),
            )
            owner_count = np.zeros(n_faces, dtype=np.int16)
            print('[udf cut owner intervals 0069]',
                  'assigned=', interval_summary['assigned_faces'],
                  'unassigned=', interval_summary['unassigned_faces'],
                  'overlap=', interval_summary['overlap_faces'],
                  'owner_faces=', interval_summary['owner_assigned'], flush=True)
        elif ownership_mode == "udf_support":
            owner_masks = [np.ones(n_faces, dtype=bool) for _ in owners]
            owner_count = np.zeros(n_faces, dtype=np.int16)
        else:
            best_distance = np.full(n_faces, np.inf, dtype=np.float64)
            best_owner = np.full(n_faces, -1, dtype=np.int64)
            for owner_index, owner in enumerate(owners):
                ref_points = np.asarray(owner["ownership_points"], dtype=np.float64)
                if len(ref_points) == 0:
                    distances = np.full(n_faces, np.inf, dtype=np.float64)
                else:
                    distances, _ = cKDTree(ref_points).query(centroids, k=1)
                    distances = np.asarray(distances, dtype=np.float64)
                owner_masks.append(distances <= radius_world)
                better = distances < best_distance
                best_distance[better] = distances[better]
                best_owner[better] = int(owner_index)

            owner_count = np.zeros(n_faces, dtype=np.int16)
            for mask in owner_masks:
                owner_count += np.asarray(mask, dtype=np.int16)

            # Preserve the original conservative fallback ownership semantics.
            unowned = owner_count == 0
            fallback = unowned & (best_owner >= 0) & (best_distance <= fallback_world)
            if np.any(fallback):
                for owner_index, mask in enumerate(owner_masks):
                    add = fallback & (best_owner == owner_index)
                    if np.any(add):
                        mask[add] = True
                        owner_count[add] += 1

        valid_owner_count = np.zeros(n_faces, dtype=np.int16)
        fused_evidence = np.full(n_faces, np.inf, dtype=np.float64)
        owner_reports: List[Dict[str, object]] = []
        # 0074 does not query the model a second time or change any cut
        # decisions. Capture per-owner face evidence before and after metric
        # calibration, so missing ownership != missing UDF support.
        reconcile_0079 = bool(config.get('udf_cut_reconcile_0079', False))
        # Owner intervals may overlap. Every relevant owner must be evaluated,
        # not just a single winner of the projection-priority ranking.
        vote_assigned_0079 = np.zeros(n_faces, dtype=np.int16) if reconcile_0079 else None
        vote_valid_0079 = np.zeros(n_faces, dtype=np.int16) if reconcile_0079 else None
        vote_remove_0079 = np.zeros(n_faces, dtype=np.int16) if reconcile_0079 else None
        vote_keep_0079 = np.zeros(n_faces, dtype=np.int16) if reconcile_0079 else None
        vote_seed_0079 = np.zeros(n_faces, dtype=bool) if reconcile_0079 else None
        vote_grow_0079 = np.zeros(n_faces, dtype=bool) if reconcile_0079 else None
        owner_vote_reports_0079 = []
        if reconcile_0079:
            adjacency_0079 = np.asarray(combined_mesh.face_adjacency, dtype=np.int64)
            areas_0079 = np.asarray(combined_mesh.area_faces, dtype=np.float64)
            boundary_0079 = self._existing_boundary_faces(combined_mesh)
            topology_0079 = self._prepare_search_topology(combined_mesh)
        diagnostic_0074 = bool(config.get('udf_cut_evidence_0074', False))
        assignment_count_0074 = np.zeros(n_faces, dtype=np.int16) if diagnostic_0074 else None
        raw_valid_count_0074 = np.zeros(n_faces, dtype=np.int16) if diagnostic_0074 else None
        effective_valid_count_0074 = np.zeros(n_faces, dtype=np.int16) if diagnostic_0074 else None
        owner_evidence_0074 = []

        for owner_index, (owner, owner_mask) in enumerate(zip(owners, owner_masks)):
            face_ids = np.flatnonzero(owner_mask)
            if reconcile_0079:
                vote_assigned_0079[face_ids] += 1
            if diagnostic_0074:
                assignment_count_0074[face_ids] += 1
            if face_ids.size == 0:
                owner_reports.append(
                    {
                        "item_index": int(owner["item_index"]),
                        "target_key": str(owner["target_key"]),
                        "accessory_key": str(owner["accessory_key"]),
                        "owned_faces": 0,
                        "usable_faces": 0,
                    }
                )
                continue

            scores, usable = self._query_face_scores_for_ids(
                combined_mesh,
                face_ids,
                avatar_curve=owner["avatar_curve"],
                adapt_arg=owner["adapt_arg"],
                accessory_key=str(owner["accessory_key"]),
                model_batch_size=model_batch_size,
                query_batch_size=query_batch_size,
                far_world=far_world,
            )
            if diagnostic_0074:
                raw_valid_0074 = np.asarray(usable, dtype=bool).copy()
                raw_valid_count_0074[face_ids[raw_valid_0074]] += 1
            # The learned UDF can saturate at the configured far-value
            # plateau even for localized points. If almost everything is a
            # plateau, do not interpret it as evidence to remove the mesh.
            # This is the direct-final analogue of the old informative-score
            # guard, without reintroducing intermediate-mesh calibration.
            if ownership_mode in {"udf_support", "curve_interval"}:
                far_band = float(config.get('udf_cut_direct_far_band_world', 0.002))
                min_fraction = float(config.get('udf_cut_direct_min_informative_fraction', 0.05))
                min_faces = int(config.get('udf_cut_direct_min_informative_faces', 128))
                if far_band < 0 or not (0 <= min_fraction <= 1) or min_faces < 0:
                    raise ValueError('Invalid direct UDF informativeness guard')
                valid_scores = np.asarray(scores[usable], dtype=np.float64)
                informative = int(np.count_nonzero(valid_scores < float(far_world) - far_band))
                required = max(min_faces, int(np.ceil(min_fraction * len(valid_scores))))
                if informative < required:
                    print('[udf cut final saturation]',
                          f"item={owner['item_index']}",
                          f'informative={informative}', f'required={required}',
                          'action=no_cut', flush=True)
                    usable = np.zeros_like(usable, dtype=bool)
            valid_ids = face_ids[usable]
            valid_owner_count[valid_ids] += 1
            if ownership_mode in {"udf_support", "curve_interval"}:
                owner_count[valid_ids] += 1
            # 0071: Apply the legacy P95 *formula* independently to each
            # adaptation's valid, informative final-mesh faces. The sample
            # population differs from legacy individual references, so this
            # remains an opt-in experiment, not numerical parity.
            seed_world = float(owner["seed_world"])
            grow_world = float(owner["grow_world"])
            calibration = None
            if bool(owner.get('calibrate_0071', False)):
                seed_world, grow_world, calibration = calibrate_p95_from_final_faces(
                    scores, usable, far_world=far_world,
                    percentile=float(config.get('udf_cut_direct_p95_percentile_0071', 95)),
                    seed_multiplier=float(config.get('udf_cut_direct_p95_seed_multiplier_0071', 1.10)),
                    grow_multiplier=float(config.get('udf_cut_direct_p95_grow_multiplier_0071', 0.65)),
                    far_band_world=float(config.get('udf_cut_direct_p95_far_band_0071', 0.002)),
                    min_calibration_fraction=float(config.get('udf_cut_direct_p95_min_fraction_0071', 0.05)),
                    min_calibration_faces=int(config.get('udf_cut_direct_p95_min_faces_0071', 128)),
                )
                print('[udf cut p95 0071]', f"item={owner['item_index']}",
                      f"informative={calibration['informative']}",
                      f"usable={calibration['usable']}",
                      f"saturated={calibration['saturated']}",
                      f'seed={seed_world}', f'grow={grow_world}', flush=True)
                if seed_world is None:
                    # No defensible threshold; abstain on this owner.
                    # This owner must not contribute plateau evidence.
                    # Undo counts for the accepted scores in this owner.
                    valid_owner_count[valid_ids] -= 1
                    if ownership_mode in {"udf_support", "curve_interval"}:
                        owner_count[valid_ids] -= 1
                    usable[:] = False
                    valid_ids = face_ids[usable]
            # 0073: Recover the *legacy absolute-hysteresis metric* calibration
            # for direct-final meshes.  The original algorithm estimates the
            # gradient of the warped UDF in world coordinates, then converts
            # world-space seed/grow tolerances into raw UDF thresholds.  Never
            # fit thresholds from a final mesh's P95 distribution.
            metric_report = None
            if bool(owner.get('metric_0073', False)):
                if owner.get('calibrate_0071', False):
                    raise ValueError('0073 metric and 0071 P95 cannot both be enabled')
                full_scores = np.full(n_faces, np.nan, dtype=np.float64)
                full_usable = np.zeros(n_faces, dtype=bool)
                full_scores[face_ids] = scores
                full_usable[face_ids] = usable
                seed_world, grow_world, metric_report = (
                    self._direct_metric_calibrate_owner_0073(
                        combined_mesh, face_scores=full_scores,
                        usable_faces=full_usable, owner=owner,
                        model_batch_size=model_batch_size,
                        far_world=far_world, config=config,
                    )
                )
                if metric_report['status'] != 'ok':
                    # A per-owner unsupported/saturated model must not
                    # generate a removal proposal for this part.  This is
                    # safer than reverting silently to raw .02/.01.
                    valid_owner_count[valid_ids] -= 1
                    if ownership_mode in {'udf_support', 'curve_interval'}:
                        owner_count[valid_ids] -= 1
                    usable[:] = False
                    valid_ids = face_ids[usable]
                print('[udf cut metric 0073]',
                      f"item={owner['item_index']}",
                      f"status={metric_report['status']}",
                      f"scale={metric_report.get('metric_scale')}",
                      f"samples={metric_report.get('valid_gradient_count', 0)}/"
                      f"{metric_report.get('sample_count', 0)}",
                      f'seed={seed_world:.8g}', f'grow={grow_world:.8g}',
                      flush=True)
            if reconcile_0079:
                # Apply original seed/grow connected-component selection to
                # EACH adapted UDF independently. Keep evidence is a veto in
                # overlap regions, while unknown never becomes a cut vote.
                owner_scores = np.full(n_faces, np.nan, dtype=np.float64)
                owner_usable = np.zeros(n_faces, dtype=bool)
                owner_scores[face_ids] = scores
                owner_usable[face_ids] = usable
                if not np.isfinite(seed_world) or not np.isfinite(grow_world):
                    raise ValueError(f'Non-finite UDF threshold for {owner["item_index"]}')
                (
                    owner_seed, owner_grow, owner_decisions, owner_proposed,
                    _owner_kept_stats, _owner_removed_stats,
                ) = self._evaluate_cut_candidate_fast(
                    combined_mesh, face_scores=owner_scores, usable_faces=owner_usable,
                    seed_world=float(seed_world), grow_world=float(grow_world),
                    min_faces=int(config.get('udf_cut_combined_direct_min_faces', 8)),
                    min_seed_faces=int(config.get('udf_cut_combined_direct_min_seed_faces', 2)),
                    min_seed_fraction=float(config.get('udf_cut_combined_direct_min_seed_fraction', .10)),
                    min_area_world2=float(config.get('udf_cut_combined_direct_min_area_world2', 0.0)),
                    preserve_existing_boundaries=bool(config.get('udf_cut_combined_direct_preserve_existing_boundaries', True)),
                    reference_tree=None, reference_max_distance_world=None,
                    adjacency=adjacency_0079, face_areas=areas_0079,
                    existing_boundary_faces=boundary_0079, centroids=centroids,
                    topology=topology_0079,
                )
                vote_valid_0079[owner_usable] += 1
                vote_remove_0079[owner_proposed] += 1
                vote_keep_0079[owner_usable & ~owner_proposed] += 1
                vote_seed_0079 |= owner_seed
                vote_grow_0079 |= owner_grow
                owner_vote_reports_0079.append({
                    'item_index': int(owner['item_index']),
                    'assigned': int(face_ids.size),
                    'valid': int(np.sum(owner_usable)),
                    'proposed_removed': int(np.sum(owner_proposed)),
                    'seed': int(np.sum(owner_seed)),
                    'grow': int(np.sum(owner_grow)),
                    'components_accepted': int(sum(x.accepted for x in owner_decisions)),
                    'components_rejected': int(sum(not x.accepted for x in owner_decisions)),
                    'seed_world': float(seed_world), 'grow_world': float(grow_world),
                })
            if diagnostic_0074:
                effective_valid_count_0074[face_ids[usable]] += 1
                owner_evidence_0074.append({
                    'item_index': int(owner['item_index']),
                    'face_ids': face_ids.copy(),
                    'raw_scores': np.asarray(scores, dtype=np.float64).copy(),
                    'raw_valid': raw_valid_0074,
                    'effective_valid': np.asarray(usable, dtype=bool).copy(),
                    'seed_world': float(seed_world),
                    'grow_world': float(grow_world),
                    'metric_status': (
                        metric_report.get('status') if metric_report is not None else None
                    ),
                })
            evidence = self._normalize_owner_evidence(
                scores[usable],
                grow_world=float(grow_world) if grow_world is not None else 0.01,
                seed_world=float(seed_world) if seed_world is not None else 0.02,
            )
            fused_evidence[valid_ids] = np.minimum(
                fused_evidence[valid_ids], evidence
            )
            owner_reports.append(
                {
                    "item_index": int(owner["item_index"]),
                    "target_key": str(owner["target_key"]),
                    "accessory_key": str(owner["accessory_key"]),
                    "owned_faces": int(face_ids.size),
                    "usable_faces": int(np.sum(usable)),
                    "seed_world": seed_world,
                    "grow_world": grow_world,
                    "calibration_0071": calibration,
                    "metric_calibration_0073": metric_report,
                }
            )
            print(
                "[udf cut combined direct owner]",
                f"item={int(owner['item_index'])}",
                f"owned={face_ids.size}",
                f"usable={int(np.sum(usable))}",
                f"seed={seed_world}",
                f"grow={grow_world}",
            )

        # Conservative validity: all geometrically relevant owners must have
        # produced a valid score. Unknown owner evidence can never cause a cut.
        usable = (owner_count > 0) & (valid_owner_count == owner_count)
        usable &= np.isfinite(fused_evidence)
        fused_evidence[~usable] = np.nan

        adjacency = np.asarray(combined_mesh.face_adjacency, dtype=np.int64)
        face_areas = np.asarray(combined_mesh.area_faces, dtype=np.float64)
        existing_boundary_faces = self._existing_boundary_faces(combined_mesh)
        topology = self._prepare_search_topology(combined_mesh)
        input_stats = self._topology_stats(combined_mesh)
        (
            seed_mask,
            grow_mask,
            decisions,
            remove_mask,
            kept_stats,
            removed_stats,
        ) = self._evaluate_cut_candidate_fast(
            combined_mesh,
            face_scores=fused_evidence,
            usable_faces=usable,
            seed_world=2.0,
            grow_world=1.0,
            min_faces=int(config.get("udf_cut_combined_direct_min_faces", 8)),
            min_seed_faces=int(
                config.get("udf_cut_combined_direct_min_seed_faces", 2)
            ),
            min_seed_fraction=float(
                config.get("udf_cut_combined_direct_min_seed_fraction", 0.05)
            ),
            min_area_world2=float(
                config.get("udf_cut_combined_direct_min_area_world2", 0.0)
            ),
            preserve_existing_boundaries=bool(
                config.get("udf_cut_combined_direct_preserve_existing_boundaries", True)
            ),
            reference_tree=None,
            reference_max_distance_world=None,
            adjacency=adjacency,
            face_areas=face_areas,
            existing_boundary_faces=existing_boundary_faces,
            centroids=centroids,
            topology=topology,
        )

        reconcile_report_0079 = None
        if reconcile_0079:
            # The historical normalized-minimum-score fused component mask is
            # diagnostic only in this mode. It is replaced by per-owner
            # connected-component proposals and explicit keep/unknown vetoes.
            remove_mask, vote_classes = vote_agreement(
                vote_assigned_0079, vote_valid_0079,
                vote_remove_0079, vote_keep_0079,
            )
            seed_mask = vote_seed_0079
            grow_mask = vote_grow_0079
            kept_stats, removed_stats = self._topology_stats_from_remove_mask(
                topology, remove_mask)
            reconcile_report_0079 = {
                'mode': 'per_owner_component_agreement',
                'classes': {name: int(np.count_nonzero(mask))
                            for name, mask in vote_classes.items()},
                'owners': owner_vote_reports_0079,
                'proposed_faces': int(remove_mask.sum()),
                'unknown_policy': 'preserve',
            }
            print('[udf cut reconcile 0079]',
                  f"agreed={reconcile_report_0079['proposed_faces']}",
                  'keep_conflict=', reconcile_report_0079['classes']['keep_conflict'],
                  'missing_evidence=', reconcile_report_0079['classes']['missing_evidence'],
                  'unassigned=', reconcile_report_0079['classes']['unassigned'], flush=True)
        cap_guard_report = None
        cap_preselection = remove_mask.copy()
        if bool(config.get('_udf_cut_cap_guard_active_0071', False)):
            if ownership_mode != 'curve_interval':
                raise ValueError('0071 cap guard requires curve_interval ownership')
            source_ends = [float(o['adapt_arg'][k]) for o in owners for k in ('src_0', 'src_1')]
            in_endpoint, axial, cap_geometry = endcap_face_evidence(
                combined_mesh, owners[0]['avatar_curve'],
                source_bounds=(min(source_ends), max(source_ends)),
                endpoint_band=float(config.get('udf_cut_direct_endpoint_band_0071', 0.07)),
                min_normal_dot=float(config.get('udf_cut_direct_axial_dot_0071', 0.70)),
                curve_samples=int(config.get('udf_cut_direct_curve_samples_0069', 1025)),
                end=str(config.get('udf_cut_direct_cap_end_0071', 'low')),
            )
            remove_mask, component_reasons = filter_cap_components(
                combined_mesh, remove_mask, grow_mask, decisions,
                adjacency=adjacency, in_endpoint=in_endpoint, axial=axial,
                component_func=self._face_components_fast,
                min_end_fraction=float(config.get('udf_cut_direct_cap_min_end_fraction_0071', 0.80)),
                min_axial_fraction=float(config.get('udf_cut_direct_cap_min_axial_fraction_0071', 0.60)),
                min_cap_faces=int(config.get('udf_cut_direct_cap_min_faces_0071', 12)),
            )
            kept_stats, removed_stats = self._topology_stats_from_remove_mask(topology, remove_mask)
            cap_guard_report = {'geometry': cap_geometry, 'components': component_reasons,
                                'accepted_faces': int(remove_mask.sum()),
                                'blocked_faces': int(np.count_nonzero(cap_preselection & ~remove_mask))}
            print('[udf cut cap guard 0071]',
                  f"kept_components={sum(d['action'] == 'keep_cut' for d in component_reasons)}",
                  f"rejected_components={sum(d['action'] == 'reject' for d in component_reasons)}",
                  f"removed_faces={int(remove_mask.sum())}", flush=True)

        # Capture the pre-topology proposal separately: topology safeguards
        # can reject a valid UDF candidate even if no geometric cap guard runs.
        pre_topology_mask_0074 = remove_mask.copy() if diagnostic_0074 else None
        topology_pruned = 0
        if bool(config.get("udf_cut_combined_direct_preserve_components", True)):
            max_components = int(input_stats["components"])
            max_nonmanifold = int(input_stats["nonmanifold_edges"])
            if (
                int(kept_stats["components"]) > max_components
                or int(kept_stats["nonmanifold_edges"]) > max_nonmanifold
            ):
                if reconcile_0079:
                    # In reconciled mode, accepted components belong to
                    # different owners and cannot be indexed via legacy
                    # fused-score component decisions. Keep no cut rather
                    # than accidentally index the wrong component.
                    topology_pruned = int(np.count_nonzero(remove_mask))
                    remove_mask[:] = False
                    kept_stats, removed_stats = self._topology_stats_from_remove_mask(topology, remove_mask)
                else:
                    components, _labels = self._face_components_fast(grow_mask, adjacency)
                    accepted_ids = [
                        i for i, decision in enumerate(decisions) if decision.accepted
                    ]
                    accepted_ids.sort(
                        key=lambda i: decisions[i].score_median, reverse=True
                    )
                    safe_remove = np.zeros(n_faces, dtype=bool)
                    for component_id in accepted_ids:
                        trial = safe_remove.copy()
                        trial[components[component_id]] = True
                        trial_kept, _trial_removed = self._topology_stats_from_remove_mask(
                            topology, trial
                        )
                        if (
                            int(trial_kept["components"]) <= max_components
                            and int(trial_kept["nonmanifold_edges"]) <= max_nonmanifold
                        ):
                            safe_remove = trial
                        else:
                            topology_pruned += 1
                    remove_mask = safe_remove
                    kept_stats, removed_stats = self._topology_stats_from_remove_mask(
                        topology, remove_mask
                    )

        kept = self._mesh_from_face_mask(combined_mesh, ~remove_mask)
        removed = self._mesh_from_face_mask(combined_mesh, remove_mask)
        owner_hist = np.bincount(owner_count.astype(np.int64), minlength=2)
        report = {
            "mode": "direct_udf",
            "ownership_mode": ownership_mode,
            "curve_interval_0069": interval_summary,
            "cap_guard_0071": cap_guard_report,
            "reconcile_0079": reconcile_report_0079,
            "median_edge_length": edge_scale,
            "owner_radius_edges": radius_edges,
            "owner_radius_world": radius_world,
            "owner_fallback_radius_edges": fallback_edges,
            "owner_fallback_radius_world": fallback_world,
            "faces": n_faces,
            "owned_faces": int(np.sum(owner_count > 0)),
            "fallback_owned_faces": int(np.sum(fallback)),
            "unowned_faces": int(np.sum(owner_count == 0)),
            "all_owner_queries_valid_faces": int(np.sum(usable)),
            "seed_faces": int(np.sum(seed_mask)),
            "grow_faces": int(np.sum(grow_mask)),
            "removed_faces": int(np.sum(remove_mask)),
            "owner_count_histogram": {
                str(i): int(v) for i, v in enumerate(owner_hist) if int(v)
            },
            "topology_pruned_components": int(topology_pruned),
            "before": input_stats,
            "after_raw": kept_stats,
            "removed": removed_stats,
            "owners": owner_reports,
            "components": [decision.as_dict() for decision in decisions],
        }
        if reconcile_0079:
            report['_votes_payload_0079'] = {
                'assigned': vote_assigned_0079, 'valid': vote_valid_0079,
                'remove_votes': vote_remove_0079, 'keep_votes': vote_keep_0079,
                'pre_topology': cap_preselection,
                'final_removed': remove_mask,
                'classes': vote_classes,
            }
        if diagnostic_0074:
            # Private arrays are popped and serialized by the caller; never
            # include NumPy arrays in JSON part reports.
            report['_evidence_payload_0074'] = {
                'assignment_count': assignment_count_0074,
                'raw_valid_count': raw_valid_count_0074,
                'effective_valid_count': effective_valid_count_0074,
                'fused': fused_evidence.copy(),
                'remove_mask': remove_mask.copy(),
                'pre_topology_mask': pre_topology_mask_0074,
                'owners': owner_evidence_0074,
            }
        if bool(config.get('udf_cut_direct_export_blocked_0071', False)) and cap_guard_report is not None:
            # Caller removes this private, non-JSON payload before reporting.
            report['_blocked_mask_0071'] = cap_preselection & ~remove_mask
        return kept, removed, report, fused_evidence

    def _query_vertex_values(
        self,
        mesh: trimesh.Trimesh,
        *,
        avatar_curve,
        adapt_arg: dict,
        accessory_key: str,
        model_batch_size: int,
        query_batch_size: int,
        far_world: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the adapted UDF once at every MC vertex."""
        points = np.asarray(mesh.vertices, dtype=np.float64)
        values = np.empty(len(points), dtype=np.float64)
        valid = np.zeros(len(points), dtype=bool)

        query_batch_size = max(1, int(query_batch_size))
        for start in range(0, len(points), query_batch_size):
            end = min(start + query_batch_size, len(points))
            value_chunk, valid_chunk = self._query_adapted_raw_udf(
                points[start:end],
                avatar_curve=avatar_curve,
                adapt_arg=adapt_arg,
                accessory_key=accessory_key,
                batch_size=int(model_batch_size),
                far_world=float(far_world),
                return_valid=True,
            )
            values[start:end] = np.asarray(value_chunk, dtype=np.float64)
            valid[start:end] = np.asarray(valid_chunk, dtype=bool)

        valid &= np.isfinite(values)
        values[~valid] = np.nan
        return values, valid

    def _cut_mesh(
        self,
        mesh: trimesh.Trimesh,
        *,
        face_scores: np.ndarray,
        usable_faces: np.ndarray,
        seed_world: float,
        grow_world: float,
        min_faces: int,
        min_seed_faces: int,
        min_seed_fraction: float,
        min_area_world2: float,
        preserve_existing_boundaries: bool,
        reference_points: Optional[np.ndarray],
        reference_max_distance_world: Optional[float],
    ) -> Tuple[
        trimesh.Trimesh,
        trimesh.Trimesh,
        np.ndarray,
        np.ndarray,
        List[_ComponentDecision],
        np.ndarray,
    ]:
        if grow_world > seed_world:
            raise ValueError(
                f"udf_cut_grow_world ({grow_world}) must be <= "
                f"udf_cut_seed_world ({seed_world})."
            )

        scores = np.asarray(face_scores, dtype=np.float64).reshape(-1)
        usable = np.asarray(usable_faces, dtype=bool).reshape(-1)
        seed_mask = usable & (scores >= float(seed_world))
        grow_mask = usable & (scores >= float(grow_world))

        adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
        components = self._face_components(grow_mask, adjacency)
        face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
        existing_boundary_faces = self._existing_boundary_faces(mesh)
        centroids = np.asarray(mesh.triangles_center, dtype=np.float64)

        reference_tree = None
        if reference_points is not None and len(reference_points):
            try:
                from scipy.spatial import cKDTree

                reference_tree = cKDTree(np.asarray(reference_points, dtype=np.float64))
            except Exception as exc:
                print("[udf cut] reference KD-tree unavailable:", exc)

        remove_mask = np.zeros(len(mesh.faces), dtype=bool)
        decisions: List[_ComponentDecision] = []

        for component_id, face_ids in enumerate(components):
            seed_count = int(np.sum(seed_mask[face_ids]))
            face_count = int(len(face_ids))
            seed_fraction = float(seed_count / max(face_count, 1))
            area = float(np.sum(face_areas[face_ids]))
            comp_scores = scores[face_ids]
            ring = self._component_ring(face_ids, adjacency, len(mesh.faces))
            ring_valid = ring[np.isfinite(scores[ring])] if len(ring) else ring
            ring_median = (
                float(np.median(scores[ring_valid])) if len(ring_valid) else None
            )
            touches_boundary = bool(np.any(existing_boundary_faces[face_ids]))

            reference_distance = None
            if reference_tree is not None:
                # The component boundary is the useful comparison target.  If
                # the ring is empty, fall back to the component centroids.
                probe_faces = ring if len(ring) else face_ids
                distances, _ = reference_tree.query(centroids[probe_faces], k=1)
                reference_distance = float(np.min(np.asarray(distances)))

            accepted = True
            reason = "accepted"
            if face_count < int(min_faces):
                accepted, reason = False, "too_few_faces"
            elif seed_count < int(min_seed_faces):
                accepted, reason = False, "too_few_seed_faces"
            elif seed_fraction < float(min_seed_fraction):
                accepted, reason = False, "seed_fraction_too_low"
            elif area < float(min_area_world2):
                accepted, reason = False, "area_too_small"
            elif preserve_existing_boundaries and touches_boundary:
                accepted, reason = False, "touches_existing_boundary"
            elif (
                reference_tree is not None
                and reference_max_distance_world is not None
                and reference_distance is not None
                and reference_distance > float(reference_max_distance_world)
            ):
                accepted, reason = False, "far_from_reference_boundary"

            if accepted:
                remove_mask[face_ids] = True

            decisions.append(
                _ComponentDecision(
                    component_id=component_id,
                    face_count=face_count,
                    seed_count=seed_count,
                    seed_fraction=seed_fraction,
                    area=area,
                    score_min=float(np.min(comp_scores)),
                    score_median=float(np.median(comp_scores)),
                    score_max=float(np.max(comp_scores)),
                    ring_face_count=int(len(ring)),
                    ring_score_median=ring_median,
                    touches_existing_boundary=touches_boundary,
                    reference_distance=reference_distance,
                    accepted=accepted,
                    reason=reason,
                )
            )

        removed = self._mesh_from_face_mask(mesh, remove_mask)
        kept = self._mesh_from_face_mask(mesh, ~remove_mask)
        return kept, removed, seed_mask, grow_mask, decisions, remove_mask

    @staticmethod
    def _boundary_cleanup_kwargs(config: dict) -> Dict[str, object]:
        return {
            "fill_small_holes": bool(config.get("udf_cut_fill_small_holes", True)),
            "fill_max_edges": int(config.get("udf_cut_fill_hole_max_edges", 24)),
            "fill_max_perimeter_world": float(
                config.get("udf_cut_fill_hole_max_perimeter_world", 0.08)
            ),
            "fill_max_span_world": float(
                config.get("udf_cut_fill_hole_max_span_world", 0.04)
            ),
            "strip_rebuild_enabled": bool(
                config.get("udf_cut_boundary_strip_rebuild", False)
            ),
            "strip_rebuild_min_edges": int(
                config.get("udf_cut_boundary_strip_min_edges", 100)
            ),
            "strip_rebuild_min_perimeter_world": float(
                config.get("udf_cut_boundary_strip_min_perimeter_world", 0.15)
            ),
            "strip_rebuild_max_loops": int(
                config.get("udf_cut_boundary_strip_max_loops", 8)
            ),
            "strip_rebuild_min_rings": int(
                config.get("udf_cut_boundary_strip_min_rings", 2)
            ),
            "strip_rebuild_max_rings": int(
                config.get("udf_cut_boundary_strip_max_rings", 6)
            ),
            "strip_rebuild_spline_smoothing_fraction": float(
                config.get(
                    "udf_cut_boundary_strip_spline_smoothing_fraction", 0.35
                )
            ),
            "strip_rebuild_target_edge_scale": float(
                config.get("udf_cut_boundary_strip_target_edge_scale", 1.0)
            ),
            "strip_rebuild_max_spline_displacement_fraction": float(
                config.get(
                    "udf_cut_boundary_strip_max_spline_displacement_fraction",
                    1.5,
                )
            ),
            "strip_rebuild_min_area_world2": float(
                config.get("udf_cut_boundary_strip_min_area_world2", 1e-14)
            ),
            "spline_enabled": bool(config.get("udf_cut_boundary_spline", False)),
            "spline_smoothing_fraction": float(
                config.get("udf_cut_boundary_spline_smoothing_fraction", 0.35)
            ),
            "spline_blend": float(
                config.get("udf_cut_boundary_spline_blend", 1.0)
            ),
            "spline_min_edges": int(
                config.get("udf_cut_boundary_spline_min_edges", 20)
            ),
            "spline_max_total_fraction": float(
                config.get("udf_cut_boundary_spline_max_total_fraction", 1.0)
            ),
            "spline_min_area_ratio": float(
                config.get("udf_cut_boundary_spline_min_area_ratio", 0.10)
            ),
            "spline_min_normal_dot": float(
                config.get("udf_cut_boundary_spline_min_normal_dot", 0.0)
            ),
            "spline_min_backtrack_scale": float(
                config.get("udf_cut_boundary_spline_min_backtrack_scale", 0.0625)
            ),
            "smooth_iterations": int(
                config.get("udf_cut_boundary_smooth_iterations", 8)
            ),
            "smooth_lambda": float(
                config.get("udf_cut_boundary_smooth_lambda", 0.45)
            ),
            "smooth_mu": float(config.get("udf_cut_boundary_smooth_mu", -0.47)),
            "smooth_min_edges": int(
                config.get("udf_cut_boundary_smooth_min_edges", 12)
            ),
            "smooth_max_step_fraction": float(
                config.get("udf_cut_boundary_max_step_fraction", 0.25)
            ),
            "smooth_max_total_fraction": float(
                config.get("udf_cut_boundary_max_total_fraction", 0.75)
            ),
        }

    def _cut_final_root_leaf_parts(
        self, *, adaptation_items, extraction_config, root_path,
        output_folder, target_curves, seam_plan, apply_seam_warp,
        rig_parts_plan, rig_parts_spec, model_batch_size, query_batch_size,
        far_world,
    ):
        """Direct UDF scoring on the 8 final root/leaf meshes, no item MC.

        This opt-in mode uses explicit world-space thresholds. Automatic
        threshold search calibrated on intermediate meshes is not equivalent;
        it is rejected rather than silently altering the cutting criterion.
        """
        auto = extraction_config.get('udf_cut_auto_thresholds', {})
        if isinstance(auto, dict) and auto.get('enabled', False):
            raise ValueError(
                'udf_cut_direct_root_leaves requires '
                'udf_cut_auto_thresholds.enabled: false; individual-mesh '
                'automatic threshold calibration is unavailable in direct mode'
            )
        base_seed = float(extraction_config.get('udf_cut_seed_world', 0.02))
        base_grow = float(extraction_config.get('udf_cut_grow_world', 0.01))
        if not (0 <= base_grow <= base_seed):
            raise ValueError('Explicit UDF cut thresholds require 0 <= grow <= seed')
        source_dir, part_meshes = load_final_root_leaf_meshes(
            plan=rig_parts_plan, mc_parts_dir=rig_parts_spec,
            root_path=root_path, require_manifest=True,
        )
        owners_by_part = {part: [] for part in rig_parts_plan.part_names}
        for item_index, item in enumerate(adaptation_items):
            if str(item.get('mode', 'direct')) != 'direct':
                raise ValueError('Direct final root/leaf UDF cutting requires mode=direct')
            target_key = item['target_key']
            accessory_key = item['accessory_key']
            adapt_arg = {
                'mode': 'direct',
                'avatar_curve_handle': target_curves[target_key],
                'accessory_curve_handle': self.curve_from_key(accessory_key),
                'device': self.device,
                'infer_scale': 2.0,
                'avatar_curve_idx': self.feat_dict[target_key],
                'accessory_curve_idx': self.feat_dict[accessory_key],
            }
            adapt_arg.update(item)
            adapt_arg['sdf_localize_after_gate'] = bool(
                extraction_config.get('udf_sdf_localize_after_gate', False)
            )
            if apply_seam_warp and item_index in seam_plan:
                adapt_arg['_seam_corrections'] = seam_plan[item_index]
            shared_snug_spec = configure_query(adapt_arg, item)
            if shared_snug_spec:
                shared_path = resolve_shared_snug_field_path(
                    str(shared_snug_spec), root_path=root_path,
                    output_folder=output_folder, item_index=item_index,
                    mode='direct', target_key=target_key,
                    accessory_key=accessory_key,
                )
                adapt_arg['avatar_snug_scale_field'] = load_shared_snug_field(shared_path)
            if (adapt_arg.get('auto_avatar_snug_field', False)
                    and not shared_snug_spec):
                print('[udf cut final warning] automatic snug field unavailable; '
                      f'item={item_index}', flush=True)
            adapt_arg['auto_avatar_snug_field'] = False
            adapt_arg['adapt_debug_counts'] = False
            adapt_arg['debug_interval_projection'] = False
            config = self._extraction_config_for_item(extraction_config, item)
            grow = float(config.get('udf_cut_grow_world', base_grow))
            seed = float(config.get('udf_cut_seed_world', base_seed))
            if not (0 <= grow <= seed):
                raise ValueError(f'Invalid UDF thresholds for adaptation {item_index}')
            item_auto = config.get('udf_cut_auto_thresholds', False)
            if isinstance(item_auto, dict) and item_auto.get('enabled', False):
                raise ValueError(f'Automatic UDF thresholds unavailable in direct mode for item {item_index}')
            if item_auto is True:
                raise ValueError(f'Automatic UDF thresholds unavailable in direct mode for item {item_index}')
            part = rig_parts_plan.item_to_part[item_index]
            owners_by_part[part].append({
                'item_index': item_index,
                'target_key': target_key,
                'accessory_key': accessory_key,
                'avatar_curve': target_curves[target_key],
                'adapt_arg': adapt_arg,
                'seed_world': seed,
                'grow_world': grow,
            })

        # 0070: Explicitly authorize direct-final cutting per part. Without
        # the option, the 0069 behavior is unchanged. This safety control is
        # intentionally not an automatic classification of which cuts are right.
        allowed_raw = extraction_config.get('udf_cut_direct_allowed_parts_0070')
        allowed_parts = None
        if allowed_raw is not None:
            if not isinstance(allowed_raw, list) or not allowed_raw or any(
                not isinstance(part, str) or not part.strip() for part in allowed_raw
            ):
                raise ValueError('udf_cut_direct_allowed_parts_0070 must be a non-empty list of part names')
            allowed_parts = set(allowed_raw)
            unknown = allowed_parts - set(rig_parts_plan.part_names)
            if unknown:
                raise ValueError(f'Unknown 0070 direct UDF cut parts: {sorted(unknown)}')
        calibrate_parts = set(extraction_config.get('udf_cut_direct_calibrate_parts_0071', []))
        guard_parts = set(extraction_config.get('udf_cut_direct_cap_guard_parts_0071', []))
        for name, selected in [('calibrate', calibrate_parts), ('cap_guard', guard_parts)]:
            unknown = selected - set(rig_parts_plan.part_names)
            if unknown:
                raise ValueError(f'0071 {name} unknown part(s): {sorted(unknown)}')
        # No per-item YAML changes: the SDF/UDF ownership fingerprint remains
        # identical.  All settings are top-level and opt-in.
        metric_parts = set(extraction_config.get('udf_cut_direct_metric_parts_0073', []))
        dry_parts = set(extraction_config.get('udf_cut_direct_dry_run_parts_0073', []))
        for label, selected in [('metric', metric_parts), ('dry_run', dry_parts)]:
            unknown = selected - set(rig_parts_plan.part_names)
            if unknown:
                raise ValueError(f'0073 {label} unknown part(s): {sorted(unknown)}')
        if bool(extraction_config.get('udf_cut_curve_local_preview_0081', False)):
            if not bool(extraction_config.get('udf_cut_reconcile_0079', False)):
                raise ValueError('0081 preview requires per-owner reconciliation 0079')
            if not bool(extraction_config.get('udf_cut_evidence_0074', False)):
                raise ValueError('0081 preview requires face evidence 0074')
            if set(rig_parts_plan.part_names) - dry_parts:
                raise ValueError('0081 is non-destructive: all parts must be in 0073 dry-run list')
        if bool(extraction_config.get('udf_cut_reconcile_0079', False)):
            not_dry = set(rig_parts_plan.part_names) - dry_parts
            if not_dry and not bool(extraction_config.get('udf_cut_reconcile_allow_apply_0079', False)):
                raise ValueError('0079 trial requires dry-run for every part; '
                                 'explicitly enable udf_cut_reconcile_allow_apply_0079 '
                                 'only after reviewing the eight preview meshes')
        if metric_parts & calibrate_parts:
            raise ValueError('0073 gradient metric and 0071 P95 overlap')
        if metric_parts & guard_parts:
            raise ValueError('0073 metric trial must disable experimental 0071 cap guards')
        debug_removed = bool(extraction_config.get('udf_cut_direct_export_removed_0070', False))
        result = {}
        part_reports = {}
        cleanup = bool(extraction_config.get('udf_cut_cleanup_boundary', False))
        for part in rig_parts_plan.part_names:
            mesh = part_meshes[part]
            owners = owners_by_part[part]
            if not owners:
                raise ValueError(f'Root/leaf part has no UDF owner: {part}')
            if allowed_parts is not None and part not in allowed_parts:
                # A direct-final cut is not geometrically verified for this
                # part. Keep its exact input geometry rather than opening an
                # unapproved hole. A future pass can explicitly enable it.
                result[part] = mesh
                part_reports[part] = {
                    'input': str(source_dir / f'{part}.ply'),
                    'adaptation_indices': [o['item_index'] for o in owners],
                    'faces_before': int(len(mesh.faces)),
                    'faces_removed': 0,
                    'faces_after': int(len(mesh.faces)),
                    'direct_udf': None,
                    'cleanup': None,
                    'status': 'preserved_not_authorized_0070',
                }
                print('[udf cut safety 0070]', 'part=', part,
                      'action=preserve_uncut', 'faces=', len(mesh.faces), flush=True)
                continue
            # Per-part 0071 settings must not be inserted into adaptation
            # items: SDF fingerprints must remain byte-for-byte compatible.
            for owner in owners:
                owner['calibrate_0071'] = part in calibrate_parts
                owner['metric_0073'] = part in metric_parts
            part_config = dict(extraction_config)
            part_config['_udf_cut_cap_guard_active_0071'] = part in guard_parts
            if bool(extraction_config.get('udf_cut_reconcile_0079', False)):
                if part in guard_parts:
                    raise ValueError('0079 cannot combine with 0071 cap guard')
                part_config['udf_cut_final_owner_mode_0069'] = 'curve_interval'

            kept, removed, scoring, _evidence = self._direct_udf_cut_combined_mesh(
                mesh, owners=owners, config=part_config,
                model_batch_size=model_batch_size,
                query_batch_size=query_batch_size, far_world=far_world,
                ownership_mode=(
                    'curve_interval'
                    if str(extraction_config.get('udf_cut_final_owner_mode_0069', 'udf_support'))
                        == 'curve_interval'
                    else 'udf_support'
                ),
            )
            votes_payload_0079 = scoring.pop('_votes_payload_0079', None)
            if votes_payload_0079 is not None:
                vote_dir = Path(output_folder) / 'udf_cut_reconcile_0079' / part
                vote_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    vote_dir / 'votes.npz',
                    **{k: v for k, v in votes_payload_0079.items() if k != 'classes'},
                    **{'class_' + k: v for k, v in votes_payload_0079['classes'].items()},
                )
                for label in ('pre_topology', 'final_removed'):
                    selected = votes_payload_0079[label]
                    if np.any(selected):
                        self._mesh_from_face_mask(mesh, selected).export(vote_dir / f'{label}.ply')
                scoring['reconcile_0079']['evidence_dir'] = str(vote_dir)
            evidence_payload_0074 = scoring.pop('_evidence_payload_0074', None)
            if evidence_payload_0074 is not None:
                summary_0074 = export_evidence(
                    mesh, part=part, output_folder=output_folder,
                    payload=evidence_payload_0074,
                    regions=[r for r in extraction_config.get('udf_cut_regions_0074', [])
                             if r.get('part', 'body') == part],
                )
                scoring['evidence_0074'] = {
                    'all': summary_0074['all'],
                    'owners': summary_0074['owners'],
                    'regions': summary_0074['regions'],
                    'output': summary_0074['exports']['json'],
                }
                print('[udf cut evidence 0074]',
                      f'part={part}',
                      f"unassigned={summary_0074['all']['classes']['not_assigned']}",
                      f"no_raw={summary_0074['all']['classes']['assigned_no_raw_udf']}",
                      f"abstained={summary_0074['all']['classes']['raw_valid_abstained']}",
                      f"seed_not_removed={summary_0074['all']['classes']['seed_not_removed']}",
                      f"removed={summary_0074['all']['classes']['removed']}",
                      flush=True)
            # 0081: the successful four-class 0080 expansion, now restricted
            # by mesh-edge connectivity and *curve arclength* continuity.
            # Do not replace the eight authoritative SDF meshes. Save a
            # counterfactual cut/cleanup preview for geometry inspection.
            if bool(extraction_config.get('udf_cut_curve_local_preview_0081', False)):
                if votes_payload_0079 is None or evidence_payload_0074 is None:
                    raise RuntimeError('0081 requires matching 0079 votes and 0074 evidence')
                category = classify_face_evidence(
                    assignments=evidence_payload_0074['assignment_count'],
                    raw_valid=evidence_payload_0074['raw_valid_count'],
                    effective_valid=evidence_payload_0074['effective_valid_count'],
                    fused=evidence_payload_0074['fused'],
                    remove_mask=evidence_payload_0074['remove_mask'],
                )
                seeds = np.asarray(votes_payload_0079['classes']['agreed_remove'], dtype=bool)
                candidate = np.isin(category, (0, 1, 6, 7))
                # Real, opposing valid keep votes remain a veto. We do not
                # redefine an explicit conflict as an unsupported closure.
                candidate &= ~np.asarray(votes_payload_0079['classes']['keep_conflict'], dtype=bool)
                settings = LocalExpansionSettings(
                    max_curve_fraction=float(extraction_config.get(
                        'udf_cut_curve_local_band_0081', 0.11)),
                    max_neighbor_curve_jump=float(extraction_config.get(
                        'udf_cut_curve_local_step_0081', 0.07)),
                    max_surface_walk_fraction=float(extraction_config.get(
                        'udf_cut_curve_local_surface_walk_0081', 0.40)),
                    min_seed_component_faces=int(extraction_config.get(
                        'udf_cut_curve_local_min_seed_faces_0081', 8)),
                )
                arclength, total_length = project_faces_to_curve_arclength(
                    mesh, owners[0]['avatar_curve'],
                    samples=int(extraction_config.get('udf_cut_direct_curve_samples_0069', 1025)),
                )
                selected, local_report = expand_face_mask(
                    mesh, seed_mask=seeds, candidate_mask=candidate,
                    curve_s=arclength, curve_length_world=total_length, settings=settings,
                )
                folder = Path(output_folder) / 'udf_cut_curve_local_0081' / part
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / 'locality.npz',
                                    face_curve_arclength=arclength.astype(np.float32),
                                    curve_length_world=np.asarray(total_length, dtype=np.float64),
                                    seed_faces=seeds, candidate_faces=candidate,
                                    selected_faces=selected,
                                    blocked_faces=(candidate & ~selected),
                                    face_centroids_xyz=np.asarray(mesh.triangles_center, dtype=np.float32))
                if np.any(selected):
                    self._mesh_from_face_mask(mesh, selected).export(folder / 'proposed_removed.ply')
                if np.any(candidate & ~selected):
                    self._mesh_from_face_mask(mesh, candidate & ~selected).export(folder / 'blocked_candidate_faces.ply')
                if np.any(selected & ~seeds):
                    self._mesh_from_face_mask(mesh, selected & ~seeds).export(folder / 'added_unsupported_faces.ply')
                preview_input = self._mesh_from_face_mask(mesh, ~selected)
                if not len(preview_input.faces):
                    raise RuntimeError(f'0081 would remove the entire part {part}')
                try:
                    preview, detached, clean_report = keep_largest_edge_component(preview_input)
                    if len(detached.faces):
                        detached.export(folder / 'detached_fragments.ply')
                except ValueError as exc:
                    # Do not discard a large legitimate component to satisfy
                    # the preview requirement; expose the unsafe geometry.
                    preview = preview_input
                    clean_report = {'skipped': True, 'reason': str(exc)}
                preview.export(folder / 'proposed_kept_cleaned.ply')
                local_report['cleanup'] = clean_report
                local_report['faces_after_preview'] = int(len(preview.faces))
                local_report['WARNING'] = (
                    'Experimental locality heuristic: do not apply without inspecting '
                    'all eight outputs, especially bent or self-near tentacles.'
                )
                (folder / 'summary.json').write_text(json.dumps(local_report, indent=2), encoding='utf-8')
                scoring['curve_local_0081'] = {'summary': str(folder / 'summary.json'),
                                                'candidate_faces': local_report['candidate_faces'],
                                                'selected_faces': local_report['selected_faces'],
                                                'faces_after_preview': local_report['faces_after_preview']}
                print('[udf cut curve local 0081]', f'part={part}',
                      f'seeds={local_report["seed_faces"]}',
                      f'candidates={local_report["candidate_faces"]}',
                      f'added={local_report["added_faces"]}',
                      f'blocked={local_report["blocked_candidates"]}',
                      f'kept={local_report["faces_after_preview"]}', flush=True)
            blocked_mask = scoring.pop('_blocked_mask_0071', None)
            if blocked_mask is not None and np.any(blocked_mask):
                blocked_dir = Path(output_folder) / 'udf_cut_blocked_diagnostics_0071'
                blocked_dir.mkdir(parents=True, exist_ok=True)
                blocked_path = blocked_dir / f'{part}_blocked.ply'
                self._mesh_from_face_mask(mesh, blocked_mask).export(blocked_path)
                print('[udf cut blocked 0071]', f'part={part}',
                      f'faces={int(np.sum(blocked_mask))}',
                      f'path={blocked_path}', flush=True)
            if not len(kept.faces):
                raise RuntimeError(f'UDF cut would remove all faces from {part}')
            if debug_removed and len(removed.faces):
                removed_dir = Path(output_folder) / 'udf_cut_removed_diagnostics_0070'
                removed_dir.mkdir(parents=True, exist_ok=True)
                removed.export(removed_dir / f'{part}_removed.ply')
                print('[udf cut safety 0070]', 'part=', part,
                      'diagnostic_removed_faces=', len(removed.faces), flush=True)
            if bool(extraction_config.get('udf_cut_reconcile_0079', False)):
                # Non-destructive predicted mesh, including optional detached
                # cleanup. Do NOT alter final output while validity is unproven.
                try:
                    preview, detached, detach_report = keep_largest_edge_component(kept)
                except ValueError as exc:
                    # The cut could split the part into large pieces. Reject
                    # automatic cleanup, but preserve the evidence for review.
                    preview, detached = kept, self._mesh_from_face_mask(mesh, np.zeros(len(mesh.faces), dtype=bool))
                    detach_report = {'skipped': True, 'reason': str(exc),
                                     'detached_faces': 0, 'components_before': None}
                preview_dir = Path(output_folder) / 'udf_cut_reconcile_0079' / part
                preview_dir.mkdir(parents=True, exist_ok=True)
                preview.export(preview_dir / 'proposed_kept_cleaned.ply')
                if len(detached.faces):
                    detached.export(preview_dir / 'detached_removed.ply')
                scoring['reconcile_0079']['cleanup_preview'] = detach_report
                print('[udf cut cleanup 0079]', f'part={part}',
                      f'detached={detach_report["detached_faces"]}',
                      f'components_before={detach_report["components_before"]}', flush=True)
                if part not in dry_parts and bool(extraction_config.get('udf_cut_largest_component_0079', False)):
                    kept = preview
            if part in dry_parts:
                print('[udf cut dry run 0073]', f'part={part}',
                      f'candidate_removed={len(removed.faces)}',
                      'action=preserve_input', flush=True)
                result[part] = mesh
                part_reports[part] = {
                    'input': str(source_dir / f'{part}.ply'),
                    'adaptation_indices': [o['item_index'] for o in owners],
                    'faces_before': int(len(mesh.faces)),
                    'faces_removed': 0,
                    'faces_after': int(len(mesh.faces)),
                    'candidate_removed_0073': int(len(removed.faces)),
                    'direct_udf': scoring,
                    'status': 'dry_run_preserved_0073',
                }
                continue
            cleanup_report = None
            if cleanup:
                kept, cleanup_report = cleanup_cut_boundary(
                    kept, **self._boundary_cleanup_kwargs(extraction_config)
                )
                if not len(kept.faces):
                    raise RuntimeError(f'UDF cleanup removed all faces from {part}')
            result[part] = kept
            part_reports[part] = {
                'input': str(source_dir / f'{part}.ply'),
                'adaptation_indices': [o['item_index'] for o in owners],
                'faces_before': int(len(mesh.faces)),
                'faces_removed': int(len(removed.faces)),
                'faces_after': int(len(kept.faces)),
                'direct_udf': scoring,
                'cleanup': cleanup_report,
            }
            print('[udf cut final part]', part,
                  'owners=', part_reports[part]['adaptation_indices'],
                  'faces=', len(mesh.faces), '->', len(kept.faces), flush=True)
        return export_direct_root_leaf_results(
            plan=rig_parts_plan, source_dir=source_dir,
            meshes=result, per_part_reports=part_reports,
            output_folder=output_folder,
        )

    def _cut_fused_direct_0100(self, *, settings, adaptation_items,
                               extraction_config, root_path, output_folder,
                               target_curves, seam_plan, apply_seam_warp,
                               model_batch_size, query_batch_size, far_world):
        """Experimental direct learned-UDF query ON the true fused mesh.

        No 0079 votes, 0081 growth, 0092 evidence, or cross-resolution
        guidance. Fused faces are routed from this SDF run's own root/leaf
        part meshes, then evaluated with fresh learned-UDF queries.
        """
        from udf_direct_surface_0100 import classify_consistency, classify_owner_scores
        from udf_cut_final_root_leaves import curve_interval_owner_masks, load_final_root_leaf_meshes
        from udf_fused_part_ownership_0107 import mesh_from_mask, route_fused_faces_from_sdf_parts

        if not isinstance(settings, dict):
            raise ValueError('udf_direct_fused_0100 must be a YAML mapping')
        shape_dir = Path(settings['sdf_shape'])
        if not shape_dir.is_absolute():
            shape_dir = Path(root_path) / shape_dir
        fused_file = shape_dir / 'riggable_fused_sdf_exterior.ply'
        if not fused_file.is_file():
            raise FileNotFoundError(f'0100 requires actual fused SDF: {fused_file}')
        mesh = trimesh.load(str(fused_file), force='mesh', process=False)
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError('0100 empty fused mesh')
        plan = build_root_leaf_plan(adaptation_items, extraction_config.get('root_leaves'))
        if plan is None:
            raise ValueError('0100 requires root_leaves matching the SDF manifest')
        part_dir, part_meshes = load_final_root_leaf_meshes(
            plan=plan, mc_parts_dir=shape_dir / 'riggable_parts',
            root_path=root_path, require_manifest=True)
        part_names = list(plan.part_names)

        # The SDF Boolean remesh changes face indices. Reconstruct ownership
        # from the SDF's own validated per-part geometry (no 0092/UDF run).
        routed, ownership_report = route_fused_faces_from_sdf_parts(
            mesh, {name: part_meshes[name] for name in part_names},
            distance_edge_factor=float(settings.get('distance_edge_factor', 1.75)),
            normal_dot=float(settings.get('normal_dot', .55)),
            neighbors=int(settings.get('routing_neighbors', 12)),
            batch_size=int(settings.get('routing_batch_size', 4096)),
            max_unmatched_fraction=float(settings.get('max_unmatched_fraction', .05)),
        )
        print('[udf direct fused 0107] SDF-only routing:', ownership_report,
              flush=True)

        requested = settings.get('parts', ['body'])
        if requested == 'all':
            requested = part_names
        if not isinstance(requested, list) or not requested or set(requested) - set(part_names):
            raise ValueError(f'0100 parts must be subset of {part_names} or "all"')
        if settings.get('allow_uncalibrated_nonbody', False) is not True and any(p != 'body' for p in requested):
            raise ValueError('0100 non-body metric thresholds require explicit validation; set allow_uncalibrated_nonbody for diagnostic experiment only')
        n = len(mesh.faces)
        assigned = np.zeros(n, dtype=np.int16)
        valid = np.zeros(n, dtype=np.int16)
        supported = np.zeros(n, dtype=np.int16)
        absent = np.zeros(n, dtype=np.int16)
        report_parts = {}
        batch_faces = int(settings.get('face_batch_size', 16384))
        if not 1 <= batch_faces <= 131072:
            raise ValueError('0100 face_batch_size must be between 1 and 131072')

        for part in requested:
            global_ids = np.flatnonzero(routed == part_names.index(part))
            if global_ids.size == 0:
                report_parts[part] = {'faces': 0, 'owners': []}
                continue
            # Preserve global indices while owning/querying just this part.
            submesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices),
                                      faces=np.asarray(mesh.faces)[global_ids], process=False)
            owners = []
            for index, item in enumerate(adaptation_items):
                if plan.item_to_part[index] != part:
                    continue
                target_key, accessory_key = item['target_key'], item['accessory_key']
                adapt_arg = {
                    'mode': 'direct', 'avatar_curve_handle': target_curves[target_key],
                    'accessory_curve_handle': self.curve_from_key(accessory_key),
                    'device': self.device, 'infer_scale': 2.0,
                    'avatar_curve_idx': self.feat_dict[target_key],
                    'accessory_curve_idx': self.feat_dict[accessory_key],
                }
                adapt_arg.update(item)
                adapt_arg['sdf_localize_after_gate'] = bool(
                    extraction_config.get('udf_sdf_localize_after_gate', False)
                )
                if apply_seam_warp and index in seam_plan:
                    adapt_arg['_seam_corrections'] = seam_plan[index]
                snug = configure_query(adapt_arg, item)
                if snug:
                    snug_path = resolve_shared_snug_field_path(
                        str(snug), root_path=root_path, output_folder=output_folder,
                        item_index=index, mode='direct', target_key=target_key,
                        accessory_key=accessory_key)
                    adapt_arg['avatar_snug_scale_field'] = load_shared_snug_field(snug_path)
                adapt_arg['auto_avatar_snug_field'] = False
                adapt_arg['adapt_debug_counts'] = False
                adapt_arg['debug_interval_projection'] = False
                cfg = self._extraction_config_for_item(extraction_config, item)
                owners.append({'item_index': index, 'target_key': target_key,
                               'accessory_key': accessory_key,
                               'avatar_curve': target_curves[target_key],
                               'adapt_arg': adapt_arg,
                               'grow': float(cfg.get('udf_cut_grow_world', .01)),
                               'seed': float(cfg.get('udf_cut_seed_world', .02))})
            if not owners:
                raise ValueError(f'0100 missing owner for {part}')
            masks, _ = curve_interval_owner_masks(
                submesh, owners,
                pad=float(extraction_config.get('udf_cut_direct_interval_pad_0069', .035)),
                samples=int(extraction_config.get('udf_cut_direct_curve_samples_0069', 1025)),
                preserve_overlaps=True)
            part_stats = {'faces': len(global_ids), 'owners': []}
            for owner, mask in zip(owners, masks):
                local_ids = np.flatnonzero(mask)
                all_ids = global_ids[local_ids]
                assigned[all_ids] += 1
                owner_valid = owner_supported = owner_absent = 0
                for a in range(0, len(local_ids), batch_faces):
                    ids = all_ids[a:a + batch_faces]
                    scores, usable = self._query_face_scores_for_ids(
                        mesh, ids, avatar_curve=owner['avatar_curve'],
                        adapt_arg=owner['adapt_arg'], accessory_key=owner['accessory_key'],
                        model_batch_size=model_batch_size,
                        query_batch_size=query_batch_size, far_world=far_world)
                    v, k, r = classify_owner_scores(
                        scores, usable, grow=owner['grow'],
                        seed=owner['seed'], far=far_world)
                    valid[ids] += v.astype(np.int16)
                    supported[ids] += k.astype(np.int16)
                    absent[ids] += r.astype(np.int16)
                    owner_valid += int(v.sum())
                    owner_supported += int(k.sum())
                    owner_absent += int(r.sum())
                part_stats['owners'].append({
                    'item_index': owner['item_index'], 'assigned': int(len(all_ids)),
                    'valid': owner_valid, 'supported': owner_supported,
                    'absent': owner_absent,
                    'grow_world': owner['grow'], 'seed_world': owner['seed']})
                print('[udf direct fused 0100]', part,
                      'owner=', owner['item_index'], 'assigned=', len(all_ids),
                      'valid=', owner_valid, 'absent=', owner_absent, flush=True)
            report_parts[part] = part_stats

        keep, remove, unknown = classify_consistency(assigned, valid, supported, absent)
        if np.all(remove):
            raise RuntimeError('0100 refuses to remove the complete fused mesh')
        out = Path(output_folder) / 'udf_direct_fused_0100'
        out.mkdir(parents=True, exist_ok=True)
        for part in requested:
            belongs = routed == part_names.index(part)
            report_parts[part].update({
                'supported_faces': int((keep & belongs).sum()),
                'removed_faces': int((remove & belongs).sum()),
                'unknown_faces': int((unknown & belongs).sum()),
                'missing_valid_evidence': int((belongs & (assigned > 0) & (valid < assigned)).sum()),
                'unassigned_faces': int((belongs & (assigned == 0)).sum()),
            })
            for label, mask in (('removed', remove), ('unknown', unknown)):
                selected = belongs & mask
                if selected.any():
                    mesh_from_mask(mesh, selected).export(out / f'{part}_{label}.ply')
        mesh_from_mask(mesh, ~remove).export(out / 'fused_direct_kept.ply')
        if remove.any():
            mesh_from_mask(mesh, remove).export(out / 'fused_direct_removed.ply')
        if unknown.any():
            mesh_from_mask(mesh, unknown).export(out / 'fused_direct_unknown.ply')
        np.savez_compressed(out / 'consistency.npz',
                            assigned=assigned, valid=valid, supported=supported,
                            absent=absent, keep=keep, remove=remove, unknown=unknown,
                            part_index=routed)
        report = {
            'status': 'EXPERIMENTAL_DIRECT_FUSED_UDF_0100',
            'method': 'new_adapted_learned_UDF_queries_on_fused_SDF_triangles',
            'source_fused_sdf': str(fused_file),
            'shared_deformation_0117': extraction_config.get(BINDING),
            'source_face_count': int(n),
            'removed_valid_unsupported': int(remove.sum()),
            'supported': int(keep.sum()), 'unknown_retained': int(unknown.sum()),
            'no_part_correspondence': int((routed < 0).sum()),
            'missing_valid_model_evidence': int(((assigned > 0) & (valid < assigned)).sum()),
            'no_owner': int((assigned == 0).sum()),
            'parts': report_parts,
            'routing_0107': ownership_report,
            'limitations': [
                'Invalid UDF queries are UNKNOWN and retained, not proof of an opening.',
                'Raw UDF values are not a guaranteed calibrated world-space distance after deformation.',
                'This experimental result may retain the bottom if localization does not cover it.',
                'No cross-resolution guidance, old 0081 mask, 0079 component gate, or 0092 evidence used.',
                'Unmatched fused faces remain UNKNOWN; part routing is approximate near Boolean seams.',
                'The kept mesh can be open and is not guaranteed manifold.',
            ]}
        (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('[udf direct fused 0100] removed=', int(remove.sum()),
              'unknown=', int(unknown.sum()), 'out=', out, flush=True)
        return report

    @torch.no_grad()
    def action_part_adapt_udf_cut(self, arg):
        output_folder = arg["output_folder"]
        shape_name = arg["shape"]
        data_root = arg["data_root"]
        root_path = arg.get("root_path", os.getcwd())

        adaptation_items, extraction_config = self._load_adaptations(arg)
        raw_config = {}
        try:
            import app_utils_3dvec as _utils
            loaded = _utils.load_yaml_file(arg["adapt_file"])
            if isinstance(loaded, dict):
                raw_config = loaded
                # UDF's generic loader forwards only udf_* keys; root_leaves
                # deliberately shares its schema with the SDF assembly YAML.
                if "root_leaves" in loaded:
                    extraction_config["root_leaves"] = loaded["root_leaves"]
        except Exception as exc:
            print("[udf cut] warning: could not reload seam config:", exc)

        # Build the same per-blend-group seam corrections used by AgentSDF.
        # The UDF is a classifier/filter for the already adapted SDF surface,
        # so its query coordinates must receive the same radius/position warp.
        seam_plan = seam_plan_from_items(adaptation_items)
        apply_seam_warp = bool(
            extraction_config.get("udf_cut_apply_seam_warp", True)
        )
        if seam_plan is None:
            seam_plan = build_seam_plan(
                adaptation_items, raw_config.get("blend_groups", {}), self.curve_from_key)
        elif not apply_seam_warp and seam_plan:
            raise ValueError('Cannot disable SDF-recorded seam warp in aligned UDF cutter')
        if not apply_seam_warp:
            print(
                "[udf cut seam] query seam warp DISABLED; "
                "using pre-0011 UDF query coordinates"
            )

        handle = self.load_shape_handle(data_root, shape_name, "avatar")
        target_curves = {
            self.encode_key(shape_name, curve.name): curve for curve in handle.curves
        }

        missing = sorted(
            {
                item["target_key"]
                for item in adaptation_items
                if item["target_key"] not in target_curves
            }
        )
        if missing:
            raise KeyError(
                f"Missing target curves: {missing}. Available: {sorted(target_curves)}"
            )

        os.makedirs(output_folder, exist_ok=True)
        model_batch_size = int(
            extraction_config.get(
                "udf_model_batch_size",
                extraction_config.get("udf_batch_size", 32768),
            )
        )
        query_batch_size = int(
            extraction_config.get("udf_cut_query_batch_size", 32768)
        )
        far_world = float(extraction_config.get("udf_far_value", 0.1))

        direct_fused_0100 = extraction_config.get('udf_direct_fused_0100', {})
        if isinstance(direct_fused_0100, dict) and direct_fused_0100.get('enabled'):
            return self._cut_fused_direct_0100(
                settings=direct_fused_0100, adaptation_items=adaptation_items,
                extraction_config=extraction_config, root_path=root_path,
                output_folder=output_folder, target_curves=target_curves,
                seam_plan=seam_plan, apply_seam_warp=apply_seam_warp,
                model_batch_size=model_batch_size,
                query_batch_size=query_batch_size, far_world=far_world)

        direct_root_leaves = bool(extraction_config.get('udf_cut_direct_root_leaves', False))
        mc_mesh_spec = extraction_config.get("mc_mesh")
        if not mc_mesh_spec and not direct_root_leaves:
            raise ValueError("part_adapt_udf_cut requires --mc-mesh / mc_mesh.")
        reference_spec = extraction_config.get("nsdudf_reference_mesh")

        combined_mode = str(
            extraction_config.get(
                "udf_cut_combined_mode",
                "transfer"
                if extraction_config.get("udf_cut_combined_transfer", False)
                else "none",
            )
        ).strip().lower()
        if combined_mode not in {"none", "transfer", "direct_udf"}:
            raise ValueError(
                "udf_cut_combined_mode must be one of: none, transfer, direct_udf; "
                f"got {combined_mode!r}"
            )
        combined_transfer_enabled = combined_mode == "transfer"
        combined_direct_enabled = combined_mode == "direct_udf"
        # 0044: a riggable SDF run exports eight distinct mesh objects, not
        # the legacy globally Boolean-unioned MC mesh. The existing per-item
        # UDF query/cut pipeline still runs unchanged; its references are
        # transferred only within their root/leaf object at the end.
        rig_parts_spec = extraction_config.get(
            'udf_cut_root_leaves_mesh_dir',
            extraction_config.get('udf_cut_root_leaves_mc_dir'))
        rig_parts_plan = None
        if rig_parts_spec is not None:
            if combined_mode != ('direct_udf' if direct_root_leaves else 'transfer'):
                raise ValueError(
                    "udf_cut_root_leaves_mc_dir requires mode=direct_udf "
                    "with udf_cut_direct_root_leaves=true, otherwise mode=transfer"
                )
            rig_parts_plan = build_root_leaf_plan(
                adaptation_items, extraction_config.get("root_leaves")
            )
            if rig_parts_plan is None:
                raise ValueError(
                    "udf_cut_root_leaves_mc_dir requires root_leaves "
                    "mapping matching the SDF adaptation YAML"
                )
            if extraction_config.get("udf_cut_combined_mc_mesh"):
                raise ValueError(
                    "Remove udf_cut_combined_mc_mesh when using "
                    "udf_cut_root_leaves_mc_dir; global union is not riggable"
                )
        combined_mc_spec = extraction_config.get("udf_cut_combined_mc_mesh")
        if ((combined_transfer_enabled or combined_direct_enabled)
                and not combined_mc_spec and rig_parts_plan is None):
            raise ValueError(
                f"udf_cut_combined_mode={combined_mode!r} requires "
                "udf_cut_combined_mc_mesh or "
                "udf_cut_root_leaves_mc_dir at YAML top level."
            )
        combined_removed_references: List[trimesh.Trimesh] = []
        combined_kept_references: List[trimesh.Trimesh] = []
        # Direct mode keeps the exact per-item UDF mapping and the threshold
        # pair selected for that item.  The final combined SDF mesh is queried
        # against these owners directly; no removed/kept geometry is used as a
        # surrogate for learned UDF evidence.
        combined_direct_owners: List[Dict[str, object]] = []
        if direct_root_leaves:
            if rig_parts_plan is None:
                raise ValueError('udf_cut_direct_root_leaves needs root_leaves mapping and final mesh directory')
            if combined_mc_spec:
                raise ValueError('Direct root/leaf UDF cutting cannot use a globally combined mesh')
            return self._cut_final_root_leaf_parts(
                adaptation_items=adaptation_items,
                extraction_config=extraction_config,
                root_path=root_path, output_folder=output_folder,
                target_curves=target_curves, seam_plan=seam_plan,
                apply_seam_warp=apply_seam_warp,
                rig_parts_plan=rig_parts_plan, rig_parts_spec=rig_parts_spec,
                model_batch_size=model_batch_size,
                query_batch_size=query_batch_size, far_world=far_world,
            )
        write_debug_outputs = bool(
            extraction_config.get("udf_cut_write_debug_outputs", True)
        )
        if not write_debug_outputs:
            print(
                "[udf cut] debug PLY/NPZ outputs disabled; "
                "only the final cut mesh (and JSON report) will be written"
            )

        # Optional sweep summaries are collected across all adaptations so one
        # run can tune every piece with a single UDF query per piece.
        all_sweep_summaries = []

        for item_index, item in enumerate(adaptation_items):
            target_key = item["target_key"]
            accessory_key = item["accessory_key"]
            mode = str(item.get("mode", "direct"))
            if mode != "direct":
                raise ValueError(
                    f"AgentUDFCut supports mode='direct' only, got {mode!r}."
                )

            avatar_curve = target_curves[target_key]
            accessory_curve = self.curve_from_key(accessory_key)
            config = self._extraction_config_for_item(extraction_config, item)

            adapt_arg = {
                "mode": "direct",
                "avatar_curve_handle": avatar_curve,
                "accessory_curve_handle": accessory_curve,
                "device": self.device,
                "infer_scale": 2.0,
                "avatar_curve_idx": self.feat_dict[target_key],
                "accessory_curve_idx": self.feat_dict[accessory_key],
            }
            adapt_arg.update(item)
            adapt_arg['sdf_localize_after_gate'] = bool(
                extraction_config.get('udf_sdf_localize_after_gate', False)
            )
            if apply_seam_warp and item_index in seam_plan:
                adapt_arg["_seam_corrections"] = seam_plan[item_index]
                print(
                    f"[udf cut seam] item={item_index} "
                    f"corrections={len(seam_plan[item_index])}"
                )

            shared_snug_path = None
            shared_snug_spec = configure_query(adapt_arg, item)
            if shared_snug_spec:
                shared_snug_path = resolve_shared_snug_field_path(
                    str(shared_snug_spec),
                    root_path=root_path,
                    output_folder=output_folder,
                    item_index=item_index,
                    mode=mode,
                    target_key=target_key,
                    accessory_key=accessory_key,
                )
                shared_snug_field = load_shared_snug_field(shared_snug_path)
                adapt_arg["avatar_snug_scale_field"] = shared_snug_field
                print(
                    "[udf cut shared snug load]",
                    shared_snug_path,
                    snug_field_stats(shared_snug_field),
                )

            adapt_arg["adapt_debug_counts"] = False
            adapt_arg["debug_interval_projection"] = False

            if (
                bool(adapt_arg.get("auto_avatar_snug_field", False))
                and shared_snug_path is None
            ):
                print(
                    "[udf cut warning] auto_avatar_snug_field is enabled in the "
                    "YAML, but this direct world-point filter does not rebuild "
                    "the signed-SDF snug field. Add shared_snug_field to the "
                    "adaptation item, or disable auto_avatar_snug_field."
                )

            # Do not derive a separate field from unsigned distances. The
            # injected avatar_snug_scale_field remains independently active.
            adapt_arg["auto_avatar_snug_field"] = False

            mc_path = self._resolve_path_spec(
                str(mc_mesh_spec),
                root_path=root_path,
                item_index=item_index,
                mode=mode,
                accessory_key=accessory_key,
                target_key=target_key,
            )
            mesh = trimesh.load(mc_path, process=False, force="mesh")
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                raise ValueError(f"MC input is empty or not a triangle mesh: {mc_path}")

            reference_points = None
            reference_path = None
            if reference_spec:
                reference_path = self._resolve_path_spec(
                    str(reference_spec),
                    root_path=root_path,
                    item_index=item_index,
                    mode=mode,
                    accessory_key=accessory_key,
                    target_key=target_key,
                )
                reference_mesh = trimesh.load(
                    reference_path, process=False, force="mesh"
                )
                reference_points = self._large_reference_boundary_points(
                    reference_mesh,
                    min_edges=int(config.get("udf_cut_reference_min_edges", 20)),
                    min_span_world=float(
                        config.get("udf_cut_reference_min_span_world", 0.05)
                    ),
                )
                print(
                    "[udf cut reference]",
                    f"path={reference_path}",
                    f"kept_boundary_points={len(reference_points)}",
                )

            print(
                f"[udf cut {item_index + 1}/{len(adaptation_items)}]",
                f"mc={mc_path}",
                f"target={target_key}",
                f"accessory={accessory_key}",
                "world_space_direct_query=True",
            )

            scores, usable, sample_values, sample_valid = self._query_face_scores(
                mesh,
                avatar_curve=avatar_curve,
                adapt_arg=adapt_arg,
                accessory_key=accessory_key,
                model_batch_size=model_batch_size,
                query_batch_size=query_batch_size,
                far_world=far_world,
            )

            # Diagnose UDF support before threshold selection.  `sample_valid`
            # comes directly from _query_adapted_raw_udf(), where a point is
            # marked valid only when localize_samples_adapt() returns it as an
            # inside point.  This lets us distinguish a localization/support
            # failure from a threshold-search failure.
            valid_counts = np.asarray(sample_valid, dtype=bool).sum(axis=1)
            finite_valid = np.asarray(sample_valid, dtype=bool) & np.isfinite(
                sample_values
            )
            finite_valid_counts = finite_valid.sum(axis=1)
            valid_total = int(np.sum(sample_valid))
            finite_valid_total = int(np.sum(finite_valid))
            centroid_valid = int(np.sum(sample_valid[:, 0]))
            centroid_finite = int(np.sum(finite_valid[:, 0]))
            faces_any_valid = int(np.sum(valid_counts >= 1))
            faces_two_valid = int(np.sum(valid_counts >= 2))
            faces_centroid_plus_one = int(
                np.sum(sample_valid[:, 0] & (valid_counts >= 2))
            )
            usable_count = int(np.sum(usable))

            print(
                "[udf cut validity]",
                f"item={item_index}",
                f"faces={len(mesh.faces)}",
                f"query_points={sample_valid.size}",
                f"valid_total={valid_total}",
                f"finite_valid_total={finite_valid_total}",
                f"centroid_valid={centroid_valid}",
                f"centroid_finite={centroid_finite}",
                f"edge_valid={[int(np.sum(sample_valid[:, i])) for i in (1, 2, 3)]}",
                f"faces_any_valid={faces_any_valid}",
                f"faces_2plus_valid={faces_two_valid}",
                f"faces_centroid_plus_one={faces_centroid_plus_one}",
                f"usable_faces={usable_count}",
                f"src={adapt_arg.get('src_0', None)}->{adapt_arg.get('src_1', None)}",
                f"cylinder_scale={adapt_arg.get('avatar_cylinder_radius_scale', 1.0)}",
                f"localize_norm={adapt_arg.get('adapt_localize_norm', 1.0)}",
            )

            if usable_count == 0:
                if valid_total == 0:
                    no_support_reason = "query_validity_rejected_all_samples"
                elif finite_valid_total == 0:
                    no_support_reason = "all_valid_udf_values_nonfinite"
                elif centroid_valid == 0:
                    no_support_reason = "no_valid_face_centroids"
                elif faces_centroid_plus_one == 0:
                    no_support_reason = "insufficient_valid_samples_per_face"
                else:
                    no_support_reason = "no_usable_finite_face_scores"

                safe_key_diag = self._safe_label(accessory_key)
                diag_prefix = f"{item_index}_{mode}_{safe_key_diag}"
                diag_npz_path = op.join(
                    output_folder,
                    f"{diag_prefix}_udf_cut_no_valid_support.npz",
                )
                diag_report_path = op.join(
                    output_folder,
                    f"{diag_prefix}_udf_cut_no_valid_support.json",
                )
                diag_before_path = op.join(
                    output_folder,
                    f"{diag_prefix}_mc_before_udf_cut.ply",
                )
                diag_after_path = op.join(
                    output_folder,
                    f"{diag_prefix}_mc_after_udf_cut.ply",
                )
                valid_points_path = op.join(
                    output_folder,
                    f"{diag_prefix}_udf_cut_valid_query_points.ply",
                )

                # Reconstruct the same four query points per face so that any
                # valid subset can be inspected directly in a viewer.
                diag_vertices = np.asarray(mesh.vertices, dtype=np.float64)
                diag_faces = np.asarray(mesh.faces, dtype=np.int64)
                diag_tri = diag_vertices[diag_faces]
                diag_samples = np.stack(
                    [
                        diag_tri.mean(axis=1),
                        0.5 * (diag_tri[:, 0] + diag_tri[:, 1]),
                        0.5 * (diag_tri[:, 1] + diag_tri[:, 2]),
                        0.5 * (diag_tri[:, 2] + diag_tri[:, 0]),
                    ],
                    axis=1,
                )
                valid_query_points = diag_samples[np.asarray(sample_valid, dtype=bool)]

                mesh.export(diag_before_path)
                mesh.export(diag_after_path)  # explicit no-cut output
                if len(valid_query_points):
                    trimesh.points.PointCloud(valid_query_points).export(
                        valid_points_path
                    )
                else:
                    valid_points_path = None

                np.savez_compressed(
                    diag_npz_path,
                    face_scores=scores,
                    usable_faces=usable,
                    sample_values=sample_values,
                    sample_valid=sample_valid,
                    valid_counts=valid_counts,
                    finite_valid=finite_valid,
                    finite_valid_counts=finite_valid_counts,
                )

                no_support_report = {
                    "item_index": int(item_index),
                    "target_key": target_key,
                    "accessory_key": accessory_key,
                    "mc_input": mc_path,
                    "reason": no_support_reason,
                    "action": "no_cut_continue",
                    "adaptation": {
                        "src_0": adapt_arg.get("src_0", None),
                        "src_1": adapt_arg.get("src_1", None),
                        "avatar_cylinder_radius_scale": adapt_arg.get(
                            "avatar_cylinder_radius_scale", 1.0
                        ),
                        "avatar_cylinder_radius_add": adapt_arg.get(
                            "avatar_cylinder_radius_add", 0.0
                        ),
                        "adapt_localize_norm": adapt_arg.get(
                            "adapt_localize_norm", 1.0
                        ),
                        "loop_projection_candidates": adapt_arg.get(
                            "loop_projection_candidates", 1
                        ),
                    },
                    "counts": {
                        "faces": int(len(mesh.faces)),
                        "query_points": int(sample_valid.size),
                        "valid_total": valid_total,
                        "finite_valid_total": finite_valid_total,
                        "centroid_valid": centroid_valid,
                        "centroid_finite": centroid_finite,
                        "edge_valid": [
                            int(np.sum(sample_valid[:, i])) for i in (1, 2, 3)
                        ],
                        "faces_any_valid": faces_any_valid,
                        "faces_2plus_valid": faces_two_valid,
                        "faces_centroid_plus_one": faces_centroid_plus_one,
                        "usable_faces": usable_count,
                    },
                    "outputs": {
                        "diagnostic_npz": diag_npz_path,
                        "report": diag_report_path,
                        "before": diag_before_path,
                        "after_no_cut": diag_after_path,
                        "valid_query_points": valid_points_path,
                    },
                }
                with open(diag_report_path, "w", encoding="utf-8") as handle_out:
                    json.dump(no_support_report, handle_out, indent=2)

                # Keep legacy transfer references aligned with the adaptation
                # list, but contribute no removed surface for this item.
                if combined_transfer_enabled:
                    empty_removed = self._mesh_from_face_mask(
                        mesh, np.zeros(len(mesh.faces), dtype=bool)
                    )
                    combined_removed_references.append(empty_removed)
                    combined_kept_references.append(mesh.copy())

                # Direct-combined mode remains conservative when an individual
                # item cannot produce usable scores: the item can still own
                # nearby final faces, but its deliberately unreachable
                # thresholds make it a KEEP/unknown vote rather than a removal
                # vote.
                if combined_direct_enabled:
                    no_cut_threshold = max(1.0, abs(float(far_world)) * 10.0)
                    combined_direct_owners.append(
                        {
                            "item_index": int(item_index),
                            "target_key": target_key,
                            "accessory_key": accessory_key,
                            "avatar_curve": avatar_curve,
                            "adapt_arg": dict(adapt_arg),
                            "seed_world": no_cut_threshold,
                            "grow_world": no_cut_threshold,
                            "ownership_points": np.concatenate(
                                [
                                    np.asarray(mesh.vertices, dtype=np.float64),
                                    np.asarray(mesh.triangles_center, dtype=np.float64),
                                ],
                                axis=0,
                            ),
                            "individual_query_usable": False,
                        }
                    )

                print(
                    "[udf cut skip]",
                    f"item={item_index}",
                    f"reason={no_support_reason}",
                    "action=no_cut_continue",
                    f"diagnostic={diag_report_path}",
                )
                continue

            finite_scores = scores[np.isfinite(scores)]
            score_percentiles = {}
            if len(finite_scores):
                for q in (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100):
                    score_percentiles[str(q)] = float(np.percentile(finite_scores, q))

            seed_world = float(config.get("udf_cut_seed_world", 0.02))
            grow_world = float(config.get("udf_cut_grow_world", 0.01))
            auto_threshold_report = None

            # Optional per-piece threshold search from this piece's own UDF
            # score distribution.  Seed and grow are calibrated independently:
            # no global multiplier is shared across adaptations.  Candidate
            # cuts reuse the already-computed face scores, so the search is
            # graph/topology work only (no extra neural UDF queries).
            auto_thresholds = config.get("udf_cut_auto_thresholds", False)
            if isinstance(auto_thresholds, dict):
                auto_enabled = bool(auto_thresholds.get("enabled", True))
                auto_spec = auto_thresholds
            else:
                auto_enabled = bool(auto_thresholds)
                auto_spec = {}

            usable_scores = scores[usable & np.isfinite(scores)]
            metric_calibration_report = None
            auto_mode = str(auto_spec.get("mode", "search")).strip().lower()
            if auto_mode not in {"search", "p95_hysteresis", "absolute_hysteresis"}:
                raise ValueError(
                    "udf_cut_auto_thresholds.mode must be one of: "
                    "search, p95_hysteresis, absolute_hysteresis; "
                    f"got {auto_mode!r}"
                )

            if auto_enabled and auto_mode == "absolute_hysteresis":
                if len(usable_scores) == 0:
                    raise RuntimeError(
                        "udf_cut_auto_thresholds needs at least one usable "
                        f"finite face score for item {item_index}"
                    )

                far_band_world = float(
                    auto_spec.get(
                        "far_value_band_world",
                        max(5.0e-4, abs(float(far_world)) * 0.02),
                    )
                )
                min_informative_fraction = float(
                    auto_spec.get("min_informative_fraction", 0.05)
                )
                min_informative_faces = int(
                    auto_spec.get("min_informative_faces", 128)
                )
                seed_world, grow_world, auto_threshold_report = (
                    self._absolute_hysteresis_with_saturation_guard(
                        usable_scores,
                        seed_world=seed_world,
                        grow_world=grow_world,
                        far_world=far_world,
                        far_band_world=far_band_world,
                        min_informative_fraction=min_informative_fraction,
                        min_informative_faces=min_informative_faces,
                    )
                )

                if bool(auto_threshold_report["saturated"]):
                    print(
                        "[udf cut auto saturation]",
                        f"item={item_index}",
                        "mode=absolute_hysteresis",
                        f"far={far_world:.6g}",
                        f"band={far_band_world:.6g}",
                        "far_like_fraction="
                        f"{auto_threshold_report['far_like_fraction']:.3f}",
                        "informative_faces="
                        f"{auto_threshold_report['informative_faces']}/"
                        f"{auto_threshold_report['usable_faces']}",
                        "required="
                        f"{auto_threshold_report['required_informative_faces']}",
                        "action=no_cut",
                    )
                else:
                    print(
                        "[udf cut absolute threshold]",
                        f"item={item_index}",
                        f"seed={seed_world:.6g}",
                        f"grow={grow_world:.6g}",
                        "far_like_fraction="
                        f"{auto_threshold_report['far_like_fraction']:.3f}",
                        "informative_faces="
                        f"{auto_threshold_report['informative_faces']}/"
                        f"{auto_threshold_report['usable_faces']}",
                    )

                # Re-distance the adapted learned UDF before thresholding.
                # For g(x) = f(T^-1(x)), the zero set follows the adaptation
                # but raw g is not generally a world-space Euclidean distance.
                # Near a supported surface, d ~= g / ||grad_x g||, so convert
                # the configured world-space seed/grow tolerances into the raw
                # adapted-UDF scale with one robust per-adaptation metric scale.
                #
                # This is intentionally generic: no part names and no score
                # percentile learned from the candidate SDF mesh.  Saturated
                # far-value pieces still abstain before reaching this step.
                if not bool(auto_threshold_report["saturated"]):
                    metric_calibration_report = (
                        self._estimate_udf_metric_calibration(
                            mesh,
                            face_scores=scores,
                            usable_faces=usable,
                            avatar_curve=avatar_curve,
                            adapt_arg=adapt_arg,
                            accessory_key=accessory_key,
                            model_batch_size=model_batch_size,
                            far_world=far_world,
                            seed_world=float(
                                auto_threshold_report[
                                    "configured_seed_world"
                                ]
                            ),
                            grow_world=float(
                                auto_threshold_report[
                                    "configured_grow_world"
                                ]
                            ),
                            max_samples=int(
                                config.get(
                                    "udf_cut_metric_calibration_samples", 256
                                )
                            ),
                            min_samples=int(
                                config.get(
                                    "udf_cut_metric_calibration_min_samples", 32
                                )
                            ),
                            epsilon_edge_fraction=float(
                                config.get(
                                    "udf_cut_metric_calibration_epsilon_edges",
                                    0.05,
                                )
                            ),
                            far_band_world=far_band_world,
                        )
                    )
                    metric_scale = metric_calibration_report.get("metric_scale")
                    calibration_ok = (
                        metric_calibration_report.get("status") == "ok"
                        and metric_scale is not None
                    )
                    if calibration_ok:
                        seed_world = float(
                            metric_calibration_report["proposed_seed_raw"]
                        )
                        grow_world = float(
                            metric_calibration_report["proposed_grow_raw"]
                        )
                        metric_calibration_report["applied"] = True
                        auto_threshold_report["metric_calibrated"] = True
                        auto_threshold_report["metric_scale"] = float(metric_scale)
                        auto_threshold_report["seed_world"] = seed_world
                        auto_threshold_report["grow_world"] = grow_world
                        print(
                            "[udf cut metric threshold]",
                            f"item={item_index}",
                            f"samples={metric_calibration_report['valid_gradient_count']}/"
                            f"{metric_calibration_report['sample_count']}",
                            f"grad_p50={metric_scale:.6g}",
                            f"seed={seed_world:.6g}",
                            f"grow={grow_world:.6g}",
                            "grad_p10_p90="
                            f"{metric_calibration_report['gradient_norm_percentiles']['10']:.6g}/"
                            f"{metric_calibration_report['gradient_norm_percentiles']['90']:.6g}",
                        )
                    else:
                        metric_calibration_report["applied"] = False
                        auto_threshold_report["metric_calibrated"] = False
                        print(
                            "[udf cut metric threshold]",
                            f"item={item_index}",
                            f"status={metric_calibration_report['status']}",
                            f"fallback_seed={seed_world:.6g}",
                            f"fallback_grow={grow_world:.6g}",
                        )

            # 0030: return the actual cut to the pre-search behavior that was
            # calibrated visually on t5_2.  The later percentile-grid search
            # remains available as mode=search for diagnostics, but it is no
            # longer the authority for this experiment.
            #
            # A second failure mode showed up in the diagnostics: the learned
            # UDF has a configured far/sentinel value around 0.1.  If that
            # plateau occupies the upper tail, a raw P95 can land on the
            # plateau and 1.10*P95 becomes larger than every real score, which
            # creates zero seed faces.  Exclude that plateau from threshold
            # calibration, while still leaving those high-score faces eligible
            # for the subsequent cut.  If essentially no non-far calibration
            # population remains, classify the item as saturated and do no cut.
            if auto_enabled and auto_mode == "p95_hysteresis":
                if len(usable_scores) == 0:
                    raise RuntimeError(
                        "udf_cut_auto_thresholds needs at least one usable "
                        f"finite face score for item {item_index}"
                    )

                percentile = float(auto_spec.get("percentile", 95.0))
                if not (0.0 < percentile < 100.0):
                    raise ValueError(
                        "udf_cut_auto_thresholds.percentile must be in (0, 100)"
                    )
                seed_multiplier = float(auto_spec.get("seed_multiplier", 1.10))
                grow_multiplier = float(auto_spec.get("grow_multiplier", 0.65))
                if seed_multiplier <= 0.0 or grow_multiplier <= 0.0:
                    raise ValueError(
                        "udf_cut_auto_thresholds multipliers must be positive"
                    )
                if grow_multiplier >= seed_multiplier:
                    raise ValueError(
                        "p95_hysteresis requires grow_multiplier < seed_multiplier"
                    )

                exclude_far = bool(
                    auto_spec.get("exclude_far_value_from_calibration", True)
                )
                far_band_world = float(
                    auto_spec.get(
                        "far_value_band_world",
                        max(5.0e-4, abs(float(far_world)) * 0.02),
                    )
                )
                min_calibration_fraction = float(
                    auto_spec.get("min_calibration_fraction", 0.05)
                )
                min_calibration_faces = int(
                    auto_spec.get("min_calibration_faces", 128)
                )
                if far_band_world < 0.0:
                    raise ValueError(
                        "udf_cut_auto_thresholds.far_value_band_world must be >= 0"
                    )
                if not (0.0 <= min_calibration_fraction <= 1.0):
                    raise ValueError(
                        "udf_cut_auto_thresholds.min_calibration_fraction must be "
                        "in [0, 1]"
                    )

                far_cutoff = float(far_world) - far_band_world
                far_like = usable_scores >= far_cutoff
                far_like_fraction = float(np.mean(far_like))
                calibration_scores = (
                    usable_scores[~far_like] if exclude_far else usable_scores
                )
                required_calibration = max(
                    min_calibration_faces,
                    int(np.ceil(min_calibration_fraction * len(usable_scores))),
                )
                saturated = len(calibration_scores) < required_calibration

                if saturated:
                    score_max = float(np.max(usable_scores))
                    margin = max(1.0e-6, abs(score_max) * 1.0e-6)
                    seed_world = score_max + margin
                    grow_world = seed_world
                    p_ref = None
                    print(
                        "[udf cut auto saturation]",
                        f"item={item_index}",
                        f"far={far_world:.6g}",
                        f"band={far_band_world:.6g}",
                        f"far_like_fraction={far_like_fraction:.3f}",
                        f"calibration_faces={len(calibration_scores)}/{len(usable_scores)}",
                        f"required={required_calibration}",
                        "action=no_cut",
                    )
                else:
                    p_ref = float(np.percentile(calibration_scores, percentile))
                    seed_world = p_ref * seed_multiplier
                    grow_world = p_ref * grow_multiplier

                    min_seed = auto_spec.get("min_seed_world", None)
                    min_grow = auto_spec.get("min_grow_world", None)
                    max_seed = auto_spec.get("max_seed_world", None)
                    max_grow = auto_spec.get("max_grow_world", None)
                    if min_seed is not None:
                        seed_world = max(seed_world, float(min_seed))
                    if min_grow is not None:
                        grow_world = max(grow_world, float(min_grow))
                    if max_seed is not None:
                        seed_world = min(seed_world, float(max_seed))
                    if max_grow is not None:
                        grow_world = min(grow_world, float(max_grow))
                    grow_world = min(grow_world, seed_world)
                    if not grow_world < seed_world:
                        raise ValueError(
                            "p95_hysteresis produced no seed/grow gap; "
                            f"seed={seed_world} grow={grow_world}"
                        )

                    print(
                        "[udf cut auto threshold]",
                        f"item={item_index}",
                        "mode=p95_hysteresis",
                        f"p{percentile:g}={p_ref:.6g}",
                        f"seed={seed_world:.6g}",
                        f"grow={grow_world:.6g}",
                        f"far_like_fraction={far_like_fraction:.3f}",
                        f"calibration_faces={len(calibration_scores)}/{len(usable_scores)}",
                    )

                auto_threshold_report = {
                    "enabled": True,
                    "mode": "p95_hysteresis",
                    "percentile": percentile,
                    "reference_value": p_ref,
                    "seed_multiplier": seed_multiplier,
                    "grow_multiplier": grow_multiplier,
                    "exclude_far_value_from_calibration": exclude_far,
                    "far_value": float(far_world),
                    "far_value_band_world": far_band_world,
                    "far_like_fraction": far_like_fraction,
                    "calibration_faces": int(len(calibration_scores)),
                    "usable_faces": int(len(usable_scores)),
                    "required_calibration_faces": int(required_calibration),
                    "saturated": bool(saturated),
                    "seed_world": seed_world,
                    "grow_world": grow_world,
                }

            if auto_enabled and auto_mode == "search":
                if len(usable_scores) == 0:
                    raise RuntimeError(
                        "udf_cut_auto_thresholds needs at least one usable "
                        f"finite face score for item {item_index}"
                    )

                seed_percentiles = [
                    float(v) for v in auto_spec.get(
                        "seed_percentiles", [95, 96, 97, 98, 99]
                    )
                ]
                grow_percentiles = [
                    float(v) for v in auto_spec.get(
                        "grow_percentiles", [80, 85, 90, 92, 94]
                    )
                ]
                for q in seed_percentiles + grow_percentiles:
                    if not (0.0 < q < 100.0):
                        raise ValueError(
                            "udf_cut_auto_thresholds percentiles must be in (0, 100)"
                        )

                min_removed_fraction = float(
                    auto_spec.get("min_removed_fraction", 0.002)
                )
                max_removed_fraction = float(
                    auto_spec.get("max_removed_fraction", 0.15)
                )
                require_topology_preserved = bool(
                    auto_spec.get("require_topology_preserved", True)
                )
                min_positive_ring_fraction = float(
                    auto_spec.get("min_positive_ring_fraction", 0.80)
                )
                min_ring_contrast_world = float(
                    auto_spec.get("min_ring_contrast_world", 0.0)
                )
                boundary_penalty = float(
                    auto_spec.get("boundary_penalty", 2.0)
                )
                save_best_n = max(0, int(auto_spec.get("save_best_n", 3)))
                report_top_n = max(0, int(auto_spec.get("report_top_n", 5)))

                input_stats = self._topology_stats(mesh)
                input_components = int(input_stats["components"])
                input_boundary_edges = int(input_stats["boundary_edges"])
                candidate_rows = []

                # Everything below is invariant across percentile pairs.  The
                # old implementation rebuilt these arrays/KD-tree, constructed
                # kept+removed Trimesh objects, and reran full topology scans
                # for every candidate.  On a ~380k-face 512 mesh that turns a
                # 5x5 threshold search into millions of Python graph operations.
                # Build the immutable search context once and keep candidates as
                # face masks until a winner needs to be exported.
                search_adjacency = np.asarray(mesh.face_adjacency, dtype=np.int64)
                search_face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
                search_boundary_faces = self._existing_boundary_faces(mesh)
                search_centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
                search_topology = self._prepare_search_topology(mesh)
                search_reference_tree = None
                if reference_points is not None and len(reference_points):
                    try:
                        from scipy.spatial import cKDTree

                        search_reference_tree = cKDTree(
                            np.asarray(reference_points, dtype=np.float64)
                        )
                    except Exception as exc:
                        print("[udf cut] reference KD-tree unavailable:", exc)

                search_t0 = perf_counter()
                search_evaluated = 0
                print(
                    "[udf cut auto search]",
                    f"item={item_index}",
                    f"grid={len(seed_percentiles)}x{len(grow_percentiles)}",
                    "mode=fast_mask_only",
                )

                seed_values = {
                    q: float(np.percentile(usable_scores, q))
                    for q in seed_percentiles
                }
                grow_values = {
                    q: float(np.percentile(usable_scores, q))
                    for q in grow_percentiles
                }

                for seed_q in seed_percentiles:
                    candidate_seed = seed_values[seed_q]
                    for grow_q in grow_percentiles:
                        candidate_grow = grow_values[grow_q]
                        if candidate_grow > candidate_seed:
                            continue

                        (
                            candidate_seed_mask,
                            candidate_grow_mask,
                            candidate_decisions,
                            candidate_remove_mask,
                            kept_stats,
                            removed_stats,
                        ) = self._evaluate_cut_candidate_fast(
                            mesh,
                            face_scores=scores,
                            usable_faces=usable,
                            seed_world=candidate_seed,
                            grow_world=candidate_grow,
                            min_faces=int(config.get("udf_cut_min_faces", 8)),
                            min_seed_faces=int(
                                config.get("udf_cut_min_seed_faces", 2)
                            ),
                            min_seed_fraction=float(
                                config.get("udf_cut_min_seed_fraction", 0.05)
                            ),
                            min_area_world2=float(
                                config.get("udf_cut_min_area_world2", 0.0)
                            ),
                            preserve_existing_boundaries=bool(
                                config.get(
                                    "udf_cut_preserve_existing_boundaries", True
                                )
                            ),
                            reference_tree=search_reference_tree,
                            reference_max_distance_world=(
                                float(config["udf_cut_reference_max_distance_world"])
                                if config.get(
                                    "udf_cut_reference_max_distance_world", None
                                ) is not None
                                else None
                            ),
                            adjacency=search_adjacency,
                            face_areas=search_face_areas,
                            existing_boundary_faces=search_boundary_faces,
                            centroids=search_centroids,
                            topology=search_topology,
                        )
                        search_evaluated += 1
                        accepted = [
                            decision
                            for decision in candidate_decisions
                            if decision.accepted
                        ]
                        ring_evidence = [
                            decision
                            for decision in accepted
                            if decision.ring_score_median is not None
                        ]
                        contrasts = [
                            float(
                                decision.score_median
                                - float(decision.ring_score_median)
                            )
                            for decision in ring_evidence
                        ]
                        ring_weight = float(
                            sum(decision.face_count for decision in ring_evidence)
                        )
                        positive_ring_weight = float(
                            sum(
                                decision.face_count
                                for decision, contrast in zip(
                                    ring_evidence, contrasts
                                )
                                if contrast > 0.0
                            )
                        )
                        positive_ring_fraction = (
                            positive_ring_weight / ring_weight
                            if ring_weight > 0.0
                            else 0.0
                        )
                        median_ring_contrast = (
                            float(np.median(contrasts)) if contrasts else None
                        )
                        removed_fraction = float(
                            int(removed_stats["faces"]) / max(len(mesh.faces), 1)
                        )
                        topology_preserved = (
                            int(kept_stats["components"]) == input_components
                        )
                        boundary_delta = max(
                            0,
                            int(kept_stats["boundary_edges"])
                            - input_boundary_edges,
                        )
                        boundary_per_removed = float(
                            boundary_delta / max(int(removed_stats["faces"]), 1)
                        )

                        eligible = (
                            len(accepted) > 0
                            and int(removed_stats["faces"]) > 0
                            and removed_fraction >= min_removed_fraction
                            and removed_fraction <= max_removed_fraction
                            and (
                                topology_preserved
                                or not require_topology_preserved
                            )
                            and median_ring_contrast is not None
                            and median_ring_contrast >= min_ring_contrast_world
                            and positive_ring_fraction
                            >= min_positive_ring_fraction
                        )
                        rejection_reasons = self._auto_candidate_rejection_reasons(
                            accepted_components=len(accepted),
                            removed_faces=int(removed_stats["faces"]),
                            removed_fraction=removed_fraction,
                            min_removed_fraction=min_removed_fraction,
                            max_removed_fraction=max_removed_fraction,
                            topology_preserved=topology_preserved,
                            require_topology_preserved=require_topology_preserved,
                            median_ring_contrast=median_ring_contrast,
                            min_ring_contrast_world=min_ring_contrast_world,
                            positive_ring_fraction=positive_ring_fraction,
                            min_positive_ring_fraction=min_positive_ring_fraction,
                        )

                        component_rejection_counts: Dict[str, int] = {}
                        for decision in candidate_decisions:
                            if decision.accepted:
                                continue
                            component_rejection_counts[decision.reason] = (
                                component_rejection_counts.get(decision.reason, 0) + 1
                            )

                        # Prefer strong local UDF evidence first.  Once a cut
                        # has good contrast against its surrounding ring, reward
                        # useful cleanup rather than always choosing the tiniest
                        # possible patch.  Penalize ragged/fragmented boundaries.
                        contrast_scale = max(abs(candidate_seed), 1.0e-8)
                        contrast_score = (
                            float(median_ring_contrast) / contrast_scale
                            if median_ring_contrast is not None
                            else -1.0
                        )
                        removal_reward = float(
                            removed_fraction / max(max_removed_fraction, 1.0e-8)
                        )
                        fragmentation_penalty = float(
                            max(int(removed_stats["components"]) - 1, 0)
                        )
                        objective = (
                            contrast_score
                            + 0.35 * removal_reward
                            - boundary_penalty * boundary_per_removed
                            - 0.05 * fragmentation_penalty
                        )

                        candidate_rows.append(
                            {
                                "seed_percentile": seed_q,
                                "grow_percentile": grow_q,
                                "seed_world": candidate_seed,
                                "grow_world": candidate_grow,
                                "seed_faces": int(np.sum(candidate_seed_mask)),
                                "grow_faces": int(np.sum(candidate_grow_mask)),
                                "removed_faces": int(removed_stats["faces"]),
                                "removed_fraction": removed_fraction,
                                "accepted_components": int(len(accepted)),
                                "after_components": int(kept_stats["components"]),
                                "after_boundary_edges": int(
                                    kept_stats["boundary_edges"]
                                ),
                                "removed_components": int(
                                    removed_stats["components"]
                                ),
                                "topology_preserved": bool(
                                    topology_preserved
                                ),
                                "positive_ring_fraction": float(
                                    positive_ring_fraction
                                ),
                                "median_ring_contrast": median_ring_contrast,
                                "boundary_delta": int(boundary_delta),
                                "objective": float(objective),
                                "eligible": bool(eligible),
                                "rejection_reasons": rejection_reasons,
                                "component_rejection_counts": component_rejection_counts,
                            }
                        )

                print(
                    "[udf cut auto search]",
                    f"item={item_index}",
                    f"evaluated={search_evaluated}",
                    f"elapsed_s={perf_counter() - search_t0:.3f}",
                )

                eligible_rows = [
                    row for row in candidate_rows if row["eligible"]
                ]
                eligible_rows.sort(
                    key=lambda row: (
                        -row["objective"],
                        -row["median_ring_contrast"],
                        -row["removed_fraction"],
                        row["after_boundary_edges"],
                    )
                )
                selected = eligible_rows[0] if eligible_rows else None

                # Diagnostic-only A/B/C comparison.  These two reference pairs
                # are evaluated with the exact same graph/component logic as
                # the current search, but they NEVER change ``selected``.
                #
                # A: empirical t5_2 reference from the earlier sweep.
                # B: the earlier P95 calibration rule.
                # C: the current auto-search result (already computed above).
                diagnostic_pairs = []

                def _diagnose_reference_pair(
                    label: str,
                    diagnostic_seed: float,
                    diagnostic_grow: float,
                ) -> Dict[str, object]:
                    (
                        diagnostic_seed_mask,
                        diagnostic_grow_mask,
                        diagnostic_decisions,
                        _diagnostic_remove_mask,
                        diagnostic_kept_stats,
                        diagnostic_removed_stats,
                    ) = self._evaluate_cut_candidate_fast(
                        mesh,
                        face_scores=scores,
                        usable_faces=usable,
                        seed_world=float(diagnostic_seed),
                        grow_world=float(diagnostic_grow),
                        min_faces=int(config.get("udf_cut_min_faces", 8)),
                        min_seed_faces=int(
                            config.get("udf_cut_min_seed_faces", 2)
                        ),
                        min_seed_fraction=float(
                            config.get("udf_cut_min_seed_fraction", 0.05)
                        ),
                        min_area_world2=float(
                            config.get("udf_cut_min_area_world2", 0.0)
                        ),
                        preserve_existing_boundaries=bool(
                            config.get(
                                "udf_cut_preserve_existing_boundaries", True
                            )
                        ),
                        reference_tree=search_reference_tree,
                        reference_max_distance_world=(
                            float(config["udf_cut_reference_max_distance_world"])
                            if config.get(
                                "udf_cut_reference_max_distance_world", None
                            ) is not None
                            else None
                        ),
                        adjacency=search_adjacency,
                        face_areas=search_face_areas,
                        existing_boundary_faces=search_boundary_faces,
                        centroids=search_centroids,
                        topology=search_topology,
                    )

                    diagnostic_accepted = [
                        decision
                        for decision in diagnostic_decisions
                        if decision.accepted
                    ]
                    diagnostic_ring = [
                        decision
                        for decision in diagnostic_accepted
                        if decision.ring_score_median is not None
                    ]
                    diagnostic_contrasts = [
                        float(
                            decision.score_median
                            - float(decision.ring_score_median)
                        )
                        for decision in diagnostic_ring
                    ]
                    diagnostic_ring_weight = float(
                        sum(decision.face_count for decision in diagnostic_ring)
                    )
                    diagnostic_positive_weight = float(
                        sum(
                            decision.face_count
                            for decision, contrast in zip(
                                diagnostic_ring, diagnostic_contrasts
                            )
                            if contrast > 0.0
                        )
                    )
                    diagnostic_positive_fraction = (
                        diagnostic_positive_weight / diagnostic_ring_weight
                        if diagnostic_ring_weight > 0.0
                        else 0.0
                    )
                    diagnostic_median_contrast = (
                        float(np.median(diagnostic_contrasts))
                        if diagnostic_contrasts
                        else None
                    )
                    diagnostic_removed_fraction = float(
                        int(diagnostic_removed_stats["faces"])
                        / max(len(mesh.faces), 1)
                    )
                    diagnostic_topology_preserved = (
                        int(diagnostic_kept_stats["components"])
                        == input_components
                    )
                    diagnostic_boundary_delta = max(
                        0,
                        int(diagnostic_kept_stats["boundary_edges"])
                        - input_boundary_edges,
                    )
                    diagnostic_rejection_reasons = (
                        self._auto_candidate_rejection_reasons(
                            accepted_components=len(diagnostic_accepted),
                            removed_faces=int(diagnostic_removed_stats["faces"]),
                            removed_fraction=diagnostic_removed_fraction,
                            min_removed_fraction=min_removed_fraction,
                            max_removed_fraction=max_removed_fraction,
                            topology_preserved=diagnostic_topology_preserved,
                            require_topology_preserved=require_topology_preserved,
                            median_ring_contrast=diagnostic_median_contrast,
                            min_ring_contrast_world=min_ring_contrast_world,
                            positive_ring_fraction=diagnostic_positive_fraction,
                            min_positive_ring_fraction=min_positive_ring_fraction,
                        )
                    )
                    diagnostic_component_rejects: Dict[str, int] = {}
                    for decision in diagnostic_decisions:
                        if decision.accepted:
                            continue
                        diagnostic_component_rejects[decision.reason] = (
                            diagnostic_component_rejects.get(decision.reason, 0)
                            + 1
                        )

                    row = {
                        "label": label,
                        "seed_world": float(diagnostic_seed),
                        "grow_world": float(diagnostic_grow),
                        "seed_faces": int(np.sum(diagnostic_seed_mask)),
                        "grow_faces": int(np.sum(diagnostic_grow_mask)),
                        "accepted_components": int(len(diagnostic_accepted)),
                        "removed_faces": int(diagnostic_removed_stats["faces"]),
                        "removed_fraction": diagnostic_removed_fraction,
                        "after_components": int(
                            diagnostic_kept_stats["components"]
                        ),
                        "boundary_delta": int(diagnostic_boundary_delta),
                        "median_ring_contrast": diagnostic_median_contrast,
                        "positive_ring_fraction": float(
                            diagnostic_positive_fraction
                        ),
                        "auto_gate_rejection_reasons": diagnostic_rejection_reasons,
                        "component_rejection_counts": diagnostic_component_rejects,
                    }
                    print(
                        "[udf cut diagnostic pair]",
                        f"item={item_index}",
                        f"label={label}",
                        f"seed={diagnostic_seed:.6g}",
                        f"grow={diagnostic_grow:.6g}",
                        f"seed_faces={row['seed_faces']}",
                        f"grow_faces={row['grow_faces']}",
                        f"accepted_components={row['accepted_components']}",
                        f"removed_pct={100.0 * diagnostic_removed_fraction:.2f}",
                        f"after_components={row['after_components']}",
                        f"boundary_delta={diagnostic_boundary_delta}",
                        "ring_contrast="
                        + (
                            "none"
                            if diagnostic_median_contrast is None
                            else f"{diagnostic_median_contrast:.6g}"
                        ),
                        f"ring_positive={diagnostic_positive_fraction:.3f}",
                        "auto_gate_rejects="
                        + (
                            "none"
                            if not diagnostic_rejection_reasons
                            else ",".join(diagnostic_rejection_reasons)
                        ),
                        f"component_rejects={diagnostic_component_rejects}",
                    )
                    return row

                diagnostic_pairs.append(
                    _diagnose_reference_pair("fixed_0.05_0.03", 0.05, 0.03)
                )
                diagnostic_p95 = float(np.percentile(usable_scores, 95.0))
                diagnostic_pairs.append(
                    _diagnose_reference_pair(
                        "p95_x_1.10_0.65",
                        1.10 * diagnostic_p95,
                        0.65 * diagnostic_p95,
                    )
                )

                # The fast search makes it cheap to inspect a wider percentile
                # grid. Report the leading candidates so we can distinguish
                # conservative UDF evidence from conservative ranking.
                if report_top_n > 0 and eligible_rows:
                    for rank, row in enumerate(eligible_rows[:report_top_n], start=1):
                        print(
                            "[udf cut auto candidate]",
                            f"item={item_index}",
                            f"rank={rank}",
                            f"seed=P{row['seed_percentile']:g}={row['seed_world']:.6g}",
                            f"grow=P{row['grow_percentile']:g}={row['grow_world']:.6g}",
                            f"removed_pct={100.0 * row['removed_fraction']:.2f}",
                            f"contrast={row['median_ring_contrast']:.6g}",
                            f"ring_positive={row['positive_ring_fraction']:.3f}",
                            f"boundary_delta={row['boundary_delta']}",
                            f"removed_components={row['removed_components']}",
                            f"objective={row['objective']:.6g}",
                        )

                    most_removed = max(
                        eligible_rows,
                        key=lambda row: (
                            row["removed_fraction"],
                            row["median_ring_contrast"],
                            -row["after_boundary_edges"],
                        ),
                    )
                    print(
                        "[udf cut auto most-removed]",
                        f"item={item_index}",
                        f"seed=P{most_removed['seed_percentile']:g}={most_removed['seed_world']:.6g}",
                        f"grow=P{most_removed['grow_percentile']:g}={most_removed['grow_world']:.6g}",
                        f"removed_pct={100.0 * most_removed['removed_fraction']:.2f}",
                        f"contrast={most_removed['median_ring_contrast']:.6g}",
                        f"ring_positive={most_removed['positive_ring_fraction']:.3f}",
                        f"boundary_delta={most_removed['boundary_delta']}",
                        f"objective={most_removed['objective']:.6g}",
                    )

                if selected is None:
                    rejection_counts: Dict[str, int] = {}
                    component_rejection_counts: Dict[str, int] = {}
                    for row in candidate_rows:
                        for reason in row["rejection_reasons"]:
                            rejection_counts[reason] = (
                                rejection_counts.get(reason, 0) + 1
                            )
                        for reason, count in row[
                            "component_rejection_counts"
                        ].items():
                            component_rejection_counts[reason] = (
                                component_rejection_counts.get(reason, 0)
                                + int(count)
                            )
                    print(
                        "[udf cut auto rejection]",
                        f"item={item_index}",
                        f"candidate_gate_counts={rejection_counts}",
                        f"component_rejection_counts={component_rejection_counts}",
                    )
                    closest_rejected = sorted(
                        candidate_rows,
                        key=lambda row: (
                            len(row["rejection_reasons"]),
                            -row["objective"],
                            -row["removed_fraction"],
                        ),
                    )[:3]
                    for rank, row in enumerate(closest_rejected, start=1):
                        print(
                            "[udf cut auto rejected-candidate]",
                            f"item={item_index}",
                            f"rank={rank}",
                            f"seed=P{row['seed_percentile']:g}={row['seed_world']:.6g}",
                            f"grow=P{row['grow_percentile']:g}={row['grow_world']:.6g}",
                            f"removed_pct={100.0 * row['removed_fraction']:.2f}",
                            f"after_components={row['after_components']}",
                            f"ring_positive={row['positive_ring_fraction']:.3f}",
                            "contrast="
                            + (
                                "none"
                                if row["median_ring_contrast"] is None
                                else f"{row['median_ring_contrast']:.6g}"
                            ),
                            f"reasons={row['rejection_reasons']}",
                            f"component_rejects={row['component_rejection_counts']}",
                        )
                    # No candidate has enough local/topological evidence.  Make
                    # the normal cut below an explicit no-op instead of falling
                    # back to one global absolute threshold.
                    score_max = float(np.max(usable_scores))
                    margin = max(1.0e-6, abs(score_max) * 1.0e-6)
                    seed_world = score_max + margin
                    grow_world = seed_world
                    print(
                        "[udf cut auto search]",
                        f"item={item_index}",
                        "selected=none",
                        "action=no_cut",
                    )
                else:
                    seed_world = float(selected["seed_world"])
                    grow_world = float(selected["grow_world"])
                    print(
                        "[udf cut auto search]",
                        f"item={item_index}",
                        f"seed=P{selected['seed_percentile']:g}={seed_world:.6g}",
                        f"grow=P{selected['grow_percentile']:g}={grow_world:.6g}",
                        f"removed={selected['removed_faces']}",
                        f"removed_pct={100.0 * selected['removed_fraction']:.2f}",
                        f"contrast={selected['median_ring_contrast']:.6g}",
                        f"ring_positive={selected['positive_ring_fraction']:.3f}",
                        f"objective={selected['objective']:.6g}",
                    )

                    if save_best_n > 0:
                        safe_key_auto = self._safe_label(accessory_key)
                        auto_prefix = f"{item_index}_{mode}_{safe_key_auto}"
                        for rank, row in enumerate(
                            eligible_rows[:save_best_n], start=1
                        ):
                            (
                                _best_seed_mask,
                                _best_grow_mask,
                                _best_decisions,
                                best_remove_mask,
                                _best_kept_stats,
                                _best_removed_stats,
                            ) = self._evaluate_cut_candidate_fast(
                                mesh,
                                face_scores=scores,
                                usable_faces=usable,
                                seed_world=float(row["seed_world"]),
                                grow_world=float(row["grow_world"]),
                                min_faces=int(
                                    config.get("udf_cut_min_faces", 8)
                                ),
                                min_seed_faces=int(
                                    config.get("udf_cut_min_seed_faces", 2)
                                ),
                                min_seed_fraction=float(
                                    config.get(
                                        "udf_cut_min_seed_fraction", 0.05
                                    )
                                ),
                                min_area_world2=float(
                                    config.get("udf_cut_min_area_world2", 0.0)
                                ),
                                preserve_existing_boundaries=bool(
                                    config.get(
                                        "udf_cut_preserve_existing_boundaries",
                                        True,
                                    )
                                ),
                                reference_tree=search_reference_tree,
                                reference_max_distance_world=(
                                    float(
                                        config[
                                            "udf_cut_reference_max_distance_world"
                                        ]
                                    )
                                    if config.get(
                                        "udf_cut_reference_max_distance_world",
                                        None,
                                    )
                                    is not None
                                    else None
                                ),
                                adjacency=search_adjacency,
                                face_areas=search_face_areas,
                                existing_boundary_faces=search_boundary_faces,
                                centroids=search_centroids,
                                topology=search_topology,
                            )
                            best_kept = self._mesh_from_face_mask(
                                mesh, ~best_remove_mask
                            )
                            best_path = op.join(
                                output_folder,
                                f"{auto_prefix}_auto_best{rank}_"
                                f"seedP{row['seed_percentile']:g}_"
                                f"growP{row['grow_percentile']:g}.ply",
                            )
                            best_kept.export(best_path)
                            row["mesh"] = best_path

                auto_threshold_report = {
                    "enabled": True,
                    "mode": "independent_percentile_search",
                    "seed_percentiles": seed_percentiles,
                    "grow_percentiles": grow_percentiles,
                    "min_removed_fraction": min_removed_fraction,
                    "max_removed_fraction": max_removed_fraction,
                    "require_topology_preserved": require_topology_preserved,
                    "min_positive_ring_fraction": min_positive_ring_fraction,
                    "min_ring_contrast_world": min_ring_contrast_world,
                    "boundary_penalty": boundary_penalty,
                    "selected": dict(selected) if selected is not None else None,
                    "candidates": candidate_rows,
                    "diagnostic_threshold_comparison": diagnostic_pairs,
                    "seed_world": seed_world,
                    "grow_world": grow_world,
                }

            # Optional threshold sweep for diagnostics/tuning.  The expensive
            # adapted-UDF query above is performed only once; every candidate
            # reuses the same per-face scores and only reruns the cheap
            # connectivity/component decision.  When configured at YAML top
            # level this applies to every adaptation item.
            sweep_config = config.get("udf_cut_sweep", None)
            if isinstance(sweep_config, dict) and bool(
                sweep_config.get("enabled", True)
            ):
                seed_values = [
                    float(v) for v in sweep_config.get(
                        "seed_values", [seed_world]
                    )
                ]
                grow_values = [
                    float(v) for v in sweep_config.get(
                        "grow_values", [grow_world]
                    )
                ]
                save_all_meshes = bool(sweep_config.get("save_meshes", False))
                save_best_n = max(
                    0, int(sweep_config.get("save_best_n", 3))
                )
                max_removed_fraction = float(
                    sweep_config.get("max_removed_fraction", 0.20)
                )
                require_topology_preserved = bool(
                    sweep_config.get("require_topology_preserved", True)
                )
                input_stats = self._topology_stats(mesh)
                input_components = int(input_stats["components"])
                sweep_rows = []
                safe_key_sweep = self._safe_label(accessory_key)
                sweep_prefix = f"{item_index}_{mode}_{safe_key_sweep}"

                for sweep_seed in seed_values:
                    for sweep_grow in grow_values:
                        if sweep_grow > sweep_seed:
                            continue
                        (
                            sweep_kept,
                            sweep_removed,
                            sweep_seed_mask,
                            sweep_grow_mask,
                            sweep_decisions,
                            _sweep_remove_mask,
                        ) = self._cut_mesh(
                            mesh,
                            face_scores=scores,
                            usable_faces=usable,
                            seed_world=sweep_seed,
                            grow_world=sweep_grow,
                            min_faces=int(config.get("udf_cut_min_faces", 8)),
                            min_seed_faces=int(
                                config.get("udf_cut_min_seed_faces", 2)
                            ),
                            min_seed_fraction=float(
                                config.get("udf_cut_min_seed_fraction", 0.05)
                            ),
                            min_area_world2=float(
                                config.get("udf_cut_min_area_world2", 0.0)
                            ),
                            preserve_existing_boundaries=bool(
                                config.get(
                                    "udf_cut_preserve_existing_boundaries", True
                                )
                            ),
                            reference_points=reference_points,
                            reference_max_distance_world=(
                                float(config["udf_cut_reference_max_distance_world"])
                                if config.get(
                                    "udf_cut_reference_max_distance_world", None
                                ) is not None
                                else None
                            ),
                        )

                        kept_stats = self._topology_stats(sweep_kept)
                        removed_stats = self._topology_stats(sweep_removed)
                        accepted_components = sum(
                            1 for decision in sweep_decisions if decision.accepted
                        )
                        removed_fraction = float(
                            len(sweep_removed.faces) / max(len(mesh.faces), 1)
                        )
                        topology_preserved = (
                            int(kept_stats["components"]) == input_components
                        )
                        eligible = (
                            accepted_components > 0
                            and len(sweep_removed.faces) > 0
                            and removed_fraction <= max_removed_fraction
                            and (
                                topology_preserved
                                or not require_topology_preserved
                            )
                        )
                        row = {
                            "seed_world": sweep_seed,
                            "grow_world": sweep_grow,
                            "seed_faces": int(np.sum(sweep_seed_mask)),
                            "grow_faces": int(np.sum(sweep_grow_mask)),
                            "removed_faces": int(len(sweep_removed.faces)),
                            "removed_fraction": removed_fraction,
                            "accepted_components": int(accepted_components),
                            "after_faces": int(len(sweep_kept.faces)),
                            "after_components": int(kept_stats["components"]),
                            "after_boundary_edges": int(
                                kept_stats["boundary_edges"]
                            ),
                            "removed_components": int(
                                removed_stats["components"]
                            ),
                            "topology_preserved": bool(topology_preserved),
                            "eligible": bool(eligible),
                        }

                        seed_tag = (
                            f"{sweep_seed:.4f}".rstrip("0").rstrip(".")
                            .replace("-", "m")
                            .replace(".", "p")
                        )
                        grow_tag = (
                            f"{sweep_grow:.4f}".rstrip("0").rstrip(".")
                            .replace("-", "m")
                            .replace(".", "p")
                        )
                        if save_all_meshes:
                            candidate_path = op.join(
                                output_folder,
                                f"{sweep_prefix}_sweep_seed{seed_tag}_grow{grow_tag}.ply",
                            )
                            sweep_kept.export(candidate_path)
                            row["mesh"] = candidate_path
                        sweep_rows.append(row)

                # Prefer a topology-preserving, non-empty cut and among those
                # remove as little as possible.  Boundary complexity is the
                # tie-breaker.  This is only a diagnostic recommendation, not
                # a production guarantee that the removed patch is semantic.
                eligible_rows = [row for row in sweep_rows if row["eligible"]]
                eligible_rows.sort(
                    key=lambda row: (
                        row["removed_fraction"],
                        row["after_boundary_edges"],
                        -row["grow_world"],
                        row["seed_world"],
                    )
                )
                recommended = eligible_rows[0] if eligible_rows else None

                # Save only the best few candidates by default.  This avoids
                # hundreds of 512-resolution PLYs when sweeping all items.
                if save_best_n > 0:
                    for rank, row in enumerate(eligible_rows[:save_best_n], 1):
                        (
                            best_kept,
                            _best_removed,
                            _best_seed_mask,
                            _best_grow_mask,
                            _best_decisions,
                            _best_remove_mask,
                        ) = self._cut_mesh(
                            mesh,
                            face_scores=scores,
                            usable_faces=usable,
                            seed_world=float(row["seed_world"]),
                            grow_world=float(row["grow_world"]),
                            min_faces=int(config.get("udf_cut_min_faces", 8)),
                            min_seed_faces=int(
                                config.get("udf_cut_min_seed_faces", 2)
                            ),
                            min_seed_fraction=float(
                                config.get("udf_cut_min_seed_fraction", 0.05)
                            ),
                            min_area_world2=float(
                                config.get("udf_cut_min_area_world2", 0.0)
                            ),
                            preserve_existing_boundaries=bool(
                                config.get(
                                    "udf_cut_preserve_existing_boundaries", True
                                )
                            ),
                            reference_points=reference_points,
                            reference_max_distance_world=(
                                float(config["udf_cut_reference_max_distance_world"])
                                if config.get(
                                    "udf_cut_reference_max_distance_world", None
                                ) is not None
                                else None
                            ),
                        )
                        best_path = op.join(
                            output_folder,
                            f"{sweep_prefix}_sweep_best{rank}_"
                            f"seed{str(row['seed_world']).replace('.', 'p')}_"
                            f"grow{str(row['grow_world']).replace('.', 'p')}.ply",
                        )
                        best_kept.export(best_path)
                        row["best_rank"] = rank
                        row["best_mesh"] = best_path

                # Keep the complete candidate table deterministic and easy to
                # inspect after the ranked candidates have been selected.
                sweep_rows.sort(
                    key=lambda row: (
                        not row["eligible"],
                        row["removed_fraction"],
                        row["after_boundary_edges"],
                        row["seed_world"],
                        row["grow_world"],
                    )
                )
                if recommended is not None:
                    recommended = dict(recommended)

                sweep_report_path = op.join(
                    output_folder, f"{sweep_prefix}_udf_cut_sweep.json"
                )
                sweep_report = {
                    "item_index": item_index,
                    "name": item.get("name"),
                    "target_key": target_key,
                    "accessory_key": accessory_key,
                    "input_faces": int(len(mesh.faces)),
                    "input_topology": input_stats,
                    "score_percentiles": score_percentiles,
                    "selection": {
                        "require_topology_preserved": require_topology_preserved,
                        "max_removed_fraction": max_removed_fraction,
                        "recommended": recommended,
                    },
                    "candidates": sweep_rows,
                }
                with open(sweep_report_path, "w", encoding="utf-8") as handle:
                    json.dump(sweep_report, handle, indent=2)

                summary_row = {
                    "item_index": item_index,
                    "name": item.get("name"),
                    "target_key": target_key,
                    "accessory_key": accessory_key,
                    "input_faces": int(len(mesh.faces)),
                    "input_components": input_components,
                    "score_percentiles": score_percentiles,
                    "recommended": recommended,
                    "report": sweep_report_path,
                }
                all_sweep_summaries.append(summary_row)

                print(
                    "[udf cut sweep]",
                    f"item={item_index}",
                    f"candidates={len(sweep_rows)}",
                    f"eligible={len(eligible_rows)}",
                    f"report={sweep_report_path}",
                )
                if recommended is None:
                    print(
                        "[udf cut sweep recommended]",
                        f"item={item_index}",
                        "NONE",
                    )
                else:
                    print(
                        "[udf cut sweep recommended]",
                        f"item={item_index}",
                        f"seed={recommended['seed_world']:.6g}",
                        f"grow={recommended['grow_world']:.6g}",
                        f"removed={recommended['removed_faces']}",
                        f"removed_pct={100.0 * recommended['removed_fraction']:.2f}",
                        f"components={recommended['after_components']}",
                        f"boundary_edges={recommended['after_boundary_edges']}",
                    )
            preserve_existing_boundaries = bool(
                config.get("udf_cut_preserve_existing_boundaries", True)
            )
            reference_max_distance = config.get(
                "udf_cut_reference_max_distance_world", None
            )
            if reference_max_distance is not None:
                reference_max_distance = float(reference_max_distance)

            (
                kept,
                removed,
                seed_mask,
                grow_mask,
                decisions,
                remove_face_mask,
            ) = self._cut_mesh(
                mesh,
                face_scores=scores,
                usable_faces=usable,
                seed_world=seed_world,
                grow_world=grow_world,
                min_faces=int(config.get("udf_cut_min_faces", 8)),
                min_seed_faces=int(config.get("udf_cut_min_seed_faces", 2)),
                min_seed_fraction=float(
                    config.get("udf_cut_min_seed_fraction", 0.05)
                ),
                min_area_world2=float(
                    config.get("udf_cut_min_area_world2", 0.0)
                ),
                preserve_existing_boundaries=preserve_existing_boundaries,
                reference_points=reference_points,
                reference_max_distance_world=reference_max_distance,
            )

            if combined_direct_enabled:
                combined_direct_owners.append(
                    {
                        "item_index": int(item_index),
                        "target_key": target_key,
                        "accessory_key": accessory_key,
                        "avatar_curve": avatar_curve,
                        "adapt_arg": dict(adapt_arg),
                        "seed_world": float(seed_world),
                        "grow_world": float(grow_world),
                        # Ownership uses the original individual SDF surface,
                        # not the cut mesh.  This prevents a deleted patch from
                        # making its own owner disappear before final scoring.
                        "ownership_points": np.concatenate(
                            [
                                np.asarray(mesh.vertices, dtype=np.float64),
                                np.asarray(mesh.triangles_center, dtype=np.float64),
                            ],
                            axis=0,
                        ),
                        "individual_query_usable": True,
                    }
                )

            whole_face_kept = kept.copy()
            subtriangle_enabled = bool(config.get("udf_cut_subtriangle", False))
            subtriangle_report = None
            vertex_values = None
            vertex_valid = None
            if subtriangle_enabled and np.any(remove_face_mask):
                vertex_values, vertex_valid = self._query_vertex_values(
                    mesh,
                    avatar_curve=avatar_curve,
                    adapt_arg=adapt_arg,
                    accessory_key=accessory_key,
                    model_batch_size=model_batch_size,
                    query_batch_size=query_batch_size,
                    far_world=far_world,
                )
                subtriangle_threshold = config.get(
                    "udf_cut_subtriangle_threshold_world", None
                )
                if subtriangle_threshold is None:
                    subtriangle_threshold = grow_world
                subtriangle_threshold = float(subtriangle_threshold)
                scalar_smooth_enabled = bool(
                    config.get(
                        "udf_cut_subtriangle_scalar_smooth", False
                    )
                )
                kept, removed, subtriangle_report = clip_accepted_udf_components(
                    mesh,
                    accepted_face_mask=remove_face_mask,
                    vertex_values=vertex_values,
                    vertex_valid=vertex_valid,
                    centroid_values=sample_values[:, 0],
                    centroid_valid=sample_valid[:, 0],
                    threshold_world=subtriangle_threshold,
                    expansion_rings=int(
                        config.get("udf_cut_subtriangle_expansion_rings", 1)
                    ),
                    epsilon=float(
                        config.get("udf_cut_subtriangle_epsilon", 1e-10)
                    ),
                    min_area_world2=float(
                        config.get(
                            "udf_cut_subtriangle_min_area_world2", 1e-14
                        )
                    ),
                    scalar_smooth_rings=(
                        int(
                            config.get(
                                "udf_cut_subtriangle_scalar_smooth_rings", 2
                            )
                        )
                        if scalar_smooth_enabled
                        else 0
                    ),
                    scalar_smooth_iterations=(
                        int(
                            config.get(
                                "udf_cut_subtriangle_scalar_smooth_iterations",
                                3,
                            )
                        )
                        if scalar_smooth_enabled
                        else 0
                    ),
                    scalar_smooth_alpha=float(
                        config.get(
                            "udf_cut_subtriangle_scalar_smooth_alpha", 0.35
                        )
                    ),
                )
                print(
                    "[udf cut subtriangle]",
                    f"threshold={subtriangle_threshold}",
                    f"accepted_faces={subtriangle_report['accepted_faces']}",
                    f"active_faces={subtriangle_report['active_faces']}",
                    f"mixed_faces={subtriangle_report['mixed_faces']}",
                    f"inserted_vertices={subtriangle_report['inserted_vertices']}",
                    f"unresolved_crossings={subtriangle_report['unresolved_active_boundary_crossings']}",
                    f"scalar_smooth={subtriangle_report['scalar_smoothing_enabled']}",
                    f"scalar_changed={subtriangle_report['scalar_smooth_changed_vertices']}",
                    f"scalar_flips={subtriangle_report['scalar_smooth_threshold_flips']}",
                    f"scalar_max_delta={subtriangle_report['scalar_smooth_max_abs_delta']:.6g}",
                )

            kept_before_fragment_cleanup = kept.copy()
            fragment_min_faces = int(
                config.get("udf_cut_min_kept_component_faces", 20)
            )
            fragment_min_fraction = float(
                config.get("udf_cut_min_kept_component_fraction", 0.001)
            )
            kept, fragment_removed, fragment_cleanup_report = (
                self._cleanup_tiny_vertex_components(
                    kept,
                    min_faces=fragment_min_faces,
                    min_fraction_of_largest=fragment_min_fraction,
                )
            )
            print(
                "[udf cut fragment cleanup]",
                f"item={item_index}",
                f"min_faces={fragment_cleanup_report['effective_min_faces']}",
                f"base_min_faces={fragment_min_faces}",
                f"fraction={fragment_min_fraction:.6g}",
                f"largest_faces={fragment_cleanup_report['largest_component_faces']}",
                f"components={fragment_cleanup_report['before']['components']}"
                f"->{fragment_cleanup_report['after']['components']}",
                f"removed_components={fragment_cleanup_report['removed_components']}",
                f"removed_faces={fragment_cleanup_report['removed_faces']}",
                f"faces_top10={fragment_cleanup_report['component_face_counts'][:10]}",
            )

            kept_raw = kept.copy()
            cleanup_enabled = bool(
                config.get("udf_cut_cleanup_boundary", False)
            )
            cleanup_report = None
            boundary_before_cloud = None
            boundary_after_cloud = None
            if cleanup_enabled:
                boundary_before_cloud = boundary_point_cloud(kept_raw)
                kept, cleanup_report = cleanup_cut_boundary(
                    kept_raw,
                    **self._boundary_cleanup_kwargs(config),
                )
                boundary_after_cloud = boundary_point_cloud(kept)
                print(
                    "[udf cut boundary cleanup]",
                    f"filled={sum(1 for item in cleanup_report['filled_loops'] if item.get('filled'))}",
                    f"strip_rebuilt={sum(1 for item in cleanup_report['strip_rebuild_loops'] if item.get('accepted'))}",
                    f"splined={sum(1 for item in cleanup_report['spline_loops'] if item.get('accepted'))}",
                    f"smoothed={len(cleanup_report['smoothed_loops'])}",
                    f"boundary_loops_before={len(cleanup_report['boundary_before'])}",
                    f"boundary_loops_after={len(cleanup_report['boundary_after'])}",
                )

            if combined_transfer_enabled:
                removed_reference = removed.copy()
                if len(fragment_removed.faces):
                    removed_reference = trimesh.util.concatenate(
                        [removed_reference, fragment_removed.copy()]
                    )
                combined_removed_references.append(removed_reference)
                combined_kept_references.append(kept_raw.copy())

            safe_key = self._safe_label(accessory_key)
            prefix = f"{item_index}_{mode}_{safe_key}"
            before_path = op.join(output_folder, f"{prefix}_mc_before_udf_cut.ply")
            seed_path = op.join(output_folder, f"{prefix}_udf_cut_seed_faces.ply")
            grow_path = op.join(output_folder, f"{prefix}_udf_cut_grow_faces.ply")
            removed_path = op.join(output_folder, f"{prefix}_udf_cut_removed_caps.ply")
            after_path = op.join(output_folder, f"{prefix}_mc_after_udf_cut.ply")
            whole_face_after_path = (
                op.join(
                    output_folder,
                    f"{prefix}_mc_after_udf_cut_whole_face.ply",
                )
                if subtriangle_enabled
                else None
            )
            raw_after_path = (
                op.join(output_folder, f"{prefix}_mc_after_udf_cut_raw.ply")
                if cleanup_enabled
                else None
            )
            boundary_before_path = (
                op.join(output_folder, f"{prefix}_udf_cut_boundary_before.ply")
                if cleanup_enabled
                else None
            )
            boundary_after_path = (
                op.join(output_folder, f"{prefix}_udf_cut_boundary_after.ply")
                if cleanup_enabled
                else None
            )
            npz_path = op.join(output_folder, f"{prefix}_udf_cut_face_scores.npz")
            report_path = op.join(output_folder, f"{prefix}_udf_cut_report.json")

            if write_debug_outputs:
                mesh.export(before_path)
                self._mesh_from_face_mask(mesh, seed_mask).export(seed_path)
                self._mesh_from_face_mask(mesh, grow_mask).export(grow_path)
                removed.export(removed_path)
                if subtriangle_enabled:
                    whole_face_kept.export(whole_face_after_path)
                if cleanup_enabled:
                    kept_raw.export(raw_after_path)
                    if len(boundary_before_cloud.vertices):
                        boundary_before_cloud.export(boundary_before_path)
                    else:
                        boundary_before_path = None
                    if len(boundary_after_cloud.vertices):
                        boundary_after_cloud.export(boundary_after_path)
                    else:
                        boundary_after_path = None
                kept.export(after_path)
                np.savez_compressed(
                    npz_path,
                    face_scores=scores,
                    usable_faces=usable,
                    sample_values=sample_values,
                    sample_valid=sample_valid,
                    seed_mask=seed_mask,
                    grow_mask=grow_mask,
                    remove_face_mask=remove_face_mask,
                    vertex_values=(
                        vertex_values
                        if vertex_values is not None
                        else np.zeros((0,), dtype=np.float64)
                    ),
                    vertex_valid=(
                        vertex_valid
                        if vertex_valid is not None
                        else np.zeros((0,), dtype=bool)
                    ),
                )
            else:
                before_path = None
                seed_path = None
                grow_path = None
                removed_path = None
                whole_face_after_path = None
                raw_after_path = None
                boundary_before_path = None
                boundary_after_path = None
                after_path = None
                npz_path = None

            report = {
                "mc_input": mc_path,
                "shared_snug_field": shared_snug_path,
                "nsdudf_reference": reference_path,
                "target_key": target_key,
                "accessory_key": accessory_key,
                "parameters": {
                    "seed_world": seed_world,
                    "grow_world": grow_world,
                    "min_faces": int(config.get("udf_cut_min_faces", 8)),
                    "min_seed_faces": int(
                        config.get("udf_cut_min_seed_faces", 2)
                    ),
                    "min_seed_fraction": float(
                        config.get("udf_cut_min_seed_fraction", 0.05)
                    ),
                    "min_area_world2": float(
                        config.get("udf_cut_min_area_world2", 0.0)
                    ),
                    "preserve_existing_boundaries": preserve_existing_boundaries,
                    "reference_max_distance_world": reference_max_distance,
                    "auto_thresholds": auto_threshold_report,
                    "subtriangle": subtriangle_enabled,
                    "subtriangle_threshold_world": (
                        None
                        if subtriangle_report is None
                        else subtriangle_report["threshold_world"]
                    ),
                    "subtriangle_expansion_rings": int(
                        config.get("udf_cut_subtriangle_expansion_rings", 1)
                    ),
                    "subtriangle_scalar_smooth": bool(
                        config.get(
                            "udf_cut_subtriangle_scalar_smooth", False
                        )
                    ),
                    "subtriangle_scalar_smooth_rings": int(
                        config.get(
                            "udf_cut_subtriangle_scalar_smooth_rings", 2
                        )
                    ),
                    "subtriangle_scalar_smooth_iterations": int(
                        config.get(
                            "udf_cut_subtriangle_scalar_smooth_iterations", 3
                        )
                    ),
                    "subtriangle_scalar_smooth_alpha": float(
                        config.get(
                            "udf_cut_subtriangle_scalar_smooth_alpha", 0.35
                        )
                    ),
                },
                "face_query": {
                    "faces": int(len(mesh.faces)),
                    "usable_faces": int(np.sum(usable)),
                    "seed_faces": int(np.sum(seed_mask)),
                    "grow_faces": int(np.sum(grow_mask)),
                    "score_percentiles": score_percentiles,
                },
                "before": self._topology_stats(mesh),
                "removed": self._topology_stats(removed),
                "whole_face_after": self._topology_stats(whole_face_kept),
                "after_raw": self._topology_stats(kept_raw),
                "after": self._topology_stats(kept),
                "subtriangle_cut": subtriangle_report,
                "after_before_fragment_cleanup": self._topology_stats(kept_before_fragment_cleanup),
                "fragment_removed": self._topology_stats(fragment_removed),
                "fragment_cleanup": fragment_cleanup_report,
                "metric_calibration": metric_calibration_report,
                "boundary_cleanup": cleanup_report,
                "components": [decision.as_dict() for decision in decisions],
                "outputs": {
                    "before": before_path,
                    "seed_faces": seed_path,
                    "grow_faces": grow_path,
                    "removed_caps": removed_path,
                    "whole_face_after": whole_face_after_path,
                    "after_raw": raw_after_path,
                    "boundary_before": boundary_before_path,
                    "boundary_after": boundary_after_path,
                    "after": after_path,
                    "face_scores": npz_path,
                },
            }
            with open(report_path, "w", encoding="utf-8") as handle_out:
                json.dump(report, handle_out, indent=2)

            print(
                "[udf cut result]",
                f"usable={int(np.sum(usable))}/{len(mesh.faces)}",
                f"seed={int(np.sum(seed_mask))}",
                f"grow={int(np.sum(grow_mask))}",
                f"removed={len(removed.faces)}",
                f"before={report['before']}",
                f"after={report['after']}",
            )
            if after_path is not None:
                print("[udf cut saved]", after_path)

        if all_sweep_summaries:
            all_sweep_report_path = op.join(
                output_folder, "udf_cut_sweep_all.json"
            )
            with open(all_sweep_report_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "items": all_sweep_summaries,
                        "count": len(all_sweep_summaries),
                    },
                    handle,
                    indent=2,
                )
            print(
                "[udf cut sweep all]",
                f"items={len(all_sweep_summaries)}",
                f"report={all_sweep_report_path}",
            )

        if rig_parts_plan is not None:
            transfer_udf_cut_root_leaves(
                plan=rig_parts_plan,
                mc_parts_dir=str(rig_parts_spec),
                root_path=root_path,
                output_folder=output_folder,
                removed_references=combined_removed_references,
                kept_references=combined_kept_references,
                config=extraction_config,
                cleanup_fn=cleanup_cut_boundary,
                cleanup_kwargs=self._boundary_cleanup_kwargs(extraction_config),
            )
        elif combined_transfer_enabled or combined_direct_enabled:
            first_item = adaptation_items[0]
            combined_path = self._resolve_path_spec(
                str(combined_mc_spec),
                root_path=root_path,
                item_index=0,
                mode=str(first_item.get("mode", "direct")),
                accessory_key=str(first_item["accessory_key"]),
                target_key=str(first_item["target_key"]),
            )
            combined_mesh = trimesh.load(
                combined_path, process=False, force="mesh"
            )
            if (
                not isinstance(combined_mesh, trimesh.Trimesh)
                or len(combined_mesh.faces) == 0
            ):
                raise ValueError(
                    f"Combined MC input is empty or not a triangle mesh: {combined_path}"
                )

            if combined_direct_enabled:
                print(
                    "[udf cut combined direct]",
                    f"combined_mc={combined_path}",
                    f"owners={len(combined_direct_owners)}",
                )
                (
                    combined_raw,
                    combined_removed,
                    combined_direct_report,
                    combined_fused_evidence,
                ) = self._direct_udf_cut_combined_mesh(
                    combined_mesh,
                    owners=combined_direct_owners,
                    config=extraction_config,
                    model_batch_size=model_batch_size,
                    query_batch_size=query_batch_size,
                    far_world=far_world,
                )
                combined_method_report = {
                    "direct_udf": combined_direct_report
                }
                removed_output_name = "combined_udf_direct_removed.ply"
                before_output_name = "combined_mc_before_udf_direct.ply"
            else:
                print(
                    "[udf cut combined transfer]",
                    f"combined_mc={combined_path}",
                    f"removed_refs={len(combined_removed_references)}",
                    f"kept_refs={len(combined_kept_references)}",
                )
                combined_raw, combined_removed, combined_transfer_report = (
                    transfer_udf_cut_to_combined_mesh(
                        combined_mesh,
                        removed_reference_meshes=combined_removed_references,
                        kept_reference_meshes=combined_kept_references,
                        radius_edge_fraction=float(
                            extraction_config.get(
                                "udf_cut_combined_transfer_radius_edges", 2.0
                            )
                        ),
                        seed_advantage_edge_fraction=float(
                            extraction_config.get(
                                "udf_cut_combined_transfer_seed_advantage_edges",
                                0.30,
                            )
                        ),
                        grow_advantage_edge_fraction=float(
                            extraction_config.get(
                                "udf_cut_combined_transfer_grow_advantage_edges",
                                0.0,
                            )
                        ),
                        min_faces=int(
                            extraction_config.get(
                                "udf_cut_combined_transfer_min_faces", 8
                            )
                        ),
                        min_seed_faces=int(
                            extraction_config.get(
                                "udf_cut_combined_transfer_min_seed_faces", 2
                            )
                        ),
                        min_seed_fraction=float(
                            extraction_config.get(
                                "udf_cut_combined_transfer_min_seed_fraction", 0.05
                            )
                        ),
                        min_valid_samples=int(
                            extraction_config.get(
                                "udf_cut_combined_transfer_min_valid_samples", 2
                            )
                        ),
                    )
                )
                combined_method_report = {
                    "transfer": combined_transfer_report
                }
                combined_fused_evidence = None
                removed_output_name = "combined_udf_transfer_removed.ply"
                before_output_name = "combined_mc_before_udf_transfer.ply"

            combined_cleanup_report = None
            combined_final = combined_raw
            if bool(extraction_config.get("udf_cut_cleanup_boundary", False)):
                combined_final, combined_cleanup_report = cleanup_cut_boundary(
                    combined_raw,
                    **self._boundary_cleanup_kwargs(extraction_config),
                )

            combined_before_path = op.join(output_folder, before_output_name)
            combined_removed_path = op.join(
                output_folder, removed_output_name
            )
            combined_raw_path = op.join(
                output_folder, "combined_mc_after_udf_cut_raw.ply"
            )
            combined_after_path = op.join(
                output_folder, "combined_mc_after_udf_cut.ply"
            )
            combined_report_path = op.join(
                output_folder, "combined_udf_cut_report.json"
            )
            combined_evidence_path = (
                op.join(output_folder, "combined_udf_direct_evidence.npz")
                if combined_direct_enabled and write_debug_outputs
                else None
            )

            if write_debug_outputs:
                combined_mesh.export(combined_before_path)
                combined_removed.export(combined_removed_path)
                combined_raw.export(combined_raw_path)
                if combined_evidence_path is not None:
                    np.savez_compressed(
                        combined_evidence_path,
                        fused_evidence=combined_fused_evidence,
                    )
            else:
                combined_before_path = None
                combined_removed_path = None
                combined_raw_path = None
            # The final adaptation is always written.
            combined_final.export(combined_after_path)
            with open(combined_report_path, "w", encoding="utf-8") as handle_out:
                json.dump(
                    {
                        "combined_mc_input": combined_path,
                        "mode": combined_mode,
                        "before": self._topology_stats(combined_mesh),
                        "after_raw": self._topology_stats(combined_raw),
                        "after": self._topology_stats(combined_final),
                        **combined_method_report,
                        "boundary_cleanup": combined_cleanup_report,
                        "outputs": {
                            "before": combined_before_path,
                            "removed": combined_removed_path,
                            "after_raw": combined_raw_path,
                            "after": combined_after_path,
                            "direct_evidence": combined_evidence_path,
                        },
                    },
                    handle_out,
                    indent=2,
                )

            print(
                "[udf cut combined result]",
                f"mode={combined_mode}",
                f"removed_faces={len(combined_removed.faces)}",
                f"before={self._topology_stats(combined_mesh)}",
                f"after={self._topology_stats(combined_final)}",
            )
            print("[udf cut combined saved]", combined_after_path)
