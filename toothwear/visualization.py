from typing import List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import open3d
import trimesh
from scipy.spatial.transform import Rotation
from PIL import Image
import io

from toothwear.statistics import WEAR_THRESHOLD_MM
from toothwear.teeth import DentalMesh, palette


def _draw_colorbar(figsize=(1.5, 6), dpi=100):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colorbar import ColorbarBase
        from matplotlib.colors import Normalize, ListedColormap
    except ImportError:
        return None

    values = np.linspace(-0.25, 0.25, 1000)
    colors = distances_to_colors(values)
    cmap = ListedColormap(colors)

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.3, 0.05, 0.4, 0.9])

    norm = Normalize(vmin=-0.2, vmax=0.2)
    cb = ColorbarBase(ax, cmap=cmap, norm=norm, orientation='vertical',
                       ticks=[-0.2, -0.1, -0.02, 0, 0.02, 0.1, 0.2])
    cb.ax.set_yticklabels(['-0.2', '-0.1', '-0.02', '0', '0.02', '0.1', '0.2'])
    cb.ax.set_ylabel('Signed distance (mm)', fontsize=9, labelpad=2)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)

    w, h = fig.canvas.get_width_height()
    buf = buf.reshape(h, w, 4)
    buf = buf[:, :, 1:]
    return buf


def _save_png(o3d_meshes, filepath, with_colorbar=False, label=None):
    tmeshes = []
    for m in o3d_meshes:
        verts = np.asarray(m.vertices)
        faces = np.asarray(m.triangles)
        colors = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
        tmeshes.append(trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors))

    scene = trimesh.Scene(tmeshes)

    all_verts = np.concatenate([np.asarray(m.vertices) for m in o3d_meshes])
    center = all_verts.mean(axis=0)
    extent = all_verts.ptp(axis=0).max()
    distance = extent * 1.5 if extent > 0 else 1.0
    scene.set_camera(distance=distance, center=center)

    data = scene.save_image(resolution=[1024, 768])
    scene_img = Image.open(io.BytesIO(data))

    if with_colorbar:
        cb_arr = _draw_colorbar()
        if cb_arr is not None:
            cb_img = Image.fromarray(cb_arr)
            combined = Image.new('RGB', (scene_img.width + cb_img.width, max(scene_img.height, cb_img.height)), (255, 255, 255))
            combined.paste(scene_img, (0, 0))
            combined.paste(cb_img, (scene_img.width, 0))
            out_img = combined
        else:
            out_img = scene_img
    else:
        out_img = scene_img

    if label:
        from PIL import ImageDraw
        draw = ImageDraw.Draw(out_img)
        text_x = 10
        text_y = out_img.height - 20
        draw.ellipse([text_x, text_y, text_x + 10, text_y + 10], fill=(255, 0, 255))
        draw.text((text_x + 16, text_y - 2), label, fill=(0, 0, 0))

    out_img.save(filepath)


def draw_meshes(
    *dental_meshes: List[Union[DentalMesh, open3d.geometry.TriangleMesh]],
    color: bool=True,
    output_dir: Optional[Path] = None,
    filename: Optional[str] = None
) -> None:
    o3d_meshes = []
    for mesh in dental_meshes:
        if isinstance(mesh, open3d.geometry.TriangleMesh):
            o3d_mesh = mesh
        else:
            o3d_mesh = mesh.to_open3d_triangle_mesh(colors=color)
        o3d_meshes.append(o3d_mesh)

    if output_dir and filename:
        if not filename.endswith('.png'):
            filename += '.png'
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = str(output_dir / filename)
        _save_png(o3d_meshes, filepath)
    else:
        open3d.visualization.draw_geometries(o3d_meshes)


def draw_correspondences(
    reference: DentalMesh,
    test: DentalMesh,
    output_dir: Optional[Path] = None,
    filename: Optional[str] = None,
) -> None:
    centroids = np.concatenate((
        np.stack(list(reference.centroids.values())) - reference.centroid,
        np.stack(list(test.centroids.values())) - test.centroid,
    ))
    o3d_pcd = open3d.geometry.PointCloud(
        points=open3d.utility.Vector3dVector(centroids),
    )
    colors = palette[np.arange(len(reference.unique_labels))] / 255
    o3d_pcd.colors = open3d.utility.Vector3dVector(
        np.concatenate((colors, colors)),
    )

    n_ref = len(reference.centroids)
    n_test = len(test.centroids)
    n = min(len(reference.centroids), len(test.centroids))

    lines = np.column_stack((np.arange(n), np.arange(n)))
    o3d_ls = open3d.geometry.LineSet(
        points=open3d.utility.Vector3dVector(centroids),
        lines=open3d.utility.Vector2iVector(lines)
    )

    o3d_meshes = []
    for vector in (
        [0, 1, 0], [1, 0, 0], [0, 0, 1],
    ):
        o3dt_ls = open3d.t.geometry.LineSet.from_legacy(o3d_ls)
        o3dt_mesh = o3dt_ls.extrude_linear(vector)
        o3d_meshes.append(o3dt_mesh.to_legacy())

    geometries = [o3d_pcd]

    if output_dir and filename:
        if not filename.endswith(".png"):
            filename += ".png"

        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / filename

        all_geoms = []

        # render centroids as spheres
        for point, color in zip(
            np.asarray(o3d_pcd.points),
            np.asarray(o3d_pcd.colors),
        ):
            sphere = trimesh.creation.icosphere(radius=0.5)
            sphere.visual.vertex_colors = (color * 255).astype(np.uint8)
            sphere.apply_translation(point)
            all_geoms.append(sphere)

        scene = trimesh.Scene(all_geoms)

        pts = np.asarray(o3d_pcd.points)
        center = pts.mean(axis=0)
        extent = np.ptp(pts, axis=0).max()

        scene.set_camera(
            center=center,
            distance=max(extent * 3, 50),
        )

        png = scene.save_image(resolution=(1024, 768))

        with open(filepath, "wb") as f:
            f.write(png)
    else:
        open3d.visualization.draw_geometries(geometries)


def distances_to_colors(
    distances: NDArray[np.float32],
    nominal: Tuple[float, float]=(-WEAR_THRESHOLD_MM, WEAR_THRESHOLD_MM),
    critical: Tuple[float, float]=(-0.2, 0.2),
    n_segments: int=21,
) -> NDArray[np.float32]:
    assert n_segments % 2 == 1, f'n_segments must be odd, got {n_segments}.'

    n_segments = n_segments // 2 - 1

    distances = distances.copy()
    nom_mask = (nominal[0] <= distances) & (distances <= nominal[1])
    distances[~nom_mask] -= np.where(
        np.sign(distances[~nom_mask]) < 0, nominal[0], nominal[1],
    )
    distances[nom_mask] = 0

    critical = (critical[0] - nominal[0], critical[1] - nominal[1])
    mask = (critical[0] <= distances) & (distances <= critical[1])
    distances[~mask] = np.sign(distances[~mask]) * np.inf
    distances[mask] = (distances[mask] - critical[0]) / (critical[1] - critical[0])
    distances[mask] = 2 * distances[mask] - 1

    distances[mask] = distances[mask] * n_segments
    distances[mask] = np.trunc(distances[mask])
    distances[mask] = distances[mask].clip(1 - n_segments, n_segments - 1)
    distances[mask] = distances[mask] / n_segments

    colors = np.empty((distances.shape[0], 3))

    colors[np.isnan(distances)] = [0.2, 0.2, 0.2]

    colors[distances >= 0, 0] = 1
    colors[distances >= 0, 1] = 1 - distances[distances >= 0]
    colors[distances >= 0, 2] = 0

    colors[distances <= 0, 0] = 0
    colors[distances <= 0, 1] = 1 + distances[distances <= 0]
    colors[distances <= 0, 2] = 1

    colors[nom_mask] = [0.0, 1.0, 0.0]

    colors[np.isposinf(distances)] = [0.8, 0.0, 0.0]
    colors[np.isneginf(distances)] = [0.0, 0.0, 0.5]

    return colors


def draw_heatmap(
    reference: DentalMesh,
    test: DentalMesh,
    mask: Optional[NDArray[np.bool_]]=None,
    verbose: bool=False,
    return_max: bool=False,
    output_dir: Optional[Path] = None,
    filename: Optional[str] = None,
    highlight_idx: int = -1,
    label: Optional[str] = None,
) -> Union[
    open3d.geometry.TriangleMesh,
    Tuple[open3d.geometry.TriangleMesh, dict]
]:
    distances = reference.signed_distances(test, ignore_border=False)
    colors = distances_to_colors(distances)

    if mask is not None:
        reference = reference[mask]
        colors = colors[mask]

    out = reference.to_open3d_triangle_mesh()
    out.vertex_colors = open3d.utility.Vector3dVector(colors)

    if highlight_idx >= 0:
        colors = np.asarray(out.vertex_colors).copy()
        colors[highlight_idx] = [1.0, 0.0, 1.0]
        out.vertex_colors = open3d.utility.Vector3dVector(colors)

    if verbose and output_dir and filename:
        if not filename.endswith('.png'):
            filename += '.png'
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = str(output_dir / filename)
        _save_png([out], filepath, with_colorbar=True, label=label)
    elif verbose:
        open3d.visualization.draw_geometries([out])
    
    if return_max:
        distances = reference.signed_distances(test)
        
        # volume via surface integral: sum over triangles of mean signed dist * triangle area
        v = reference.vertices
        t = reference.triangles
        tri_areas = 0.5 * np.linalg.norm(
            np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1
        )
        tri_dists = distances[t]
        valid = ~np.all(np.isnan(tri_dists), axis=1)
        volume = np.sum(np.nanmean(tri_dists[valid], axis=1) * tri_areas[valid])
        
        distances = distances[~np.isnan(distances)]
        if len(distances) == 0:
            return out, None
        wear = {
            'max_gain': np.max(distances),
            'error_mean_loss': np.mean(np.abs(distances[distances < 0])),
            'average_wear': np.mean(distances),
            'median_wear': np.median(distances),
            'standard_deviation': np.std(distances),
            'max_loss': np.min(distances),
            'mad': np.mean(np.abs(distances - np.mean(distances))),
            'pct_wear': np.mean(distances < -WEAR_THRESHOLD_MM) * 100,
            'area': reference.area,
            'volume': volume,
        }
        return out, wear

    return out


def save_alignment_views(
    colored_mesh: open3d.geometry.TriangleMesh,
    tooth_centroid: NDArray[np.float64],
    arch_centroid: NDArray[np.float64],
    occlusal_normal: NDArray[np.float64],
    output_dir: Path,
    filename: str,
) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    verts = np.asarray(colored_mesh.vertices)
    tmesh = trimesh.Trimesh(
        vertices=verts,
        faces=np.asarray(colored_mesh.triangles),
        vertex_colors=np.asarray(colored_mesh.vertex_colors),
    )

    extent = verts.ptp(axis=0).max()
    distance = max(extent * 2.0, 1.0)

    outward = tooth_centroid - arch_centroid
    outward -= np.dot(outward, occlusal_normal) * occlusal_normal
    norm = np.linalg.norm(outward)
    if norm > 1e-12:
        outward /= norm
    else:
        outward = np.array([1.0, 0.0, 0.0])

    mesial = np.cross(occlusal_normal, outward)
    norm = np.linalg.norm(mesial)
    if norm > 1e-12:
        mesial /= norm

    views = [(outward, 'Buccal/Labial'), (-outward, 'Lingual'),
             (mesial, 'Mesial'), (-mesial, 'Distal')]

    fig = Figure(figsize=(10, 8), dpi=150)
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)

    for ax, (direction, label) in zip(axs.flat, views):
        eye = tooth_centroid + direction * distance

        fwd = tooth_centroid - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, occlusal_normal)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)

        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -fwd
        c2w[:3, 3] = eye

        scene = trimesh.Scene(tmesh)
        scene.camera_transform = c2w

        img_data = scene.save_image(resolution=[640, 480])
        img = Image.open(io.BytesIO(img_data))
        ax.imshow(img)
        ax.set_title(label, fontsize=9)
        ax.axis('off')

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    buf = buf.reshape(h, w, 4)
    scene_img = Image.fromarray(buf[:, :, 1:])

    cb_arr = _draw_colorbar()
    if cb_arr is not None:
        cb_img = Image.fromarray(cb_arr)
        combined = Image.new('RGB', (scene_img.width + cb_img.width, max(scene_img.height, cb_img.height)), (255, 255, 255))
        combined.paste(scene_img, (0, 0))
        combined.paste(cb_img, (scene_img.width, 0))
        combined.save(str(output_dir / filename))
    else:
        scene_img.save(str(output_dir / filename))


def draw_landmark(
    mesh: DentalMesh,
    point_idx: int,
    return_geometry: bool=False,
) -> Optional[open3d.geometry.TriangleMesh]:
    edges = mesh.edges
    point_idxs = np.unique(edges[np.any(edges == point_idx, axis=1)])

    colors = np.full_like(mesh.vertices, 0.4)
    colors[point_idx] = [0.8, 0.0, 0.0]

    mesh = mesh.to_open3d_triangle_mesh()
    mesh.vertex_colors = open3d.utility.Vector3dVector(colors)

    if return_geometry:
        return mesh

    open3d.visualization.draw_geometries([mesh])


def draw_result(
    reference: DentalMesh,
    test: DentalMesh,
    point_idx: Optional[int] = None,
    normal: Optional[NDArray[np.float32]]=None,
    output_dir: Optional[Path] = None,
    filename: Optional[str] = None,
) -> None:
    """Draw the comparison, highlighting a deepest-wear point.

    ``None`` computes the point from finite signed distances; ``-1`` disables
    the highlight; a non-negative index highlights that vertex.
    """
    heatmap = draw_heatmap(reference, test)

    if point_idx is None:
        sgn_dists = reference.signed_distances(test)
        if np.any(np.isfinite(sgn_dists)):
            point_idx = int(np.nanargmin(sgn_dists))
        else:
            point_idx = -1

    if point_idx >= 0:
        colors = np.asarray(heatmap.vertex_colors).copy()
        if point_idx < len(colors):
            colors[point_idx] = [1.0, 0.0, 1.0]
            heatmap.vertex_colors = open3d.utility.Vector3dVector(colors)

    if normal is None:
        normal = reference.normals.mean(0)

    if output_dir and filename:
        if not filename.endswith('.png'):
            filename += '.png'
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = str(output_dir / filename)
        _save_png([heatmap], filepath, with_colorbar=True)
    else:
        viz = open3d.visualization.Visualizer()
        viz.create_window()
        viz.add_geometry(heatmap)
        viz.update_renderer()
        viz.get_view_control().set_front(normal)
        viz.get_view_control().set_up(normal @ Rotation.from_euler('x', 90, degrees=True).as_matrix())
        viz.run()
        viz.destroy_window()