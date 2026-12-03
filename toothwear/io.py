from pathlib import Path
from typing import List, Union

import open3d

from toothwear.teeth import DentalMesh


class MissingScanFileError(FileNotFoundError):
    """A scan's mesh or annotation is not in the input directory.

    Discovery derives every comparison from the files it found, so this is
    unreachable while the input directory holds still: reaching it means an
    artifact vanished mid-job or the copy is corrupt. It carries the stem and the
    kind so the operator knows which file to look for, which the bare
    ``StopIteration`` it replaces could not say.
    """

    def __init__(self, stem: str, kind: str) -> None:
        self.stem = stem
        self.kind = kind
        super().__init__(
            f'no {kind} file for scan {stem!r} in the input directory'
        )


def load_dental_mesh(
    root: Path,
    stem: str,
    reference: bool,
    extensions: List[str]=['obj', 'stl', 'ply'],
) -> DentalMesh:
    mesh_files = [
        path
        for extension in extensions
        for path in root.glob(f'**/{stem}*.{extension}')
    ]
    if not mesh_files:
        raise MissingScanFileError(stem, 'mesh')
    ann_files = list(root.glob(f'**/{stem}*.json'))
    if not ann_files:
        raise MissingScanFileError(stem, 'annotation')

    mesh_file = mesh_files[0]
    ann_file = ann_files[0]

    mesh = DentalMesh.from_files(
        mesh_file, ann_file, reference=reference,
    )

    return mesh


def save_dental_mesh(
    path: Union[Path, str],
    mesh: Union[DentalMesh, open3d.geometry.TriangleMesh],
) -> None:
    if isinstance(mesh, DentalMesh):
        mesh = mesh.to_open3d_triangle_mesh()

    open3d.io.write_triangle_mesh(str(Path(path).with_suffix('.ply')), mesh)
