import gc
import json
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"

import pyglet
pyglet.options["headless"] = True

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
from tqdm import tqdm

from toothwear.io import load_dental_mesh
from toothwear.register import procrustes, ransac_icp
from toothwear.statistics import (
    LEGEND_SHEET_NAME,
    NOT_MEASURED_SHEET_NAME,
    STATISTICS,
    WEAR_THRESHOLD_MM,
    assert_sheet_name_available,
    legend_is_current,
    legend_sheet,
    legend_sheet_title,
    needs_legend,
)
from toothwear.visualization import (
    draw_correspondences,
    draw_heatmap,
    draw_meshes,
    draw_result,
    save_alignment_views,
)
from toothwear.teeth import DentalMesh

# FDI tooth numbers
FDI = [
    11, 12, 13, 14, 15, 16, 17, 18,
    21, 22, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 47, 48,
]

# The arches the driver measures, in the order a patient's sheet is written.
ARCHES = ('mandible', 'maxilla')

CHECKPOINT_SUFFIX = ".checkpoint"

def load_completed(output_path: Path) -> set:
    cp = output_path.with_suffix(CHECKPOINT_SUFFIX)
    if cp.exists():
        with open(cp) as f:
            return set(json.load(f))
    return set()

def save_completed(output_path: Path, completed: set):
    cp = output_path.with_suffix(CHECKPOINT_SUFFIX)
    with open(cp, 'w') as f:
        json.dump(sorted(completed), f)

def write_patient_sheet(output_path: Path, patient_id: str, df: pd.DataFrame):
    assert_sheet_name_available(patient_id)
    if output_path.exists():
        with pd.ExcelWriter(output_path, mode='a', engine='openpyxl',
                           if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=patient_id, index=False)
    else:
        with pd.ExcelWriter(output_path) as writer:
            df.to_excel(writer, sheet_name=patient_id, index=False)

def read_workbook_legend(
    output_path: Path,
) -> Tuple[Tuple[str, ...], Tuple[Tuple[object, ...], ...]]:
    """The workbook's sheet names, and the legend sheet's cells (none when absent)."""
    workbook = openpyxl.load_workbook(output_path, read_only=True)
    try:
        sheet_names = tuple(workbook.sheetnames)
        legend_title = legend_sheet_title(sheet_names)
        if legend_title is None:
            return sheet_names, ()
        cells = tuple(
            tuple(row) for row in workbook[legend_title].iter_rows(values_only=True)
        )
        return sheet_names, cells
    finally:
        workbook.close()

def write_legend_sheet(output_path: Path) -> None:
    """Write the legend sheet, or refresh it when the workbook's copy is stale.

    Idempotent and self-correcting: the patient loop and the chunked runner
    re-enter this function against the same workbook, so the tab's presence says
    nothing about its content — a legend written for another threshold, or by an
    older build, has to be rewritten in place. Checking the tab's name alone
    would keep such a legend in the workbook forever.
    """
    sheet_rows = legend_sheet(WEAR_THRESHOLD_MM).frame()
    if output_path.exists():
        sheet_names, existing_rows = read_workbook_legend(output_path)
        if not needs_legend(sheet_names) and legend_is_current(existing_rows, WEAR_THRESHOLD_MM):
            return
        legend_title = legend_sheet_title(sheet_names)
        if legend_title is None:
            legend_title = LEGEND_SHEET_NAME
        with pd.ExcelWriter(output_path, mode='a', engine='openpyxl',
                           if_sheet_exists='replace') as writer:
            pd.DataFrame(sheet_rows).to_excel(
                writer, sheet_name=legend_title, index=False, header=False
            )
    else:
        with pd.ExcelWriter(output_path) as writer:
            pd.DataFrame(sheet_rows).to_excel(
                writer, sheet_name=LEGEND_SHEET_NAME, index=False, header=False
            )

def merge_teeth(
    tooth_dict: Dict[int, DentalMesh],
    reference: bool = True,
) -> Optional[DentalMesh]:
    valid = [t for t in tooth_dict.values() if t is not None]
    if not valid:
        return None
    verts, tris, norms, labs, offset = [], [], [], [], 0
    for t in valid:
        verts.append(t.vertices)
        tris.append(t.triangles + offset)
        norms.append(t.normals)
        labs.append(t.labels)
        offset += t.vertices.shape[0]
    return DentalMesh(
        np.concatenate(verts), np.concatenate(tris),
        np.concatenate(norms), np.concatenate(labs),
        reference=reference,
    )

def main(
    root: Path,
    reference_stem: str,
    test_stem: str,
    verbose: int = 0,
    images_dir=None,
    basefilename=None
) -> Dict[int, Tuple[DentalMesh, float]]:
    reference = load_dental_mesh(root, reference_stem, reference=True)
    test = load_dental_mesh(root, test_stem, reference=False)
    
    if verbose >= 1 and images_dir and basefilename:
        draw_meshes(reference, output_dir=images_dir, filename=f'reference_{basefilename}')
    elif verbose >= 1:
        draw_meshes(reference)

    if verbose >= 2 and images_dir and basefilename:
        # draw_meshes(reference, color=False, output_dir=images_dir, filename=f'reference_no_color_{basefilename}')
        # draw_meshes(test, color=False, output_dir=images_dir, filename=f'test_no_color_{basefilename}')
        draw_meshes(test, output_dir=images_dir, filename=f'test_{basefilename}')
        draw_correspondences(reference, test, output_dir=images_dir, filename=f'tooth_matches_{basefilename}')
    elif verbose >= 2:
        draw_meshes(test)
        draw_correspondences(reference, test)

    T = procrustes(reference, test)
    reference = reference.transform(T)
    if verbose >= 2 and images_dir and basefilename:
        draw_meshes(reference, output_dir=images_dir, filename=f'alignment_coarse_{basefilename}')
    elif verbose >= 2:
        draw_meshes(reference)

    normal = reference[reference.labels > 0].normals.mean(axis=0)
    reference_teeth = reference.crop_teeth()
    test_teeth = test.crop_teeth()
    arch_centroid = np.mean([t.centroid for t in reference_teeth.values()], axis=0)

    tooth_pairs, wears = {}, {}
    for fdi in tqdm(list(set(reference_teeth) & set(test_teeth)), desc="Processing teeth"):
        reference_tooth = reference_teeth[fdi]
        test_tooth = test_teeth[fdi]
        if verbose >= 2 and images_dir and basefilename:
            draw_heatmap(reference_tooth, test_tooth, verbose=True, output_dir=images_dir / f"{fdi}", filename=f'heatmap_initial_{fdi}_{basefilename}')
            # legacy: draw_heatmap(test_tooth, reference_tooth, verbose=True, ...)  # inverted_heatmap — redundant
        elif verbose >= 2:
            draw_heatmap(reference_tooth, test_tooth, verbose=True)
            # legacy: draw_heatmap(test_tooth, reference_tooth, verbose=True)  # inverted — redundant

        ref_crop, ref_mask = reference_tooth.crop_wrt_normal(-normal, return_mask=True)
        test_crop, test_mask = test_tooth.crop_wrt_normal(-normal, return_mask=True)
        if verbose >= 2 and images_dir and basefilename:
            draw_heatmap(reference_tooth, test_tooth, ref_mask, verbose=True, output_dir=images_dir / f"{fdi}", filename=f'heatmap_sides_{fdi}_{basefilename}')
            # legacy: draw_heatmap(test_tooth, reference_tooth, test_mask, verbose=True, ...)  # inverted — redundant
            # legacy: draw_meshes(ref_crop, test_crop, ...)  # meshes_croped — black silhouette, no info
        elif verbose >= 2:
            draw_heatmap(reference_tooth, test_tooth, ref_mask, verbose=True)
            # legacy: draw_heatmap(test_tooth, reference_tooth, test_mask, verbose=True)  # inverted — redundant
            # legacy: draw_meshes(ref_crop, test_crop)  # black silhouette

        result = ransac_icp(ref_crop, test_crop)
        if result == None:
            tooth_pairs[fdi] = None
            wears[fdi] = None
            continue
        else:
            reference_tooth = reference_tooth.transform(result.transformation)
            if reference_tooth == None:
                tooth_pairs[fdi] = None
                wears[fdi] = None
                continue
            if verbose >= 2 and images_dir and basefilename:
                draw_heatmap(reference_tooth, test_tooth, verbose=True, output_dir=images_dir / f"{fdi}", filename=f'heatmap_whole_tooth_aligned_coarse_{fdi}_{basefilename}')
            elif verbose >= 2:
                draw_heatmap(reference_tooth, test_tooth, verbose=True)

            ref_tooth_crop = reference_tooth.crop_wrt_wear(test_tooth)
            test_tooth_crop = test_tooth.crop_wrt_wear(reference_tooth)
            # legacy: draw_meshes(ref_tooth_crop, test_tooth_crop, ...)  # meshes_croped_wear — black silhouette

            result = ransac_icp(ref_tooth_crop, test_tooth_crop)
            if result == None:
                tooth_pairs[fdi] = None
                wears[fdi] = None
                continue
            reference_tooth = reference_tooth.transform(result.transformation)

            sgn_final = reference_tooth.signed_distances(test_tooth)
            occ_final = reference_tooth.normals @ normal >= 0
            sgn_final[~occ_final] = np.nan
            highlight_idx = int(np.nanargmin(sgn_final)) if np.any(np.isfinite(sgn_final)) else -1

            if verbose >= 2 and images_dir and basefilename:
                ref_crop_fine = ref_tooth_crop.transform(result.transformation)
                draw_heatmap(
                    ref_crop_fine, test_tooth_crop,
                    verbose=True,
                    output_dir=images_dir / f"{fdi}",
                    filename=f'heatmap_wear_region_aligned_fine_{fdi}_{basefilename}',
                )
                # legacy: draw_meshes(ref_tooth_crop, test_tooth_crop, ...)  # meshes_ransac_icp — black silhouette
            elif verbose >= 2:
                draw_result(reference_tooth, test_tooth, point_idx=highlight_idx)

            heatmap_mesh, wear = draw_heatmap(
                reference_tooth, test_tooth,
                return_max=True, verbose=True,
                highlight_idx=highlight_idx,
                label='Purple = deepest wear point (that is in occlusion area)',
                output_dir=images_dir  / f"{fdi}" if verbose >= 2 else images_dir if verbose >=1 else None,
                filename=f'heatmap_final_{fdi}_{basefilename}' if verbose >= 1 and images_dir and basefilename else None,
            )
            if verbose >= 2 and images_dir and basefilename:
                save_alignment_views(
                    heatmap_mesh, reference_tooth.centroid, arch_centroid, normal,
                    output_dir=images_dir / f"{fdi}",
                    filename=f'alignment_views_{fdi}_{basefilename}.png',
                )
            tooth_pairs[fdi] = reference_tooth
            wears[fdi] = wear

        gc.collect()

    # full-arch final heatmap: merge per-tooth ICP results
    if verbose >= 1 and images_dir and basefilename:
        valid_fdis = [fdi for fdi in tooth_pairs if tooth_pairs[fdi] is not None]
        if valid_fdis:
            full_ref = merge_teeth({fdi: tooth_pairs[fdi] for fdi in valid_fdis})
            full_test = merge_teeth({fdi: test_teeth[fdi] for fdi in valid_fdis}, reference=False)
            draw_heatmap(
                full_ref, full_test, verbose=True,
                output_dir=images_dir,
                filename=f'heatmap_final_full_arch_{basefilename}',
            )

    return tooth_pairs, wears

# The write list and the Legend sheet are one declaration in
# toothwear.statistics: a statistic cannot be written without being explained,
# or explained without being written.
METRICS = [statistic.key for statistic in STATISTICS]

# A scan is a mesh whose annotation sits beside it. The file's extension alone
# says which of the two a file is, and the mesh extensions are the loader's own
# preference order.
MESH_EXTENSIONS = ('.obj', '.stl', '.ply')
ANNOTATION_EXTENSION = '.json'

# Why a comparison the scans do not support was not made — a closed vocabulary,
# because the skip sheet states a fact about the archive and nothing else.
NO_SCAN = 'no scan'
BASELINE_ONLY = 'baseline only'

# The reserved sheet's columns, in the order a reader needs them to find the
# block the row is about.
NOT_MEASURED_COLUMNS = ('Patient', 'Arch', 'Baseline', 'Follow-up', 'Reason')

class MissingAnnotationError(ValueError):
    """A scan's mesh is in the input directory and its annotation is not."""

def scan_kind(extension: str) -> Optional[str]:
    """What a file with this extension contributes to a scan, if anything."""
    suffix = '.' + extension.lower()
    if suffix in MESH_EXTENSIONS:
        return 'mesh'
    if suffix == ANNOTATION_EXTENSION:
        return 'annotation'
    return None

def discover_scans(
    root: Path, patient_id: str
) -> Dict[str, Dict[str, Dict[str, Path]]]:
    """The scans the input directory holds: ``arch -> exam index -> kind -> file``.

    The stem is split on its trailing two separators, so the patient token is
    free to contain separators of its own, and a file whose remaining prefix is
    another patient's is not this patient's scan. A mesh with no annotation fails
    the job here, before anything is measured: the pipeline publishes a scan and
    its prediction together, so a lone mesh is a data fault rather than a
    comparison the driver declined.
    """
    scans = {arch: {} for arch in ARCHES}
    for path in sorted(root.glob(f'{patient_id}_*_*.*')):
        stem, separator, extension = path.name.rpartition('.')
        fields = stem.split('_')
        kind = scan_kind(extension) if separator else None
        if kind is None or len(fields) < 3:
            continue
        arch, index = fields[-1], fields[-2]
        if arch not in scans or not index.isascii() or not index.isdigit():
            continue
        if '_'.join(fields[:-2]) != patient_id:
            continue
        scans[arch].setdefault(index, {})[kind] = path

    for arch in ARCHES:
        for index in sorted(scans[arch], key=int):
            kinds = scans[arch][index]
            if 'mesh' in kinds and 'annotation' not in kinds:
                mesh_file = kinds['mesh']
                raise MissingAnnotationError(
                    f'scan {mesh_file.name!r} has no annotation: '
                    f'{mesh_file.with_suffix(ANNOTATION_EXTENSION).name!r} is '
                    f'missing from patient {patient_id!r}'
                )
    return scans

def scan_comparisons(scans: Dict[str, Dict[str, Dict[str, Path]]]):
    """The comparisons the scans support, and the ones they do not.

    Each arch is compared against the earliest exam *it* has, discovered from the
    file set instead of assumed to be exam zero, so a patient whose second arch
    was captured later is measured rather than refused. Returns
    ``(measurements, skipped)``: ``(arch, baseline, followup)`` triples to
    measure, and ``(arch, baseline, followup, reason)`` tuples for the
    comparisons not made, with an empty baseline or follow-up where the archive
    has none.
    """
    measurements, skipped = [], []
    for arch in ARCHES:
        complete = sorted(
            (
                index
                for index, kinds in scans[arch].items()
                if 'mesh' in kinds and 'annotation' in kinds
            ),
            key=int,
        )
        if not complete:
            skipped.append((arch, '', '', NO_SCAN))
            continue
        baseline, followups = complete[0], complete[1:]
        if not followups:
            skipped.append((arch, baseline, '', BASELINE_ONLY))
            continue
        measurements.extend(
            (arch, baseline, followup) for followup in followups
        )
    return tuple(measurements), tuple(skipped)

def patient_heights(
    root: Path, patient_id: str, verbose: int = 0, images_dir = None
) -> Tuple[pd.DataFrame, Tuple[Tuple[str, str, str, str], ...]]:
    """One row per FDI tooth and one block per comparison the scans support.

    Each block is named for the arch, the exam it was compared against and the
    follow-up — ``{arch}_{baseline}-{followup}_{metric}`` — because the baseline
    is discovered per arch and the header has to state which two exams it
    compared. The second return value is the comparisons that were not made,
    which the caller writes into the workbook's reserved sheet.
    """
    measurements, skipped = scan_comparisons(discover_scans(root, patient_id))

    df = pd.DataFrame({'FDI': FDI})
    patient_images_dir = images_dir / patient_id if images_dir else None

    for arch, baseline, followup in measurements:
        # The heatmaps stay named for the follow-up and the arch: stage 4 reads
        # that name back as the comparison it publishes.
        _, arch_wears = main(
            root,
            f'{patient_id}_{baseline}_{arch}',
            f'{patient_id}_{followup}_{arch}',
            verbose=verbose,
            images_dir=patient_images_dir,
            basefilename=f'{patient_id}_{followup}_{arch}',
        )
        for metric in METRICS:
            df[f'{arch}_{baseline}-{followup}_{metric}'] = [
                arch_wears[fdi][metric]
                if (fdi in arch_wears and arch_wears[fdi] is not None)
                else np.nan
                for fdi in FDI
            ]
        gc.collect()
    return df, skipped

def read_not_measured_rows(output_path: Path):
    """The not-measured rows the workbook already holds, without their header."""
    workbook = openpyxl.load_workbook(output_path, read_only=True)
    try:
        titles = {title.casefold(): title for title in workbook.sheetnames}
        title = titles.get(NOT_MEASURED_SHEET_NAME.casefold())
        if title is None:
            return []
        return [
            tuple('' if cell is None else cell for cell in row)
            for row in workbook[title].iter_rows(min_row=2, values_only=True)
        ]
    finally:
        workbook.close()

def write_not_measured_sheet(
    output_path: Path, patient_id: str, skipped
) -> None:
    """Append this patient's not-made comparisons to the workbook's reserved sheet.

    The workbook is the artifact of record, so a comparison the scans did not
    support is written down rather than left as an absent block. Every chunk of a
    wear job is handed the same output directory, so the rows earlier chunks
    wrote are kept and this patient's own are replaced: one row per skip, however
    many times the patient is written. The caller writes the patient's sheet
    first, so the workbook exists by the time this runs.
    """
    if not skipped:
        return
    rows = [
        (patient_id, arch, baseline, followup, reason)
        for arch, baseline, followup, reason in skipped
    ]
    earlier = [
        row for row in read_not_measured_rows(output_path)
        if str(row[0]) != patient_id
    ]
    frame = pd.DataFrame(earlier + rows, columns=NOT_MEASURED_COLUMNS)
    with pd.ExcelWriter(output_path, mode='a', engine='openpyxl',
                       if_sheet_exists='replace') as writer:
        frame.to_excel(writer, sheet_name=NOT_MEASURED_SHEET_NAME, index=False)

def parse_args():
    parser = argparse.ArgumentParser(description="Compute dental wear heights for patients")
    parser.add_argument("--input", type=str, default="data/input", help="Root input folder")
    parser.add_argument("--output", type=str, default="data/output/heights.xlsx", help="Output Excel file")
    parser.add_argument("--images", type=str, default="data/output/images", help="Output directory for images")
    parser.add_argument("--patients", type=str, nargs="*", default=None, help="Patient IDs to process; default=all")
    parser.add_argument("--verbose", "-v", action="count", default=0, help="Verbosity level: -v = save final heatmaps, -vv = full verbose (all intermediate images + interactive)")
    parser.add_argument("--max-patients", type=int, default=None, help="Process at most N patients per run, then exit")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    root = Path(args.input)
    root.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output)
    images_dir = Path(args.images)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # auto-detect all patient IDs if not provided
    if args.patients is None or len(args.patients) == 0:
        all_files = list(root.glob("*_*_*.*"))
        args.patients = sorted({f.name.split('_')[0] for f in all_files})

    # Every ID is checked before any measurement runs: a collision found inside
    # the loop would abort after earlier patients were written and checkpointed.
    # The writer keeps its own guard for the callers that reach it directly.
    for patient_id in args.patients:
        assert_sheet_name_available(patient_id)

    completed = load_completed(output_path)
    if completed:
        print(f"Resuming: {len(completed)} patients already processed ({', '.join(sorted(completed))})")

    patients_not_skipped = 0;
    for i, patient_id in enumerate(args.patients):
        if args.max_patients is not None and patients_not_skipped >= args.max_patients:
            break
        if patient_id in completed:
            print(f"Skipping patient {patient_id} (already processed)")
            continue
        patients_not_skipped += 1
        print(f"\n\n\n ############ Processing patient {patient_id}... ##################")
        df, skipped = patient_heights(
            root, patient_id, verbose=args.verbose, images_dir=images_dir
        )
        write_patient_sheet(output_path, patient_id, df)
        # Written here rather than inside ``patient_heights`` for the same reason
        # the patient sheet is: this is the code that owns the workbook, and the
        # workbook now holds both kinds of record.
        write_not_measured_sheet(output_path, patient_id, skipped)
        # The workbook is created by the first patient's sheet, so its absence
        # still means no patient was measured.
        write_legend_sheet(output_path)
        completed.add(patient_id)
        save_completed(output_path, completed)
        gc.collect()

    # A resumed run can have every patient already completed, which means the
    # loop wrote no sheet at all and the legend still has to be ensured.
    if output_path.exists():
        write_legend_sheet(output_path)

    print(f"Finished! Output saved to {output_path}")