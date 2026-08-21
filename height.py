import gc
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"

import pyglet
pyglet.options["headless"] = True

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
import json

from toothwear.io import load_dental_mesh
from toothwear.register import procrustes, ransac_icp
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
    if output_path.exists():
        with pd.ExcelWriter(output_path, mode='a', engine='openpyxl',
                           if_sheet_exists='replace') as writer:
            df.to_excel(writer, sheet_name=patient_id, index=False)
    else:
        with pd.ExcelWriter(output_path) as writer:
            df.to_excel(writer, sheet_name=patient_id, index=False)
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
                draw_result(reference_tooth, test_tooth)

            sgn_final = reference_tooth.signed_distances(test_tooth)
            occ_final = reference_tooth.normals @ normal >= 0
            sgn_final[~occ_final] = np.nan
            heatmap_mesh, wear = draw_heatmap(
                reference_tooth, test_tooth,
                return_max=True, verbose=True,
                highlight_idx=np.nanargmin(sgn_final),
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

METRICS = ['max_gain', 'error_mean_loss', 'average_wear', 'median_wear', 'standard_deviation', 'max_loss', 'area', 'volume']

def patient_heights(root: Path, patient_id: str, verbose: int = 0, images_dir = None) -> pd.DataFrame:
    files = sorted(root.glob(f'{patient_id}_*_*.*'))
    times = sorted({f.name.split('_')[1] for f in files if f.name.split('_')[1].isdigit()})
    followups = [time for time in times if time != '0']

    df = pd.DataFrame({'FDI': FDI})
    patient_images_dir = images_dir / patient_id if images_dir else None

    for followup in followups:
        wears = {}
        for arch in ['mandible', 'maxilla']:
            reference_stem = f'{patient_id}_0_{arch}'
            test_stem = f'{patient_id}_{followup}_{arch}'
            tooth_pairs, arch_wears = main(root, reference_stem, test_stem, verbose=verbose, images_dir=patient_images_dir, basefilename=f'{patient_id}_{followup}_{arch}')
            valid_teeth = [t for t in tooth_pairs.values() if t is not None]
            wears.update(arch_wears)
            gc.collect()
        for metric in METRICS:
            df[f'0-{followup}_{metric}'] = [
                wears[fdi][metric] if (fdi in wears and wears[fdi] is not None)
                else np.nan
                for fdi in FDI
            ]
        gc.collect()
    return df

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
        df = patient_heights(root, patient_id, verbose=args.verbose, images_dir=images_dir)
        write_patient_sheet(output_path, patient_id, df)
        completed.add(patient_id)
        save_completed(output_path, completed)
        gc.collect()

    print(f"Finished! Output saved to {output_path}")