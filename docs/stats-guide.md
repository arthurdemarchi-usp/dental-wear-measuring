# Explanation of Dental Wear Statistics

Below are the 10 statistics calculated by the `draw_heatmap` method and stored in Excel for each tooth and each pair of time points (0-to-n), corresponding to dental wear between the two surfaces.

## 1. max_gain

**Calculation**: maximum value of the distances (float)

- Calculated as: `np.max(distances)`

**Interpretation**: The point of greatest gain on the dental surface. The most positive value indicates greater tissue deposition/increase.

- High values → greater material gain (e.g., restoration, overlap).
- Values close to zero → little or no gain.

## 2. error_mean_loss

**Calculation**: mean absolute value of the negative distances (float)

- Calculated as: `np.mean(np.abs(distances[distances < 0]))`

**Interpretation**: Mean error in areas of tissue loss (specific losses). Only works with negative values.

- Low numbers → shallow average loss among the points that lost material.

## 3. average_wear

**Calculation**: mean of all distances (float)

- Calculated as: `np.mean(distances)`

**Interpretation**: The mean of all signed distances between the two surfaces.

- Includes both tissue loss and tissue gain.
- The average surface value is a very useful comparative indicator.

## 4. median_wear

**Calculation**: median of all distances (float)

- Calculated as: `np.median(distances)`

**Interpretation**: The median of all signed distances between the two surfaces (50% below, 50% above).

- Similar to the mean, but uses the middle displacement of the points, so that outliers do not have an impact.

## 5. standard_deviation

**Calculation**: standard deviation of all distances (float)

- Calculated as: `np.std(distances)`

**Interpretation**: Measure of the dispersion of dental displacement across the tooth on analogous surfaces.

- Low values → all distances are similar.
- High numbers → irregular distribution of displacement.

## 6. max_loss

**Calculation**: minimum value of the distances (float)

- Calculated as: `np.min(distances)`

**Interpretation**: The point of greatest loss (wear) on the dental surface. The most negative value indicates the greatest depth of wear.

- More negative values → deeper wear.
- Values close to zero → little wear.

## 7. mad (mean absolute deviation)

**Calculation**: mean of each observation's deviation from the observations' mean (float)

- Calculated as: `np.mean(np.abs(distances - np.mean(distances)))`

**Interpretation**: The mean of the absolute quantities.

## 8. pct_wear (percentage of wear)

**Calculation**: percentage of reference (baseline) vertices whose signed distance is more negative than the wear threshold `WEAR_THRESHOLD_MM` (float)

- Calculated as: `np.mean(distances < -WEAR_THRESHOLD_MM) * 100`

**Interpretation**: Percentage of reference (baseline) surface vertices that sit below the follow-up surface by more than `WEAR_THRESHOLD_MM`. There is one value per reference vertex; the follow-up surface is the one measured to.

- Low percentage numbers mean lower wear.
- High numbers mean that larger portions of the test surfaces have problematically severe tissue loss (beyond the wear threshold).

## 9. area

**Calculation**: tooth surface area (float)

- Calculated as: `reference.area`

**Interpretation**: Total dental surface area in square millimeters.

## 10. volume

**Calculation**: volume via surface integral of the signed distances (float)

- Calculated as: `sum(mean(d0, d1, d2) * area_tri)` for all triangles

**Interpretation**: Total volume of tissue lost (negative) or gained (positive) between the two surfaces, in cubic millimeters. The volume is calculated by integrating the signed distances over the reference surface: for each triangle, the mean signed distance at its 3 vertices is multiplied by the area of the triangle.

- Negative values → net tissue loss (wear).
- Positive values → net tissue gain.
- Magnitude indicates the total amount of material involved.

## General Observations

- All distances are measured in millimeters.
- Negative distances represent tissue loss (the tissues of the reference surface are exposed).
- Positive distances represent tissue gain (the tissues of the test surface are exposed).
- Values are calculated only for valid (non-NaN) points.
- `pct_wear` uses the fixed threshold `WEAR_THRESHOLD_MM` from `toothwear/statistics.py`, compared strictly (`<`), so a point that lost exactly the threshold is not counted.