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

- Low numbers → approximately 50% fewer negative distances, minimum component tissue margin.

## 3. average_wear

**Calculation**: mean of all distances (float)

- Calculated as: `np.mean(distances)`

**Interpretation**: Consider the displacement of 0.2 millimeters (mutual average of all distances).

- Includes both tissue loss and tissue gain.
- The average surface value is a very useful comparative indicator.

## 4. median_wear

**Calculation**: median of all distances (float)

- Calculated as: `np.median(distances)`

**Interpretation**: Median of the displacement of 0.2 millimeters (50% below, 50% above).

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

**Calculation**: mean of the deviations of each observation from the mean deviation (float)

- Calculated as: `np.mean(np.abs(distances - np.mean(distances)))`

**Interpretation**: The mean of the absolute quantities.

## 8. pct_wear (percentage of wear)

**Calculation**: percentage of distances below -0.02 millimeters (float)

- Calculated as: `np.mean(distances < -0.02) * 100`

**Interpretation**: Percentage of points on the test surface that are below the difference equivalent to 0.02 mm relative to the reference surface with a textured margin.

- Low percentage numbers mean lower wear.
- High numbers mean that larger portions of the test surfaces have problematically severe tissue loss (>0.02 mm).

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
- The 50th percentile is used to determine the wear percentage (`pct_wear`).