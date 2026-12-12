# lidar-terrain-instability

Terrain-instability screening along gas pipeline corridors from LiDAR-derived
elevation models: slope, curvature, flow accumulation, an infinite-slope
factor of safety, and ground change between two surveys, all reported by
distance along the pipe.

> **Status: initial scaffold, version 0.1.0.** The example terrain is
> synthetic and the soil parameters are placeholders. See "What is not here"
> before relying on any output.

## What it does

Earth movement is a threat that gas operators must consider: as "natural
forces" under the distribution integrity rule (49 CFR 192.1007(b)) and as
outside force damage under the transmission rule (49 CFR 192.935(b)(2)).
High-resolution elevation data, such as the USGS 3D Elevation Program, makes
it possible to screen a whole route for unstable ground. This package turns an
elevation raster into values a risk model can use for each stretch of pipe.

| Module | What it provides |
|---|---|
| `derivatives` | Slope and aspect (Horn 1981), profile, plan and general curvature (Zevenbergen and Thorne 1987), Terrain Ruggedness Index (Riley et al. 1999) |
| `hydrology` | Depression filling (Priority-Flood), D8 flow direction, flow accumulation, topographic wetness index |
| `stability` | Infinite-slope factor of safety with a steady-state wetness term, and a classifier with user-supplied breaks |
| `change` | DEM of difference between two surveys with a level of detection, and the volumes and areas of detectable change |
| `corridor` | Sampling of any raster along a centerline or across a right-of-way of given width; conversion to linear events |
| `grid` | Esri ASCII grid reader and writer; GeoTIFF through `rasterio` if installed |

The corridor step matters. A pipe in a flat trench at the foot of a steep
slope reads as "flat" if the raster is sampled only on the centerline.
`corridor_sample` takes the worst value across the right-of-way instead.

## Quick start

Python 3.9 or later with `numpy`. `rasterio` is optional and needed only for
GeoTIFF files.

```
python examples/run_example.py
python -m unittest discover -s tests
```

```python
import numpy as np
import terrain_instability as ti

dem = ti.read_geotiff("corridor_dem.tif")          # metres, projected CRS
slope = ti.slope_degrees(dem)
_, _, acc = ti.flow_products(dem)

soil = ti.SoilParameters(cohesion_kpa=4.0, friction_angle_deg=32.0, depth_m=1.5)   # your values
wet = ti.steady_state_wetness(acc, slope, dem.cellsize, recharge_m_day=0.05, transmissivity_m2_day=15.0)
fs = ti.factor_of_safety(slope, wet, soil)

m, fs_min = ti.corridor_sample(dem.like(np.minimum(fs, 99.0)), centerline_xy, step=5.0, half_width=15.0, stat="min")
events = ti.to_events("R1", m, ti.classify(fs_min, (1.0, 1.5), ("FS<1.0", "FS 1.0-1.5", "FS>1.5")))
ti.write_events_csv("fs_events.csv", events, "fs_class")
```

The events file has the columns `route_id, from_m, to_m, fs_class` and can be
overlaid with other layers by a dynamic-segmentation tool.

## Input

A north-up elevation raster with square cells, in a projected coordinate
system, with horizontal and vertical units both in metres. The centerline is
a list of (x, y) vertices in the same coordinate system.

## What is not here

- **No real terrain and no operator data.** `terrain_instability.sample`
  builds its surfaces from a random seed.
- **No thresholds.** The package supplies no slope or factor-of-safety
  classes. The breaks in the example are placeholders.
- **No soil data.** Cohesion, friction angle, depth, recharge and
  transmissivity are inputs. The example values are not recommendations.
- **No validation against landslide inventories or pipeline failures.**
  TODO(author): describe any validation you carry out, with the data source.
- **No point-cloud processing.** Input is a gridded elevation model.

## Limits

The infinite-slope model applies to shallow translational slides. It does not
represent deep-seated movement, rockfall, subsidence, or erosion at stream
crossings. Its result is sensitive to soil parameters that are seldom known
along a pipeline, so use it to rank locations for field review. The flow
routing is plain Python and suits rasters up to about a million cells. Change
detection assumes the two surveys are co-registered and share a vertical
datum. The package does not show that a program complies with 49 CFR Part 192
and does not replace a geotechnical assessment.

## Related repositories

`pipeline-dynamic-segmentation` overlays the events written here with flood
and soil layers. TODO(author): replace the name with a link once it is public.

## Sources

Methods implemented:

- Horn, B. K. P. (1981). Hill shading and the reflectance map. *Proceedings
  of the IEEE*, 69(1), 14-47.
- Zevenbergen, L. W., & Thorne, C. R. (1987). Quantitative analysis of land
  surface topography. *Earth Surface Processes and Landforms*, 12(1), 47-56.
- Riley, S. J., DeGloria, S. D., & Elliot, R. (1999). A terrain ruggedness
  index that quantifies topographic heterogeneity. *Intermountain Journal of
  Sciences*, 5(1-4), 23-27.
- O'Callaghan, J. F., & Mark, D. M. (1984). The extraction of drainage
  networks from digital elevation data. *Computer Vision, Graphics, and Image
  Processing*, 28(3), 323-344.
- Barnes, R., Lehman, C., & Mulla, D. (2014). Priority-flood: An optimal
  depression-filling and watershed-labeling algorithm for digital elevation
  models. *Computers & Geosciences*, 62, 117-127.
- Beven, K. J., & Kirkby, M. J. (1979). A physically based, variable
  contributing area model of basin hydrology. *Hydrological Sciences
  Bulletin*, 24(1), 43-69.
- Montgomery, D. R., & Dietrich, W. E. (1994). A physically based model for
  the topographic control on shallow landsliding. *Water Resources Research*,
  30(4), 1153-1171.
- Pack, R. T., Tarboton, D. G., & Goodwin, C. N. (1998). The SINMAP approach
  to terrain stability mapping. *8th Congress of the International Association
  of Engineering Geology*, Vancouver.
- Brasington, J., Langham, J., & Rumsby, B. (2003). Methodological sensitivity
  of morphometric estimates of coarse fluvial sediment transport.
  *Geomorphology*, 53(3-4), 299-316.
- Wheaton, J. M., Brasington, J., Darby, S. E., & Sear, D. A. (2010).
  Accounting for uncertainty in DEMs from repeat topographic surveys.
  *Earth Surface Processes and Landforms*, 35(2), 136-156.

Related work by the author, which uses terrain variables of this kind
(elevation, slope, flow accumulation) and LiDAR change evidence:

- Debnath, R. (2026). Deep Learning-Enabled LiDAR and Multispectral Signature
  Fusion for Flood Hazard Mapping and Land-Surface Vulnerability Prediction.
  *American Journal of Advanced Technology and Engineering Solutions*,
  228-266. doi:10.63125/6mc3v739
- Debnath, R., & Dhanekula, A. (2023). AI-Driven Change Detection Using SAR,
  LiDAR, and Sentinel-2 Data for Landslide Monitoring and Disaster Early
  Warning Systems. *International Journal of Scientific Interdisciplinary
  Research*, 153-188. doi:10.63125/4y740y95

TODO(author): add volume and issue numbers to the two entries above.

## Development note

TODO(author): state how this code was developed and tested, including any
tools or assistance used.

## License

TODO(author): choose a license and add a `LICENSE` file before publishing.
