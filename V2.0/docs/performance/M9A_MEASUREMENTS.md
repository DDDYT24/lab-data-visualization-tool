# M9A export and recompute measurements

Both runs met all eight budgets at 100,000 rows. Call counts and dominant phases matched. The largest median change was a 10.43% decrease in six-panel PNG. No headline median changed by more than 15%.

The measurements are a comparison baseline from the development machine while other local work was running. The benchmark runs were sequential. The figures do not serve as the final gate.

The recompute budget covers `compute_chart` only. A complete chart request, which also reads, draws and saves, took 4.6 to 5.3 s in the handler in these runs.

The [live browser run](#live-browser-baseline) is a separate measurement of the full flow. At 100,000 rows it exceeded the warm reopen, row-highlight and backend memory references.

| Item | Value |
| --- | --- |
| Measurement date | 2026-12-07 UTC |
| CPU | Intel Core i9-13900H |
| RAM | 32 GiB installed |
| OS | Windows 11 26H2, build 26300.9974 |
| Python | 3.12.14, 64-bit |
| Product commit | `acbbc302ed93adce9b5ad976e3f12da025d6ec4b` |
| Uncommitted M9 script SHA-256 | `2f3d7932b699dfd8a56d0df9c1ffe77abaff9b44d1585d166dcb894546e5d3d7` |
| 100,000-row fixture SHA-256 | `01e8d06a9d99beafcfb4f5000a6143445c3a68a69f395f91c934e1c4bd52b2c0` |

Run these commands from the repository root.

```powershell
Set-Location V2.0/api
.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-1.json --write-browser-fixtures
.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-2.json --compare run-1.json
.venv/Scripts/python.exe -m scripts.measure_v23_phase5 --rows 100000 --output ../outputs/v25-m9/phase5-current.json
```

The reports are in `V2.0/outputs/v25-m9/`. The two browser payloads in `V2.0/outputs/v23-phase5/` matched the generator used by the browser harness byte for byte.

## Headline results

Each run includes three samples. Times are in milliseconds. Median change is relative to Run 1. The maximum is the budget figure.

| Measurement | Budget (ms) | Run 1 median | Run 1 max | Run 2 median | Run 2 max | Median change | Largest median phase |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Four-panel PNG | 8000 | 4575.20 | 5410.65 | 4672.38 | 4724.68 | +2.12% | PNG draw and encode |
| Four-panel SVG | 8000 | 3563.58 | 4527.58 | 3608.84 | 3749.50 | +1.27% | Geometry |
| Four-panel PDF | 8000 | 3673.88 | 4811.16 | 3782.89 | 3882.47 | +2.97% | Geometry |
| Six-panel PNG | 10000 | 7861.65 | 7891.30 | 7041.82 | 7429.05 | -10.43% | PNG draw and encode |
| Six-panel SVG | 10000 | 7464.86 | 7931.48 | 6815.03 | 7465.60 | -8.71% | Geometry |
| Six-panel PDF | 10000 | 7641.71 | 8277.00 | 7073.62 | 7704.11 | -7.43% | Geometry |
| Strip recompute | 3000 | 1422.55 | 2044.27 | 1408.58 | 1638.56 | -0.98% | Strip point construction |
| Violin recompute | 3000 | 1878.05 | 2008.41 | 1991.76 | 2330.02 | +6.05% | Strip point construction |

The harness also records backend peak memory against its own 1,024 MiB limit, which is outside the eight budgets above. The two M9 runs peaked at 1,026.43 and 1,027.43 MiB, just over that limit. The unchanged harness peaked at 1,023.29 MiB on the current source and 1,003.75 MiB on V2.4.0. The M9 script keeps the parser inputs for its later diagnostics, which may add to its own figure. That effect was not measured. The live API process in the browser run below peaked higher, at about 1.2 GiB, so M9b should assume there is no memory headroom.

## Phase timings

The measurement calls `phase5.measure(100000)` with its original fixture, 300 dpi four-panel strip/violin/strip/violin board, and six-panel `AAB/CDE/CDF` 3×3 mosaic. The budget samples call `render_board` directly for full PNG, SVG and PDF output. They bypass deferred jobs and cached artifacts. PNG uses geometry plus its draw and encode time. SVG and PDF each include geometry, the full cold raster preparation cost and their own draw and encode time.

| Workload | Export phase (ms) | Run 1 median | Run 1 max | Run 2 median | Run 2 max |
| --- | --- | --- | --- | --- | --- |
| Four panels | Geometry | 2013.94 | 2927.93 | 2081.92 | 2182.52 |
| Four panels | Vector raster preparation | 1151.38 | 1225.30 | 1158.87 | 1172.36 |
| Four panels | PNG draw and encode | 2482.71 | 2561.26 | 2542.16 | 2590.46 |
| Four panels | SVG draw and encode | 374.34 | 412.72 | 368.05 | 394.63 |
| Four panels | PDF draw and encode | 523.01 | 657.92 | 542.11 | 628.22 |
| Four panels | Figure clear | 11.80 | 11.89 | 11.18 | 11.63 |
| Four panels | All formats, wall clock | 6670.53 | 7688.84 | 6764.29 | 6840.58 |
| Six panels | Geometry | 3505.69 | 3626.81 | 3095.97 | 3517.40 |
| Six panels | Vector raster preparation | 3337.81 | 3355.15 | 2985.35 | 3135.12 |
| Six panels | PNG draw and encode | 4234.84 | 4385.60 | 3935.63 | 3945.85 |
| Six panels | SVG draw and encode | 884.53 | 966.86 | 779.24 | 813.08 |
| Six panels | PDF draw and encode | 1043.22 | 1312.38 | 1037.82 | 1051.59 |
| Six panels | Figure clear | 18.32 | 19.94 | 17.42 | 18.12 |
| Six panels | All formats, wall clock | 12909.69 | 13514.89 | 11826.32 | 12461.98 |

The recompute budget uses the original phase 5 timer around spec validation and `compute_chart`. The profiles below come from three separate invocations per kind. Their wrappers and the request probes run outside the budget samples. The largest phase-sum gap was 0.19% for exports and 1.59% for recomputes, against the 10% limit for each sample.

| Chart | Recompute step (ms) | Run 1 median | Run 1 max | Run 2 median | Run 2 max |
| --- | --- | --- | --- | --- | --- |
| Strip | Strip point construction | 1308.70 | 1312.38 | 1278.86 | 1436.72 |
| Strip | Group summary dispatch | <0.01 | <0.01 | <0.01 | <0.01 |
| Strip | Chart-specific computation | <0.01 | <0.01 | <0.01 | <0.01 |
| Strip | Result fingerprint | 261.43 | 337.74 | 251.42 | 272.23 |
| Strip | Remaining compute and wrapper overhead | 21.50 | 23.72 | 14.75 | 27.63 |
| Strip | Profile wall clock | 1595.31 | 1601.54 | 1545.03 | 1736.59 |
| Violin | Strip point construction | 1244.67 | 1343.15 | 1415.09 | 1587.92 |
| Violin | Group summary dispatch | <0.01 | <0.01 | <0.01 | <0.01 |
| Violin | Chart-specific computation | 313.04 | 386.40 | 317.72 | 366.80 |
| Violin | Result fingerprint | 253.23 | 261.03 | 301.84 | 305.97 |
| Violin | Remaining compute and wrapper overhead | 13.77 | 18.78 | 23.64 | 28.71 |
| Violin | Profile wall clock | 1897.62 | 1904.34 | 2116.57 | 2213.15 |

## Repeated work in the production path

The trace invokes registered handlers in-process with a temporary SQLite store. Chart creation through `research_chart_routes.py` uses the persisted prepared snapshot and saves each result, its render plan and its three outputs. Board creation queues a build through `research_figure_jobs.py`. These measurements cover the handlers and the job, with HTTP transport and access checks outside their scope. Nested calls such as `plan_bytes` inside plan building and encoder calls inside `draw_plan` contribute to the parent time.

| Chart request step (ms) | Run 1 strip | Run 1 violin | Run 2 strip | Run 2 violin |
| --- | --- | --- | --- | --- |
| Read revision and prepared JSON | 169.66 | 152.04 | 105.66 | 105.36 |
| Decode prepared JSON | 477.50 | 435.57 | 389.27 | 400.06 |
| Compute chart | 979.92 | 1458.05 | 852.73 | 1221.27 |
| Build standalone render plan | 270.55 | 306.45 | 271.60 | 300.77 |
| Draw and encode standalone chart | 1521.74 | 1507.87 | 1573.64 | 1475.42 |
| Persist result, plan and formats | 826.25 | 913.34 | 808.15 | 1066.87 |
| Handler wall clock | 4807.46 | 5336.10 | 4645.05 | 5188.15 |

The handler wall clock includes the overhead of the trace probes. `compute_chart` is faster here than in the headline results. The route turns cyclic garbage collection off around this work and computes from decoded JSON, while the budget samples do neither. The effect of each difference was not measured.

Call counts were identical in both runs.

| Step | Strip creation | Violin creation | Board build | First download | Second download |
| --- | --- | --- | --- | --- | --- |
| `current` | 1 | 1 | 0 | 0 | 0 |
| `decodePreparedJson` | 1 | 1 | 0 | 0 | 0 |
| `build_strip` | 1 | 1 | 0 | 0 | 0 |
| `compute_chart` | 1 | 1 | 0 | 0 | 0 |
| `plan_bytes` | 2 | 2 | 12 | 0 | 0 |
| `build_research_plan` | 1 | 1 | 4 | 0 | 0 |
| `savefig` | 3 | 3 | 3 | 0 | 0 |
| `freeze_raster_layers` | 1 | 1 | 1 | 0 | 0 |
| `draw_plan` | 1 | 1 | 4 | 0 | 0 |
| `save_chart` | 1 | 1 | 0 | 0 | 0 |
| `source` | 0 | 0 | 2 | 0 | 0 |
| `render_board` | 0 | 0 | 1 | 0 | 0 |
| `artifact_row` | 0 | 0 | 0 | 3 | 3 |

The trace groups equivalent inputs by fingerprint and retains each call time. These groups repeated in both runs.

| Repeated input | Where it repeated | Run 1 calls (ms) | Run 2 calls (ms) |
| --- | --- | --- | --- |
| Prepared revision read | Both chart requests | 169.66, 152.04 | 105.66, 105.36 |
| Prepared JSON decode | Both chart requests | 477.50, 435.57 | 389.27, 400.06 |
| Strip construction | Both chart requests | 717.24, 752.45 | 600.31, 623.94 |
| Canonical strip plan bytes | Chart → board × 2 | 77.15, 81.66, 108.37 | 74.41, 77.82, 122.64 |
| Canonical violin plan bytes | Chart → board × 2 | 99.14, 93.65, 100.03 | 91.55, 99.69, 92.78 |
| Board strip plan build | Two board panels | 289.15, 318.03 | 270.27, 324.74 |
| Board violin plan build | Two board panels | 337.21, 354.70 | 387.46, 304.91 |
| PNG artifact read | Both downloads | 35.42, 43.95 | 34.22, 38.91 |
| SVG artifact read | Both downloads | 33.63, 34.74 | 34.26, 36.89 |
| PDF artifact read | Both downloads | 32.98, 36.61 | 36.43, 36.04 |

- The two chart requests read the same prepared revision, decoded identical bytes and built the same strip input with matching jitter settings. Their full chart specs differ by kind. Reusing an immutable intermediate could remove the second decode and strip build. A current-head check would still be required.
- The board loaded two saved sources for four panels and invoked no `compute_chart` calls. The second plan build per kind used the same result and options. The standalone plans used different option fingerprints and produced the same initial plan hashes as the board plans in this fixture. Reuse across stages would need to account for effective presentation options. Canonical plan bytes also repeated across stages. Their costs are nested within plan building and cannot be added to that saving.
- The board drew four destination axes and encoded each format once, with one raster preparation shared by both vector formats. Its one render took 7,209.18 ms and 6,988.70 ms. A scientific cache would leave these per-destination and per-format costs in place.
- Both download requests read the same PNG, SVG and PDF hashes for the saved board. Each request made three object reads and zero plan builds, draws or encodes. Those artifacts already provide reuse across requests.

**`compute_cache`: M9b does not need it on this evidence.** No computation repeated across the formats of one export, and a repeated download recomputed nothing. Some work did repeat between the two chart requests and between panels of one board build. No budget was missed, so repeated computation is not the measured cause of a miss, which is the condition for adding the cache.

## Comparison with V2.4 S4d3

Both cross-checks ran the unchanged `measure_v23_phase5` harness with the same project interpreter and 100,000-row fixture SHA-256 as the M9 runs. They rendered the same four-panel board and six-panel mosaic directly. The table compares maxima of three.

| Measurement | Recorded S4d3 (s) | Phase 5 on current source (s) | Phase 5 on V2.4.0 (s) |
| --- | --- | --- | --- |
| Four-panel PNG | 16.5 | 4.753 | 4.681 |
| Four-panel SVG | 17.1 | 3.830 | 3.697 |
| Four-panel PDF | 17.8 | 3.974 | 3.868 |
| Six-panel PNG | 23.8 | 7.637 | 7.029 |
| Six-panel SVG | 25.1 | 7.480 | 7.012 |
| Six-panel PDF | 25.4 | 7.764 | 7.198 |
| Strip recompute | 5.2 | 1.598 | 1.508 |
| Violin recompute | 6.4 | 1.985 | 1.846 |

The archived source comes from `v2.4.0` (`e022303e019439604721f5b9cec7a457062dd7f1`). `RELEASE_NOTES_V2.4.md` lists the original slowdown as a known issue (added in `7870b17`). The historical table uses the S4d3 values supplied for this comparison. The archived run confirmed both the package and the benchmark script were loaded from the exported source tree.

Run these commands from `V2.0` after the current-checkout measurements.

```powershell
git -C .. archive --format=zip --output=V2.0/outputs/v25-m9/v2.4.0.zip v2.4.0 V2.0/api V2.0/contracts
Expand-Archive -LiteralPath outputs/v25-m9/v2.4.0.zip -DestinationPath outputs/v25-m9/v2.4.0
Set-Location outputs/v25-m9/v2.4.0/V2.0/api
../../../../../api/.venv/Scripts/python.exe -c "from pathlib import Path; import importlib.util, labviz_api, runpy, sys; api=Path.cwd(); assert Path(labviz_api.__file__).resolve() == api / 'labviz_api' / '__init__.py'; assert labviz_api.__version__ == '2.4.0'; assert Path(importlib.util.find_spec('scripts.measure_v23_phase5').origin).resolve() == api / 'scripts' / 'measure_v23_phase5.py'; print('Verified archived labviz_api 2.4.0 and measurement script', flush=True); sys.argv=['scripts.measure_v23_phase5', '--rows', '100000', '--output', '../../../phase5-v2.4.0.json']; runpy.run_module('scripts.measure_v23_phase5', run_name='__main__')"
```

The legacy timer defines geometry as wall clock minus the `savefig` and raster preparation timings. It assigns the remaining work, including cleanup and any SVG font embedding, to geometry. The renderer reports geometry before encoding and tracks the later work outside it. In the unchanged current run, legacy geometry medians were 1,958.68 ms for four panels and 3,103.09 ms for six. The two M9 runs measured 2,013.94 and 2,081.92 ms for four panels, and 3,505.69 and 3,095.97 ms for six. These are independent measurements. On each M9 sample, subtracting native encoding and raster preparation from wall clock adds back only 20.64–24.20 ms for four panels and 31.40–39.47 ms for six. Figure clear accounts for 10.62–11.89 ms and 15.82–19.94 ms of those amounts. The legacy timer also puts stream setup and output extraction in geometry. The timing boundary accounts for tens of milliseconds in this fixture, far short of the historical gap.

From the V2.4.0 tag to the current checkout, the raster implementation is unchanged. The strip module changed its refusal import and kept the jitter loop. Compact canonical result fingerprinting already existed in V2.4. The chart and plan code moved to registered layers in `c73f70d`, and `eb9e3a3` rounds violin density values before hashing. The renderer gained journal sizes, labels and palettes in `bb0589b` and rich label handling and TIFF in `4f95c6c`. The measured boards use the standard canvas and PNG/SVG/PDF paths. The compared lockfiles keep the same dependency versions. Pillow became a direct requirement at the same version. Both cross-checks used Matplotlib 3.11.1, NumPy 2.5.1, SciPy 1.18.0, pandas 3.0.5, Pydantic 2.13.4, pydantic-core 2.46.4, PyArrow 22.0.0 and Pillow 12.3.0.

The archived V2.4.0 code also met all eight budgets and was slightly faster than the current checkout in the same harness. The large gap to S4d3 appears with both code versions under the current run conditions. That rules out the new timer and a required post-V2.4.0 speedup as explanations for this comparison. The evidence points to a difference in run conditions. The exact S4d3 source snapshot and runtime conditions could not be verified, so the specific cause of the original slowdown remains undetermined.

## Live browser baseline

Chromium 149.0.7827.55 completed three repeats per case on the development machine. The first two cases use four copies of the saved strip chart. The mixed case uses legacy line, strip, legacy line and violin panels. Each repeat imports the fixed CSV, applies a research revision, generates and paints a chart, saves a figure, downloads its artifacts, reopens it and verifies selection and export integrity.

Run from `V2.0`.

```text
node <live-e2e launcher> e2e/live-research-phase5-performance.spec.ts
```

Create `V2.0/outputs/v23-phase5/live-performance.opt-in` only for the measurement run and remove it when finished. The local marker is accepted outside CI and still requires the isolated launcher session. The existing `LABVIZ_PHASE5_PERF` opt-in remains available to the private harness, with its original artifact location. Without an explicit PID or restart control, the spec finds the one listening process on the API proxy target port to measure backend working set. The live run uses the two verified M9A-1 payloads in `V2.0/outputs/v23-phase5/`.

On the first attempt, the 10,000-row case failed when verifying `Selected inputs: 1` after a pointer click. Playwright reported a strict-mode violation because the inspector's status selector matched both the figure preflight status and the selected-input summary. The 100,000-row case failed at the same check. The mixed case hit the same ambiguity during warm reopen. The spec now targets the named selected-input summary in the assertions and timing observers. The retry reported all three cases as passed and saved each three-repeat report. In both attempts the launcher stalled after the last case and kept ports 8000 and 3101 open. Interrupting the owned session returned exit 1. Both ports were free afterwards and the marker was removed. A subsequent launcher discovery run without the marker or the performance environment opt-in reported three skipped cases and exited 0.

Cold API-restart reopen is **Not verified**. The live launcher provides no restart control. The private harness in `api/scripts/verify_v23_browser.py` provides it.

### Browser and request timings

Each cell gives the median / maximum of the three repeats in milliseconds. Chart creation covers reading and computing the chart, rendering and persistence. The backend compute budget above applies to the core function. Figure layout acknowledgement ends at the layout and job commit. Artifact readiness includes generation and publication.

| Timing | 10,000 | 100,000 | Mixed 100,000 |
| --- | --- | --- | --- |
| Import to ready | 1908.06 / 2000.12 | 1506.21 / 1935.80 | 1940.37 / 1945.73 |
| Research preparation HTTP | 493.88 / 510.79 | 4236.05 / 4495.08 | 4407.95 / 4471.94 |
| Apply research revision HTTP | 493.67 / 541.92 | 5021.20 / 5429.35 | 5022.84 / 5475.08 |
| Chart create HTTP, complete response | 879.04 / 1511.79 | 4408.41 / 4764.01 | 4648.62 / 4728.67 |
| Generate click to first painted preview | 1543.70 / 2276.20 | 5421.40 / 6354.90 | 6306.20 / 6721.60 |
| Chart request compute phase | 171.52 / 232.55 | 1568.07 / 1679.59 | 1567.00 / 1727.27 |
| Chart request render phase | 459.91 / 949.80 | 1788.88 / 2122.89 | 1885.67 / 2036.97 |
| Chart request persist phase | 221.08 / 222.66 | 776.43 / 886.37 | 810.68 / 860.71 |
| Legacy line capture HTTP | — | — | 7931.45 / 8803.25 |
| Durable layout acknowledgement HTTP | 80.46 / 82.49 | 512.92 / 700.16 | 655.70 / 707.53 |
| Durable layout server phase | 9.40 / 9.52 | 9.71 / 9.95 | 10.34 / 11.46 |
| Layout request to all artifacts ready | 2394.86 / 2497.86 | 8834.80 / 9497.30 | 11149.96 / 12534.48 |
| Figure geometry | 319.69 / 331.24 | 2323.90 / 2548.49 | 1701.50 / 1721.03 |
| Figure PNG draw and encode | 603.96 / 605.04 | 2719.62 / 2767.74 | 2046.86 / 2164.61 |
| Figure vector raster preparation | 17.15 / 18.45 | 636.76 / 679.33 | 1851.47 / 2125.13 |
| Figure SVG draw and encode | 239.24 / 242.77 | 424.51 / 482.90 | 541.70 / 830.94 |
| Figure PDF draw and encode | 477.81 / 495.15 | 533.23 / 573.96 | 802.45 / 863.18 |
| Figure job source load | 43.39 / 48.40 | 324.10 / 332.39 | 832.41 / 856.11 |
| Figure job render, all formats | 1675.08 / 1691.44 | 6489.42 / 7104.79 | 6962.94 / 7739.36 |
| Figure job interaction index | 13.67 / 17.11 | 180.81 / 214.16 | 248.00 / 267.68 |
| Figure job cleanup | 94.35 / 114.64 | 160.62 / 181.55 | 250.54 / 270.41 |
| Figure job serialization | 23.28 / 32.35 | 168.94 / 171.32 | 279.02 / 312.45 |
| Figure job serialization and write before commit | 481.06 / 523.55 | 879.92 / 886.75 | 1347.11 / 1819.92 |
| Frozen PNG download HTTP | 115.03 / 115.54 | 544.61 / 565.39 | 1053.21 / 1156.88 |
| Frozen SVG download HTTP | 167.24 / 224.08 | 546.88 / 550.99 | 1114.40 / 1551.86 |
| Frozen PDF download HTTP | 101.86 / 163.76 | 604.68 / 673.60 | 1037.35 / 1259.25 |
| Warm reopen navigation | 40.27 / 42.04 | 40.25 / 40.40 | 32.89 / 34.86 |
| Warm reopen workspace ready | 903.24 / 1423.02 | 2454.87 / 2952.47 | 2427.10 / 2451.19 |
| Warm reopen Figures tab selected | 1036.24 / 1548.53 | 2494.23 / 2993.84 | 2475.25 / 2491.53 |
| Warm reopen interaction ready | 1890.15 / 2379.99 | 6404.17 / 6838.51 | 10414.81 / 11991.68 |
| Warm reopen to usable figure | 2285.11 / 2387.13 | 6414.39 / 6849.06 | 10422.72 / 11999.14 |
| Warm reopen through decoded image and two paints | 2112.57 / 2410.02 | 6178.79 / 6504.59 | 10223.71 / 11604.96 |
| Source row highlight through two paints | 109.00 / 116.40 | 1377.60 / 1517.60 | 1035.40 / 1072.80 |
| Pointer click through verified selection and paint | 255.50 / 265.80 | 1323.60 / 1479.40 | 2124.00 / 2170.50 |

The per-format derived times use the same phase formula as the core benchmark. Each four-panel format stayed below 8,000 ms, including cold raster preparation for SVG and PDF.

| Server format budget | 10,000 | 100,000 | Mixed 100,000 |
| --- | --- | --- | --- |
| PNG | 922.13 / 923.65 | 4863.67 / 5316.22 | 3730.62 / 3885.65 |
| SVG | 577.38 / 582.37 | 3385.17 / 3710.72 | 4094.43 / 4677.10 |
| PDF | 815.95 / 829.39 | 3493.89 / 3801.78 | 4355.17 / 4709.35 |

The first usable chart preview stayed below 15,000 ms in all cases. The 100,000-row cases exceeded the 3,000 ms warm reopen and 200 ms row-highlight targets. The pointer timing includes independent response and selection checks. Layout acknowledgement stayed below 2,000 ms, while full artifact readiness exceeded 2,000 ms in all three cases.

### Memory

| Case | Backend lifetime peak (MiB) | Largest sampled browser working set (MiB) | Incomplete samples / total | Largest sum of browser process lifetime peaks (MiB) |
| --- | --- | --- | --- | --- |
| 10,000 | 433.80 | 1081.98 | 144 / 144 | 554.38 |
| 100,000 | 1217.07 | 1054.49 | 497 / 497 | 535.63 |
| Mixed 100,000 | 1222.82 | 1002.48 | 788 / 788 | 479.30 |

Backend peak is for the listener's lifetime, including earlier cases in the same run. Both 100,000-row measurements exceeded the 1,024 MiB backend reference. The browser sampler returned data with incomplete coverage in every sample, so the full synchronized browser peak is **Not verified**. The sum of observed process lifetime peaks is a separate statistic.

## What M9b should change first

### First: browser delays

These come first because the live run measured the largest delays here. No saving is estimated, because none of these paths has been profiled.

1. Warm reopen reached 12.00 s in the mixed case, 9.00 s over the 3,000 ms target. In that repeat, about 9.50 s elapsed between selecting Figures and the interaction becoming ready, so start with the figure interaction request and UI update.
2. Source-row highlight reached 1.52 s in the scientific 100,000-row case, 1.32 s over the 200 ms target.
3. Artifact readiness reached 12.53 s in the mixed case, while its layout acknowledgement stayed under 0.71 s. Profile source loading, the all-formats render and publication along that path.

The backend peak of about 1.2 GiB also exceeds its 1,024 MiB reference, so these changes should not add memory use.

### Then: margin on the eight budgets

All eight budgets were met. These are options if a future gate needs more margin, ranked by the smallest remaining time in either run.

1. Violin recompute had 670 ms of headroom. Strip point construction was the largest profiled step. A 10% reduction in the higher median for that step would save an estimated 142 ms.
2. Strip recompute had 956 ms of headroom. The higher point-construction median was 1,309 ms, so a 10% reduction would save an estimated 131 ms. In a strip-to-violin request sequence, reusing an immutable strip intermediate could separately avoid 624–752 ms of measured duplicate construction before lookup and copy costs.
3. Six-panel PDF had 1,723 ms of headroom, the smallest export margin. Saving 10% of the six-panel raster preparation median would give an estimated 299–334 ms per cold vector export. The repeated plan builds offer a separate opportunity. The second build of each kind totaled 630–673 ms in the four-panel request trace, before lookup and copy costs.

These three concern the budget figures. If M9b targets the whole chart request instead, its largest steps outside computation are drawing and encoding (about 1.5 s) and saving (0.8 to 1.1 s). Neither was profiled further, so no gain is estimated.

## Local verification

These commands ran from `V2.0/api`.

| Command | Result |
| --- | --- |
| `.venv/Scripts/python.exe -m ruff check labviz_api tests migrations scripts` | Exit 0 |
| `.venv/Scripts/python.exe -m ruff format --check labviz_api tests migrations scripts` | Exit 0, 266 files formatted as expected |
| `.venv/Scripts/python.exe -m mypy labviz_api tests migrations scripts` | Exit 0, 266 files checked |
| `.venv/Scripts/python.exe -m pytest` (first attempt) | Exit 1, 1,273 passed, 95 skipped, 11 failed, 40 errors |

The configured focused API suite ran from `V2.0` after the measurements and passed all 465 tests. The first full suite encountered unavailable storage services, local backup file errors, a scan of existing local planning files, and the PowerShell execution policy blocking recovery tests. PostgreSQL and MinIO integration tests are **Not verified locally**.

`npm run verify` from `V2.0/web` exited 0 in Command Prompt. Lint, type checking, all 707 tests and the production build passed. PowerShell refused to run its npm script shim on the first attempt. The configured lint, type check and unit-test commands also passed from `V2.0`.

## Run B diagnosis

The December 7 Run A replay used the original product code with timing probes. Run B applied two changes. The SQLite project, job and history lookups still expire records and sweep artifacts when expiry removes references. They skip the global sweep on an ordinary lookup. Explicit cleanup and the other existing maintenance callers still collect orphans. The figure workspace requests the source plan when the selected panel's Appearance inspector is visible and retains only the axes it uses.

The SQLite sweep acquires a write transaction and scans artifact references. A read-only probe on the Run A strip database timed the reference query at 224.43–226.33 ms over three calls with zero unreferenced objects. Reading the four digest columns together took 36.46–37.05 ms from the chart row and 29.67–30.04 ms for the three figure digests. Each column follows a large JSON field in its table. The repeated sweep inflated even small project and figure responses and serialized the write transactions of overlapping reads. In Run A, the figure interaction stage itself took at most 8.21 ms on reopen and 0.99 ms on highlight.

### Reopen request waterfall

Each cell in the timing columns gives median HTTP / API / response-body JSON read in milliseconds. Browser resource start times, transfer sizes, and per-repeat data are in the preserved reports under `outputs/v25-m9/m9b-run-a/` and `outputs/v25-m9/m9b-run-b/`. Response-body JSON read includes waiting for the body and browser decoding. API time ends at response headers and includes access and request handling. Concurrent request times overlap. The body size is the median decoded byte count for each case.

| Request | Strip / mixed bytes | Strip A | Strip B | Mixed A | Mixed B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Workspace | 18,100 / 18,100 | 1,067.8 / 1,058.0 / 0.8 | 69.2 / 62.7 / 0.8 | 2,119.4 / 2,113.2 / 0.5 | 38.0 / 31.6 / 0.6 |
| Projects sidebar | 363 / 363 | 1,347.1 / 1,340.3 / 0.2 | 28.4 / 20.5 / 3.7 | 3,664.6 / 3,658.8 / 0.2 | 22.1 / 15.5 / 0.2 |
| Research revision | 48,915 / 48,915 | 1,952.1 / 1,943.7 / 0.8 | 56.0 / 48.5 / 1.0 | 3,141.7 / 3,134.5 / 1.0 | 47.2 / 39.5 / 0.7 |
| Figure list | 435 / 435 | 1,095.9 / 1,075.9 / 0.3 | 77.7 / 57.3 / 0.2 | 2,610.0 / 2,590.7 / 0.2 | 73.3 / 64.6 / 0.3 |
| Board get | 2,085–2,086 / 2,071 | 561.4 / 545.5 / 0.2 | 35.5 / 21.4 / 0.4 | 1,056.6 / 1,038.1 / 0.3 | 41.5 / 21.5 / 0.2 |
| Figure sources | 523 / 1,228 | 568.5 / 562.9 / 0.3 | 62.8 / 55.8 / 0.5 | 1,594.5 / 1,590.0 / 0.2 | 54.1 / 47.1 / 0.5 |
| Interaction | ~502,000 / ~359,650 | 688.9 / 672.3 / 10.9 | 277.8 / 250.4 / 10.7 | 1,897.2 / 1,881.8 / 6.6 | 236.5 / 137.3 / 9.3 |
| Preview PNG | ~86,000 / ~147,000 | 2,140.4 / 2,133.1 / — | 321.9 / 312.2 / — | 2,626.9 / 2,619.5 / — | 299.3 / 291.8 / — |
| Preflight report | 115 / 115 | 2,288.4 / 2,280.7 / 0.35 (2) | In flight | 3,904.3 / 3,895.9 / 0.3 | 774.8 / 768.1 / 0.2 (1) |
| Source chart plan | 6,263,399 / — | 3,125.8 / 2,897.0 / 248.1 | — | — | — |

Numbers in parentheses give the count of preflight responses that finished by the highlight snapshot. Preflight was requested in all repeats. The available Run A preflight samples spent 702.27–1,099.80 ms in the check and 0.01–0.02 ms acquiring the execution lock. The one observed Run B completion spent 719.55 ms in the check and 0.02 ms acquiring the lock. The warm interactions reused the published index, with 0.00 ms lock wait at the recorded precision. No composed panel plan was fetched by the browser on reopen. The separate plan downloads used for hash diagnostics ran after highlight.

### Browser and memory comparison

Times are median / maximum in milliseconds. Memory is median / maximum of the three lifetime-peak readings in MiB. The caps come from the earlier M9A live baseline. The reload timer includes workspace readiness. The parallel paint audit also waits for image decoding and two animation frames.

| Step | Target | Strip A | Strip B | Mixed A | Mixed B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Document load event | — | 39.30 / 45.00 | 29.40 / 40.80 | 30.60 / 33.30 | 34.60 / 37.00 |
| Reload to workspace ready | — | 1,413.47 / 1,420.73 | 164.12 / 175.57 | 2,471.76 / 2,946.00 | 169.72 / 209.76 |
| Reload to Figures click completion | — | 1,460.23 / 1,462.95 | 279.73 / 280.31 | 2,518.43 / 2,996.38 | 296.14 / 326.68 |
| Reload to interaction status | — | 4,870.86 / 5,921.22 | 1,105.19 / 1,158.43 | 8,962.33 / 10,523.14 | 1,136.80 / 1,206.49 |
| Reload to decoded image and second paint | — | 6,029.98 / 6,257.47 | 928.46 / 1,081.73 | 10,032.89 / 10,322.60 | 808.67 / 882.94 |
| Warm reopen gate | 3,000 | 6,759.54 / 6,783.23 | 1,112.29 / 1,164.28 | 10,528.97 / 10,873.88 | 1,143.95 / 1,212.93 |
| Highlight HTTP | — | 974.50 / 1,097.00 | 305.20 / 349.60 | 1,105.00 / 2,653.80 | 54.00 / 117.10 |
| Highlight API | — | 922.79 / 1,089.52 | 258.71 / 284.94 | 1,091.49 / 2,648.50 | 34.93 / 38.16 |
| Highlight interaction and encoding | — | 0.49 / 0.51 | 0.62 / 0.77 | 0.39 / 0.99 | 0.38 / 0.94 |
| Highlight response-body JSON read | — | 0.40 / 0.80 | 0.20 / 0.20 | 0.30 / 0.40 | 0.30 / 0.50 |
| Highlight click to DOM commit | — | — | 312.70 / 357.10 | — | 61.00 / 126.90 |
| Highlight DOM commit to second paint | — | — | 4.30 / 7.10 | — | 10.30 / 11.40 |
| Highlight gate | 200 | 990.70 / 1,107.90 | 317.00 / 364.20 | 1,123.80 / 2,668.90 | 72.40 / 136.00 |
| Backend lifetime peak (MiB) | 1,217.07 / 1,222.82 | 1,216.36 / 1,216.59 | 1,213.22 / 1,214.01 | 1,218.48 / 1,218.84 | 1,218.44 / 1,219.84 |

Run B passed all six warm reopen samples and all three mixed highlights. The strip highlights took **317.0, 364.2 and 98.5 ms**, missing the 200 ms gate by **117.0 and 164.2 ms**. In the slow samples, HTTP accounted for 305.2 and 349.6 ms, of which 258.71 and 284.94 ms were inside the API timing. The preflight request had started and its response had yet to finish at the highlight snapshot. The measurements localize the remaining delay to request handling outside the interaction calculation. They do not resolve how much came from SQLite, process scheduling or concurrent preflight work.

The highlight responses carried about 3.9 kB for strip and 2.8 kB for mixed. Run B's browser script time across the highlight window peaked at 7.33 ms for strip and 10.11 ms for mixed. Layout peaked at 0.39 and 0.50 ms, respectively. These aggregate measurements cover the overlay, source table, Autocomplete and accordion. Component-level React render time was unverified in the production build. The DOM commit and image-decode audit include the actual UI and paint boundaries.

One Run A fixed-input renderer invocation overlapped the first mixed browser repeat. The timings are observed local results. The raw hashes from independently imported browser data vary with generated row identities, which also affect jitter. The fixed-input parity check below uses the same captured strip and mixed source results in both runs.

### Export and recompute budgets

The baseline here is M9A's `run-2.json`. Run B used the same benchmark script and fixture. Each sample was within its budget. Strip recompute's median rose 16.29% and its maximum still finished 1,118.92 ms below the limit. The benchmark recorded the same request call counts and a change in the dominant phase for some measurements.

| Measurement | Budget (ms) | M9A median / max (ms) | Run B median / max (ms) |
| --- | ---: | ---: | ---: |
| Four-panel PNG | 8,000 | 4,672.38 / 4,724.68 | 4,988.66 / 5,053.00 |
| Four-panel SVG | 8,000 | 3,608.84 / 3,749.50 | 4,023.20 / 4,031.63 |
| Four-panel PDF | 8,000 | 3,782.89 / 3,882.47 | 4,204.98 / 4,563.99 |
| Six-panel PNG | 10,000 | 7,041.82 / 7,429.05 | 7,882.88 / 8,203.20 |
| Six-panel SVG | 10,000 | 6,815.03 / 7,465.60 | 7,815.41 / 7,842.55 |
| Six-panel PDF | 10,000 | 7,073.62 / 7,704.11 | 7,994.40 / 8,075.83 |
| Strip recompute | 3,000 | 1,408.58 / 1,638.56 | 1,638.06 / 1,881.08 |
| Violin recompute | 3,000 | 1,991.76 / 2,330.02 | 2,011.47 / 2,163.52 |

### Fixed-input output hashes

The read-only Run A database capture retained the mixed board's frozen legacy line, strip and violin results in `outputs/v25-m9/m9b-fixed-input.json`. The strip case repeats the captured strip in all four panels. The mixed case uses the same saved ordering as the browser. The local hash harness pins Matplotlib's creation time with `SOURCE_DATE_EPOCH` and pins the SVG ID salt in the renderer context. It hashes the resulting native bytes without rewriting the exports or normalizing the panel plans.

All 14 hashes matched, covering SVG, PNG, PDF and each of four panel plans in both cases. Rendering the v2 projection of each v1 board produced the same 14 hashes. Full SHA-256 manifests are in `outputs/v25-m9/m9b-hash-run-a.json`, `outputs/v25-m9/m9b-hash-run-b.json` and `outputs/v25-m9/m9b-hash-v1-projection.json`.

### Measurement commands

| Directory | Command | Result |
| --- | --- | --- |
| `V2.0` | `node <live-e2e launcher> e2e/live-research-phase5-performance.spec.ts` | Run A and Run B each reported all three Playwright cases passing, with three repeats per case. Both launchers stalled during teardown. Interrupting each owned session returned exit 1. |
| `V2.0` | `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-a` | Exit 0. Both manifests recorded before product edits. |
| `V2.0/api` | `.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-b.json --compare run-2.json` | Exit 0. All eight budgets passed. Report saved at `outputs/v25-m9/run-b.json`. |
| `V2.0` | `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-b run-a` | Exit 0. All 14 hashes matched. |
| `V2.0` | `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py v1-projection run-b --project-v1` | Exit 0. Both v1 boards and their v2 projections had identical output hashes. |

The launcher was unchanged. The marker was removed after Run B. Browser measurements used temporary server timing headers, which were removed after collection. The final spec keeps the opt-in timing diagnostics. The direct plan requests and raw export capture used during diagnosis were removed from the spec.

### Run B local checks

| Directory | Command | Result |
| --- | --- | --- |
| `V2.0/api` | `.venv/Scripts/python.exe -m ruff check labviz_api tests migrations scripts` | Exit 0. |
| `V2.0/api` | `.venv/Scripts/python.exe -m ruff format --check labviz_api tests migrations scripts` | Initial exit 1 flagged one new test line. After formatting, exit 0 with 266 files checked. |
| `V2.0/api` | `.venv/Scripts/python.exe -m mypy labviz_api tests migrations scripts` | Exit 0 with 266 files checked. |
| `V2.0` | `api\.venv\Scripts\python -m ruff check api/labviz_api api/tests api/migrations api/scripts` | Exit 0. |
| `V2.0` | `api\.venv\Scripts\python -m ruff format --check api/labviz_api api/tests api/migrations api/scripts` | Exit 0 with 266 files checked. |
| `V2.0` | `api\.venv\Scripts\python -m mypy --config-file api/pyproject.toml api/labviz_api api/tests api/migrations api/scripts` | Exit 0 with 266 files checked. |
| `V2.0/web` | `npm.cmd run lint` | Exit 0. |
| `V2.0/web` | `npm.cmd run typecheck` | Initial exit 1 flagged a readonly test fixture. After correcting the fixture type, exit 0. |
| `V2.0/web` | `npm.cmd run test` | Exit 0. 708 passed across 41 files. |
| `V2.0/web` | `npm.cmd run test -- --run src/features/workspace/research-figure-workspace.test.tsx` | Exit 0. One focused test passed. |
| `V2.0` | `cmd.exe /d /c npm --prefix web run lint` | Exit 0. |
| `V2.0` | `cmd.exe /d /c npm --prefix web run typecheck` | Exit 0. |
| `V2.0` | `cmd.exe /d /c npm --prefix web run test` | Exit 0. 708 passed across 41 files. |
| `V2.0` | `cmd.exe /d /c npm --prefix web run test:e2e -- e2e/analysis-guidance.spec.ts --project=chromium` | One case passed. Teardown stalled and interrupting the owned session returned exit 1. |
| `V2.0/api` | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_figure_spec.py tests/test_research_figure_board.py tests/test_research_figure_composition.py tests/test_research_figure_index.py tests/test_research_figure_jobs.py tests/test_local_artifact_migration.py tests/test_preflight.py` | Exit 0. FigureSpec, figure routes, preflight, artifact expiry and deletion regressions passed. |

The configured API batch ran from `V2.0` and exited 0, including render-plan parity and research contract tests.

```powershell
api\.venv\Scripts\python -m pytest -q -p no:cacheprovider -c api/pyproject.toml --rootdir api api/tests/test_stats_survival.py api/tests/test_stats_contingency.py api/tests/test_plan_classic.py api/tests/test_plan_parity.py api/tests/test_p1_2_analysis.py api/tests/test_v22_statistics.py api/tests/test_analysis_memo.py api/tests/test_research_xy.py api/tests/test_research_fits.py api/tests/test_capabilities.py api/tests/test_v22_samples.py api/tests/test_architecture_boundaries.py api/tests/test_v25_reference_fixtures.py api/tests/test_research_charts.py api/tests/test_research_contract.py api/tests/test_render_plan.py api/tests/test_figure_layout.py api/tests/test_stats_association.py api/tests/test_stats_groups.py api/tests/test_plan_notes.py
```

The process and port check confirmed the recorded launcher, server and browser processes had exited. Ports 8000, 3100 and 3101 were free and the opt-in marker was absent. The benchmark and hash processes exited 0.

PostgreSQL and MinIO tests are **Not verified locally**.

### Retry isolation and highlight scheduling

The in-process probe used the same four-panel strip sources with the real API access checks, SQLite store and warmed interaction index. It ran highlights during each preflight, then repeated the same lookup with preflight finished. It measured API round trips without the browser or proxy. Raw timestamps, thread CPU readings and cyclic-GC events are in `outputs/v25-m9/m9b-isolate-sampled/timings.json`. The probe ran with `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-isolate.py m9b-isolate-sampled` and exited 0.

| Phase (ms, median / max) | Preflight in flight (69) | Preflight finished (69) |
| --- | ---: | ---: |
| Highlight request | 50.69 / 1,290.78 | 50.43 / 65.99 |
| Project lookup | 11.51 / 556.02 | 17.93 / 31.24 |
| Job lookup | 8.53 / 505.40 | 12.69 / 14.26 |
| Expiry cleanup per lookup | 5.10 / 440.30 | 7.02 / 15.40 |
| Interaction calculation | 1.37 / 1.79 | 1.36 / 1.96 |

Preflight consumed 3.00–3.34 s of thread CPU in this probe. The slow lookup phases had low thread CPU. The longest cyclic-GC event was 37.39 ms, and some of the longest requests had no overlapping collection. The probe reproduced contention from concurrent preflight. It did not separate SQLite lock wait from time waiting to resume Python execution.

The inspector now starts automatic preflight after its initial lookup settles and a one-second quiet interval. Selection, paging, and an unsettled filter reset the interval until the request starts. Once started, the report uses its existing cache and remains available while the user continues selecting. This schedules the existing check without changing its findings or the click-to-paint metric. Project deletion now sweeps after the database commit. Share and auth-session lookups enforce expiry and skip the global artifact sweep on ordinary reads.

### Run B retry results

The retry reports are in `outputs/v25-m9/m9b-run-b-retry/`. The table compares Run A and both Run B attempts using the same timing boundaries. Each case contains three repeats.

| Case and metric | Limit | Run A median / max | Initial Run B median / max | Retry samples in order | Retry median / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strip reopen (ms) | 3,000 | 6,759.54 / 6,783.23 | 1,112.29 / 1,164.28 | 1,269.77, 1,253.51, 677.54 | 1,253.51 / 1,269.77 |
| Strip highlight (ms) | 200 | 990.70 / 1,107.90 | 317.00 / 364.20 | 70.7, 69.5, 79.3 | 70.70 / 79.30 |
| Strip backend peak (MiB) | 1,217.07 | 1,216.36 / 1,216.59 | 1,213.22 / 1,214.01 | 1,210.31, 1,210.39, 1,211.88 | 1,210.39 / 1,211.88 |
| Mixed reopen (ms) | 3,000 | 10,528.97 / 10,873.88 | 1,143.95 / 1,212.93 | 1,208.17, 702.36, 1,250.72 | 1,208.17 / 1,250.72 |
| Mixed highlight (ms) | 200 | 1,123.80 / 2,668.90 | 72.40 / 136.00 | 71.9, 65.1, 69.4 | 69.40 / 71.90 |
| Mixed backend peak (MiB) | 1,222.82 | 1,218.48 / 1,218.84 | 1,218.44 / 1,219.84 | 1,213.21, 1,216.32, 1,216.82 | 1,216.32 / 1,216.82 |

All six large reopens and highlights met their limits. The strip highlight HTTP median / maximum was 53.5 / 58.5 ms and mixed was 48.7 / 59.8 ms. The API log recorded seven completed board preflight responses across the nine repeats. The test navigates away after its checks, which can end the quiet interval before automatic preflight starts. A focused browser-component test waits through that interval and checks that the report appears.

`node <live-e2e launcher> e2e/live-research-phase5-performance.spec.ts` reported all three cases passed. The launcher stalled during teardown. Interrupting the owned session returned exit 1. The marker was removed and ports 8000 and 3101 were free afterwards.

The retry changed when the browser requests preflight and when deletion collects unreferenced files. The backend preflight calculations, rendering and figure persistence paths were unchanged. A fresh run from `api/` with `.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-b-retry.json --compare run-2.json` exited 0 and saved `outputs/v25-m9/run-b-retry.json`. The script reports overruns in its table and still exits 0. All eight maxima exceeded their budgets.

| Measurement | Budget (ms) | Retry median / max (ms) | Maximum over budget (ms) |
| --- | ---: | ---: | ---: |
| Four-panel PNG | 8,000 | 14,338.68 / 14,341.12 | 6,341.12 |
| Four-panel SVG | 8,000 | 11,367.78 / 11,408.35 | 3,408.35 |
| Four-panel PDF | 8,000 | 11,849.93 / 12,345.34 | 4,345.34 |
| Six-panel PNG | 10,000 | 22,115.56 / 22,154.34 | 12,154.34 |
| Six-panel SVG | 10,000 | 21,722.77 / 21,915.24 | 11,915.24 |
| Six-panel PDF | 10,000 | 22,301.53 / 22,520.11 | 12,520.11 |
| Strip recompute | 3,000 | 4,804.16 / 5,616.57 | 2,616.57 |
| Violin recompute | 3,000 | 6,095.92 / 6,158.74 | 3,158.74 |

The retry benchmark used the same script and fixture as M9A. The request trace kept the same call counts and dominant phases. The timed budgets use the direct rendering and recompute paths, which do not run browser preflight or project lookup. The extra time was measured in those core paths, including geometry construction and strip point construction. The cause of the slowdown in the unchanged workload was not measured. The export and recompute gate remains blocked.

The retry repeated `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-b-retry run-a` and exited 0. All 14 fixed-input hashes matched.

| Retry check | Result |
| --- | --- |
| `api\.venv\Scripts\python -m ruff check api/labviz_api api/tests api/migrations api/scripts` | Exit 0. |
| `api\.venv\Scripts\python -m ruff format --check api/labviz_api api/tests api/migrations api/scripts` | Exit 0, 266 files. |
| `api\.venv\Scripts\python -m mypy --config-file api/pyproject.toml api/labviz_api api/tests api/migrations api/scripts` | Exit 0, 266 files. |
| `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_local_artifact_migration.py` from `api/` | Exit 0, nine tests. |
| `npm.cmd run test -- --run src/features/workspace/research-figure-inspector.test.tsx` from `web/` | Exit 0, one focused test. |
| `cmd.exe /d /c npm --prefix web run lint` | Exit 0. |
| `cmd.exe /d /c npm --prefix web run typecheck` | Exit 0. |
| `cmd.exe /d /c npm --prefix web run test` | Exit 0, 709 tests across 42 files. |
| `cmd.exe /d /c npm --prefix web run test:e2e -- e2e/analysis-guidance.spec.ts --project=chromium` | One case passed. Interrupting the stalled teardown returned exit 1. |
| `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_figure_spec.py tests/test_research_figure_board.py tests/test_research_figure_composition.py tests/test_research_figure_index.py tests/test_research_figure_jobs.py tests/test_local_artifact_migration.py tests/test_preflight.py` from `api/` | Exit 0, 132 tests. |

The resumed attempt reran the configured API command listed above. All 465 tests passed in 266.56 s with exit 0. The earlier interrupted sessions had partial results only.

Ports 8000, 3100 and 3101 were free after teardown. The recorded launcher, API and browser processes had exited, and the opt-in marker was absent.

### Highlight while preflight is in flight

The separate `live-preflight-overlap.opt-in` marker enables an additional reload after the regular measurements. It waits for the inspector's preflight request and measures a source-row highlight through the second paint opportunity. Playwright records network request start and response-header time. The browser records the actual click on the same epoch clock. Only clicks between those network timestamps count as overlap. The regular reopen, highlight and memory measurements keep their original boundaries.

Both measurements use `node <live-e2e launcher> e2e/live-research-phase5-performance.spec.ts` from `V2.0`. All three baseline cases passed their assertions. The launcher stalled in teardown and interruption returned exit 1. Earlier reports are preserved at `outputs/v25-m9/m9b-before-overlap/` and the baseline diagnostic is at `outputs/v25-m9/m9b-overlap-before/`.

| Case | Baseline overlap samples (ms) | Samples above 200 ms |
| --- | --- | --- |
| Strip | 174.4, 194.0, 361.4 | 361.4 (+161.4) |
| Mixed | 331.6, 258.3, 223.4 | 331.6 (+131.6), 258.3 (+58.3), 223.4 (+23.4) |

All six baseline clicks arrived before response headers. They landed 11.26 to 17.67 ms after the corresponding request began. The earlier isolation measurements show the expensive first preflight can delay interaction requests that go through the same API process.

The API now keeps one report per application instance. The key contains project, saved board, requested width and TIFF DPI. The route checks access before reuse. Project deletion clears a matching entry and prevents a preflight already running from filling it again. First requests still inspect the source plans and figure artifacts. The focused test runs the real preflight and verifies report equality, cache key variation, eviction and access after deletion.

The final diagnostic reserved 601 DPI for the two extra reloads on each newly saved board. Normal requests used the default 600 DPI and could already have run before the diagnostic. The first 601 DPI request therefore missed the cache. The second used the identical key, and the spec asserted that the two reports were equal. Both reloads took place after the regular timing and memory samples for that repeat.

| Case and metric | Before cache, three repeats | After cache, three repeats | Limit |
| --- | ---: | ---: | ---: |
| Strip reopen (ms) | 854.09, 1,406.61, 601.78 | 796.13, 600.51, 555.43 | 3,000 |
| Strip regular highlight (ms) | 72.2, 64.9, 76.2 | 82.2, 61.2, 59.9 | 200 |
| Strip first-preflight overlap (ms) | 174.4, 194.0, 361.4 | 102.1, 88.5, 276.8 | 200 |
| Strip cached-preflight overlap (ms) | — | 119.9, 87.7, 87.1 | 200 |
| Strip backend peak (MiB) | 1,219.98 max | 1,215.95 max | 1,217.07 |
| Mixed reopen (ms) | 623.69, 633.39, 562.73 | 633.24, 682.61, 732.20 | 3,000 |
| Mixed regular highlight (ms) | 53.8, 56.6, 82.5 | 73.4, 67.4, 67.0 | 200 |
| Mixed first-preflight overlap (ms) | 331.6, 258.3, 223.4 | 235.9, 66.2, 280.1 | 200 |
| Mixed cached-preflight overlap (ms) | — | 106.8, 80.7, 74.1 | 200 |
| Mixed backend peak (MiB) | 1,221.00 max | 1,221.09 max | 1,222.82 |

The baseline overlap requests each ran full preflight because the cache was absent. All twelve final diagnostic clicks had `InFlightAtClick = 1`. First requests reached response headers in 758.02–1,169.15 ms. Cached requests took 31.59–98.12 ms to reach headers, and all cached highlights passed. First-preflight highlights still blocked acceptance. Strip repeat 3 missed by 76.8 ms, and mixed repeats 1 and 3 missed by 35.9 and 80.1 ms. These requests still inspect the full stored panel plans and artifacts in the same API process that serves the highlight request. As the earlier isolation showed, that concurrent work can delay highlighting. The cache removes repeat inspection for a matching key.

All three cases passed their assertions on the final live run. The launcher stalled during teardown and interrupting its owned session returned exit 1. The reports are in `outputs/v25-m9/m9b-overlap-after/`. The interrupted earlier run is preserved at `outputs/v25-m9/m9b-overlap-interrupted/`. Both markers were removed, and ports 8000, 3100 and 3101 were free.

### Standalone final backend benchmark

Before the run on 2026-12-10 at 11:25:04 local time, `powercfg.exe /getactivescheme` reported the Performance plan. Four one-second `Get-Counter` samples of total CPU load were 3.73%, 5.39%, 3.17% and 0.65%. The corresponding processor performance counter was 79.28%, 89.77%, 81.26% and 64.27%. Over the sample window, `Get-Process` CPU-time deltas ranked the snapshot PowerShell process first at 1.078 s, then two unrelated desktop processes at 0.109 s each and four more at 0.062 s each. The benchmark ran alone after the launcher, API and browser had exited. Power settings and other processes were left as found.

From `api/`, `.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-b-final.json --compare run-2.json` exited 0. All eight budgets passed. The previous reports and the final report are preserved together in `outputs/v25-m9/`. The slowdown from the prior retry did not recur under the recorded conditions.

| Workload | Budget (ms) | Run B median / max (ms) | Retry median / max (ms) | Final median / max (ms) |
| --- | ---: | ---: | ---: | ---: |
| Four-panel PNG | 8,000 | 4,988.66 / 5,053.00 | 14,338.68 / 14,341.12 | 4,751.38 / 4,791.05 |
| Four-panel SVG | 8,000 | 4,023.20 / 4,031.63 | 11,367.78 / 11,408.35 | 3,834.29 / 3,871.14 |
| Four-panel PDF | 8,000 | 4,204.98 / 4,563.99 | 11,849.93 / 12,345.34 | 4,012.05 / 4,155.29 |
| Six-panel PNG | 10,000 | 7,882.88 / 8,203.20 | 22,115.56 / 22,154.34 | 7,111.14 / 7,673.46 |
| Six-panel SVG | 10,000 | 7,815.41 / 7,842.55 | 21,722.77 / 21,915.24 | 7,375.99 / 7,506.18 |
| Six-panel PDF | 10,000 | 7,994.40 / 8,075.83 | 22,301.53 / 22,520.11 | 7,468.11 / 7,678.97 |
| Strip recompute | 3,000 | 1,638.06 / 1,881.08 | 4,804.16 / 5,616.57 | 1,489.06 / 1,764.19 |
| Violin recompute | 3,000 | 2,011.47 / 2,163.52 | 6,095.92 / 6,158.74 | 1,854.04 / 1,949.55 |

### Final verification

| Command | Result |
| --- | --- |
| `api\.venv\Scripts\python -m ruff check api/labviz_api api/tests api/migrations api/scripts` | Exit 0 after wrapping the long test line. |
| `api\.venv\Scripts\python -m ruff format --check api/labviz_api api/tests api/migrations api/scripts` | Exit 0, 266 files. |
| `api\.venv\Scripts\python -m mypy --config-file api/pyproject.toml api/labviz_api api/tests api/migrations api/scripts` | Exit 0, 266 files. |
| Configured API pytest batch listed above | Exit 0, 465 tests in 133.80 s wall time. The batch ran alone. |
| `.venv/Scripts/python.exe -m pytest -o addopts= -q -p no:cacheprovider tests/test_research_figure_board.py tests/test_preflight.py tests/test_local_artifact_migration.py` from `api/` | Exit 0, 44 tests in 48.47 s. |
| `cmd.exe /d /c npm --prefix web run lint` | Exit 0. |
| `cmd.exe /d /c npm --prefix web run typecheck` | Exit 0. |
| `cmd.exe /d /c npm --prefix web run test` | Exit 0, 709 tests across 42 files. |
| `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-b-final run-a` | Exit 0. All 14 fixed-input hashes matched Run A. |

## Run C check

From `V2.0/api`, `.venv/Scripts/python.exe -m scripts.measure_v25_m9 --output run-c.json --compare run-2.json` exited 0. The report is in `V2.0/outputs/v25-m9/run-c.json`. All eight limits were met across three repetitions at 100,000 rows. The export budget samples time direct rendering. The separate request trace also exercised the deferred build and counted the same calls as Run 2.

| Measurement | Limit (ms) | Median (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: |
| Four-panel PNG | 8,000 | 3,689.95 | 4,902.73 |
| Four-panel SVG | 8,000 | 2,946.64 | 3,828.72 |
| Four-panel PDF | 8,000 | 3,215.58 | 3,977.25 |
| Six-panel PNG | 10,000 | 5,976.31 | 7,853.47 |
| Six-panel SVG | 10,000 | 6,666.68 | 7,436.06 |
| Six-panel PDF | 10,000 | 6,852.95 | 7,646.13 |
| Strip recompute | 3,000 | 1,281.40 | 1,622.69 |
| Violin recompute | 3,000 | 1,488.97 | 1,961.06 |

The parity matrix from `V2.0/api` (`.venv/Scripts/python.exe -m scripts.run_v22_matrix --output ../outputs/v25-m9/run-c-matrix.json`) exited 0 with 342 parity cases passed across 38 files. From `V2.0`, `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-c run-a` and `api/.venv/Scripts/python.exe outputs/v25-m9/m9b-hash-outputs.py run-c-v1-projection run-c --project-v1` both exited 0. All 14 fixed-input hashes matched Run A and all 14 matched the corresponding v2 projection.
