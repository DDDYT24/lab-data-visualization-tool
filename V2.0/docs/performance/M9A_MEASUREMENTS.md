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
