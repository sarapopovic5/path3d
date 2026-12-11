# path3d

3D reconstruction of large tissues at cellular resolution from serially sectioned H&E whole slide images.

Based on the original [CODA](https://github.com/ashleylk/CODA) pipeline (Kiemen et al., *Nature Methods*, 2022), reimplemented in Python.

A run takes a stack of whole-slide images, one section per file, registers the sections to one another, and builds a 3D volume from them. Two kinds of volume can be built from the same registration; a run produces either or both (see [Which run](#which-run)).

- [Which run](#which-run): the full tissue volume and the cell neighbourhoods volume
- [Running on Nibi](#running-on-nibi): instructions for setting up and running the pipeline on Nibi cluster
- [Outputs](#outputs): what every file is
- [Installing on a desktop](#installing-on-a-desktop): for viewing and development
- [Acknowledgements](#acknowledgements)

---

## Which run

| | Tissue volume | Cell neighbourhoods volume |
|---|---|---|
| **Labels each voxel as** | A tissue class: epithelium, stroma, red blood cells, intraluminal secretion (or background) | A tissue neighbourhood: epithelium, immune, stroma, acellular |
| **Model** | DPT decoder on UNI2-h, trained on annotated H&E | Classifier on UNI2-h embeddings, trained against Xenium spatial transcriptomics |
| **Resolution** | Pixel-level label maps (0.5 µm/px), assembled into 8 µm voxels | One prediction per 32 µm tile |
| **Also gives** | Every nucleus (Cellpose), with its 3D position and tissue class | Per-class probabilities, not just a label |
| **Quantification** | Class volumes, cell densities, lesions and their shape, radial profiles, nuclear neighbourhoods | Class volumes summed from the probabilities |
| **Answers** | Where is the tumour, how big and what shape are the lesions, how dense are the cells | Where are immune cells relative to tumour and stroma |
| **Time, 147 sections** | About 4.5 hours | Not yet timed on a full block |
| **Tissue types** | HGSC; others need a trained decoder ([Adding a tissue type](#adding-a-tissue-type)) | HGSC only, one scanner ([model card](docs/niches/MODEL_CARD.md)) |

`RUN` in the run's settings file picks one: `tissue` (the default), `niches`, or `both`. Both share the registration step, so `both` costs less than two separate runs, and the niche volume then also carries the tissue volume's nuclei.

---

## Running on Nibi

The steps below are written for [Nibi](https://docs.alliancecan.ca/wiki/Nibi) and follow the Alliance's [Apptainer page](https://docs.alliancecan.ca/wiki/Apptainer). path3d runs from an Apptainer image rather than a venv: the image holds Python 3.10, a JRE for VALIS, and the libvips and OpenSlide libraries. Steps 1–3 are done once per user; steps 4–9 once per run.

### 0. Requirements

- **An Alliance account** with a compute allocation (`def-xxx`) on Nibi.
- **Access to [`MahmoodLab/UNI2-h`](https://huggingface.co/MahmoodLab/UNI2-h)** on Hugging Face. Both models are built on this encoder, and it is gated: access is requested from the model page with a Hugging Face account, and a read token is created under *Settings → Access Tokens* once access is approved.
- **The slides on Nibi**, under `/project` or `/scratch`, one section per file (formats [below](#supported-formats)).

The trained segmentation and niche models ship with the repository. The checkout, the slides and the outputs all belong under `/project` or `/scratch`: those are the filesystems the container can see, and `/home` deliberately is not mounted.

### 1. Get the code

```bash
cd ~/projects/<def-xxx>/active/<your-folder>
git clone git@github.com:sarapopovic5/path3d.git
cd path3d
```

### 2. Build the image

The build runs inside an interactive job, not on a login node. Apptainer's cache and temp directories must be on local disk, so they go in the job's `$SLURM_TMPDIR`. `APPTAINER_BIND=' '` stops host paths being mounted during the build. From the checkout root:

```bash
salloc --account=<def-xxx> --time=1:00:00 --cpus-per-task=4 --mem=16G
module load apptainer
export APPTAINER_CACHEDIR=$SLURM_TMPDIR/apptainer/cache APPTAINER_TMPDIR=$SLURM_TMPDIR/apptainer/tmp
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
APPTAINER_BIND=' ' apptainer build path3d.sif hpc/path3d.def
exit
```

The build ends by running the image's self-test. It reports `cuda_available=False`, which is expected because the build job has no GPU.

The Slurm jobs run the checkout's `src/`, not the copy inside the image, so pulling new code does not need a rebuild. A rebuild is needed only when the dependencies change (`pyproject.toml` or `hpc/container-constraints.txt`). The image records every installed version in `/opt/path3d/pip-freeze.txt`.

### 3. One-time setup: container home, Hugging Face login, model downloads

The container gets its own home directory, which holds the Hugging Face token and the model caches (about 4 GB) and persists between jobs. Because it holds a personal token, it belongs in `$HOME`, not a shared `/project` space:

```bash
P3HOME=$HOME/path3d-home
mkdir -p $P3HOME && chmod 700 $P3HOME
```

A dedicated folder keeps the rest of `$HOME` out of the container. `P3HOME=$HOME` also works, and reuses a Hugging Face login already made there. Either way, the downloads below and the run's settings file must use the same `P3HOME`: the jobs read the models from that folder's cache and never from the internet.

Then, from the checkout root on a login node, log in and download everything the jobs need. **Compute nodes run the model steps offline**, so anything missing from the cache makes a job fail.

```bash
module load apptainer
A="apptainer run -C -W ${SLURM_TMPDIR:-/tmp} -B /project -B /scratch --home $P3HOME --pwd $(pwd -P) path3d.sif"
$A -c "from huggingface_hub import login; login()"     # paste the read token
$A -c "from huggingface_hub import snapshot_download as d; d('MahmoodLab/UNI2-h')"
$A -c "from cellpose import models; models.CellposeModel(gpu=False, pretrained_model='cpsam_v2')"
$A -c "from valis import registration as r; r.init_jvm(); r.kill_jvm()"
```

The last line fetches the Bio-Formats jars VALIS needs. On Nibi the `-B` options print a harmless "destination is already in the mount point list" warning, since Nibi binds `/project` and `/scratch` already.

### 4. Make a manifest

The manifest is a CSV listing the slides. **Row order is z order**: row 0 is the first section in the block. `create_manifest` writes it, sorting the files by name with numbers compared as numbers (`s_9` before `s_10`):

```bash
$A -c "
from path3d.slide_io import create_manifest
create_manifest('/project/<def-xxx>/<slides folder>', 'manifest.csv')
"
```

The CSV has one row per slide, with columns `section_index` (0, 1, 2, ...), `filename` and `path`.

When some sections in the block were never imaged, `section_numbers=[...]` adds a `section_number` column: each slide's serial number in the block, one per file in row order. Consecutive imaged sections differ by 1, so a jump (78, 79, 82) leaves a gap of the right size in z instead of closing it up.

**Check the order in the CSV before running.** Filename order is not always cutting order, and a swapped pair of rows registers badly without raising any error. Paths should be spelled `/project/...` or `/scratch/...` (as `realpath` prints them); the `~/projects/...` spelling is a symlink that may not resolve inside the container.

### 5. Configure the run

Each run is described by a settings file of plain shell assignments. The template is `scripts/slurm/hpc.env.example`:

```bash
cp scripts/slurm/hpc.env.example my_run.env
```

Its structure, with the values to fill in:

```bash
RUN=tissue                               # tissue, niches or both (see "Which run")

ACCOUNT=def-xxx                          # the allocation
REPO=/project/<def-xxx>/<your-folder>/path3d    # the checkout
SIF=$REPO/path3d.sif                     # the image from step 2
P3HOME=$HOME/path3d-home                 # the container home from step 3

MANIFEST=/project/.../manifest.csv       # from step 4
OUTDIR=$SCRATCH/path3d_runs/<run name>   # a new, empty folder for every run

SECTION_THICKNESS_UM=4                   # how the block was cut (see below)
SAMPLING_INTERVAL=2

N_TASKS=10                               # how many GPU jobs share the sections (see below)
```

The template has a few more settings, each commented; their defaults rarely need changing.

#### Section thickness and sampling interval

These two numbers set the distance between consecutive sections in z, and with it the voxel size, so they must match how the block was actually cut:

- `SECTION_THICKNESS_UM`: the thickness each section was cut at, in µm.
- `SAMPLING_INTERVAL`: every how many cut sections one was stained and scanned. `1` means every section; `2` means every second one, the others having gone to other stains or been discarded.

The spacing is their product. For 4 µm sections with every second one stained, `SECTION_THICKNESS_UM=4` and `SAMPLING_INTERVAL=2` put consecutive manifest rows 8 µm apart, and the volume is built from 8 µm voxels. Sections that were never imaged are handled by the manifest's `section_number` column (step 4), not by these settings. The registration job records both values, and every later job reads them from that record.

Caveat: CODA validated its quantification with 12 µm between analyzed sections (every third 4 µm section): skipping up to two sections kept the error in 3D cell counts and tissue composition below 5% (Kiemen et al., 2022). The same paper renders a structure at 48 and 96 µm spacing to illustrate how detail is lost as spacing grows. path3d has been run at 8 µm and has not been tested at wider spacing. Wider spacing still captures large-scale structure, but small structures can fall between sections, so lesion counts, shapes and connectivity, and cell density estimates become less reliable as spacing increases. 

#### Choosing `N_TASKS`

The per-section work runs as an array of GPU jobs, each taking every `N_TASKS`-th section. Each job gets 6 hours and takes about 12 minutes per section, so one job can finish about 25 sections. *(Number of sections) ÷ 20* leaves headroom: 20 jobs for a 150-section block. More jobs finish sooner at the same total cost.

Each job runs on a slice of an H100 (`nvidia_h100_80gb_hbm3_3g.40gb`, about half the GPU), with the cores and memory Nibi pairs with that slice.

#### Niche runs

The niche model predicts once every 32 µm across each section (`NICHE_STEP_UM`, default 32), which sets the niche volume's grid.

### 6. Submit

From the checkout root:

```bash
bash scripts/slurm/submit_all.sh my_run.env
```

This submits the stages as chained jobs, each starting only after the one it needs has succeeded, so one submission runs the whole pipeline:

| Stage | Job | Runs for | Does |
|-------|-----|----------|------|
| 1 `register` | CPU | every run | VALIS over the whole stack; saves the registration and the run's settings |
| 2 `sections` | GPU array | `tissue`, `both` | Each job warps, segments and detects nuclei in its share of the sections |
| 3 `volume` | CPU | `tissue`, `both` | The tissue volume and its quantification report, once every job in stage 2 has succeeded |
| 4 `niches` | GPU array | `niches`, `both` | Each job warps its sections again at the niche model's native resolution (~0.22 µm/px) and predicts their neighbourhoods. Needs only stage 1, so it runs alongside stage 2 |
| 5 `niches-volume` | CPU | `niches`, `both` | The niche volume under `$OUTDIR/neighbourhoods/`, once stage 4 has succeeded |

The script prints each job's ID.

### 7. Monitor

```bash
squeue -u $USER                                   # queued and running jobs
sacct -j <job id> --format=JobID,JobName%20,State,Elapsed,MaxRSS
tail -f $OUTDIR/logs/p3d_sections-<job id>_0.out  # follow one job of the array
```

Logs are in `$OUTDIR/logs/`, one file per job. The volume log prints `[QUANT] <step> done in Ns` as each analysis finishes.

### 8. Check that it finished

For a tissue run:

```bash
wc -l < $MANIFEST                                  # sections + 1 header line
ls $OUTDIR/label_maps/*_labels.png | wc -l         # one per section
ls $OUTDIR/nuclei/ | wc -l                         # one per section
grep -E "failed|skipped" $OUTDIR/quantification/report.md
```

`report.md` says near the top how many analysis steps completed, and its *Run log* table at the end lists every step with its status. A step can fail without failing the job, since each runs on its own, so the report is the record to check rather than the job state. The table's *Note* column gives the error.

For a niche run, `$OUTDIR/neighbourhoods/volume_build_metadata.json` lists every section with its status.

### 9. Copy back and view

The registered images are very large and are not needed for viewing, so they stay on Nibi. From a desktop:

```bash
rsync -av --exclude 'registered*' --exclude 'label_maps_raw' --exclude 'nuclei' \
    <user>@nibi.alliancecan.ca:/scratch/<user>/path3d_runs/<run>/ ./<run>/
```

Then, in an environment with the `viz` extra ([below](#installing-on-a-desktop)):

```python
from path3d.visualization import view_volume
view_volume("<run>/volume_8um.zarr")                                                    # tissue
view_volume("<run>/neighbourhoods/volume_niches_32um.zarr", tissue_type="HGSC_niches")  # niches
```

`quantification/report.md` reads on its own in any Markdown viewer.

### Rerunning part of a run

`submit_all.sh` takes the stage to start from. Starting later reuses everything already in `$OUTDIR` and skips finished sections, so only the missing work is redone:

```bash
bash scripts/slurm/submit_all.sh my_run.env sections        # stage 2 onwards
bash scripts/slurm/submit_all.sh my_run.env volume          # stage 3 only
bash scripts/slurm/submit_all.sh my_run.env niches          # stages 4-5
bash scripts/slurm/submit_all.sh my_run.env niches-volume   # stage 5 only
```

Starting from `niches` also adds a niche volume to a finished tissue run, reusing its registration. To redo only the quantification, without rebuilding anything, see [Rebuilding or requantifying](#rebuilding-or-requantifying).

### Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| The volume job stays pending with reason `DependencyNeverSatisfied` | A job in the sections array failed or ran out of time, so Slurm will never start the volume job. Find the failed job with `sacct`, read its log, `scancel` the volume job and resubmit from `sections` |
| A GPU job hits `TIME LIMIT` | Too many sections per job. Resubmit from the same stage (finished sections are skipped) and raise `N_TASKS` for the next run |
| `No such file` for a path starting `/home/...` | The path goes through the `~/projects` symlink. Use the `/project/...` spelling from `realpath`, in the manifest and in the settings file |
| A GPU job fails offline on Hugging Face, or with 401 / gated | UNI2-h is not in the cache, or the token lacks access. Redo step 3 on a login node |
| `... was trained on a different encoder` | The UNI2-h weights in the cache are not the ones the segmentation model was trained on (an upstream update, or a corrupt download). Delete `$P3HOME/.cache/huggingface` and redo step 3 |
| GPU jobs pending for hours with reason `Resources` or `ReqNodeNotAvail` | The H100 nodes are busy or down for maintenance; `sinfo` shows their state |
| The volume job runs out of memory | Raise `--mem` in `scripts/slurm/03_volume.sbatch` (128G handles a 147-section block) |
| The register job refuses to start because `OUTDIR` holds a volume | Each run needs its own `OUTDIR`; starting from a later stage reuses one |

### Expected time

Measured for a tissue run on a 147-section HGSC block (CZI, 4 µm sections, every second stained) with `N_TASKS=20`, November 2026:

| Stage | Wall time |
|-------|-----------|
| 1 register | 15 min |
| 2 sections | ~12 min per section; each job 1 h 20 – 1 h 40 |
| 3 volume | 3 h, mostly quantification |

In total about 4.5 hours from the jobs starting to the report, using about 30 GPU hours. The niche stages have not been timed on a full block yet.

---

## Outputs

Everything goes into `$OUTDIR` (`--out` for a single-process run).

### Tissue volume

| Path | Contents |
|------|----------|
| `volume_8um.zarr` | **The tissue volume.** SpatialData: `labels["tissue_labels"]` (one class per voxel) and `tables["nuclei"]` |
| `nuclei_8um.parquet` | Every nucleus, with its 3D coordinates in µm and its tissue class |
| `quantification/report.md` | **The readable summary**, with the tables below |
| `label_maps/NNNN_labels.png` | Per-section tissue labels on the registered canvas |
| `label_maps_raw/` | The same, before warping onto the registered canvas |
| `nuclei/` | Per-section nuclei tables |
| `registered/` | Registered sections (0.5 µm/px OME-TIFF). Large; not needed after the run |
| `section_transforms.pkl`, `volume_build_metadata.json` | Registration transforms and the run's settings, enough to rebuild the volume |
| `logs/` | One log per Slurm job |

`8um` is the voxel size, `SECTION_THICKNESS_UM × SAMPLING_INTERVAL`.

`quantification/` holds `report.md` and a table per analysis. Tissue classes only: `space` (background) never appears, and every fraction is a fraction of tissue.

| File | One row per | What it measures |
|------|-------------|------------------|
| `volumetrics.csv` | class | Volume (mm³), fraction of tissue, surface area |
| `density.csv` | class | Nuclei per mm³ |
| `lesions.csv` | lesion (connected epithelium) | Volume, surface area, shape descriptors, cell count and density, surrounding tissue composition |
| `radial_profile_lesion<id>.csv` | distance band | Tissue composition and cell density moving out from one lesion's surface, for lesions chosen across the size range |
| `surface_decorrelation_lesion<id>.csv` | threshold | How far along a lesion's surface nuclear features stay correlated |
| `nuclei_neighborhood.parquet` | nucleus | Each nucleus's local neighbourhood: tissue composition and cell density around it (Parquet: too large for CSV) |

### Niche volume

Under `$OUTDIR/neighbourhoods/`:

| Path | Contents |
|------|----------|
| `volume_niches_32um.zarr` | **The niche volume.** `images["niche_probabilities"]` (`c, z, y, x`), `labels["tissue_labels"]` (the most likely class), plus the tissue run's nuclei when `RUN=both` |
| `quantification/soft_volumetrics.csv` | Per-class volume summed from the probabilities |
| `quantification/per_section_profile.csv` | Per-section class areas |
| `label_maps/` | Per-section maps of the most likely class, plain and coloured |
| `niches/tiles/` | The model's per-tile predictions |
| `volume_build_metadata.json` | Every parameter, plus each section's status |

**Report the probabilities, not the most likely class.** Taking the top class everywhere under-calls rare classes: on one HGSC section it gave a sixteenth of the immune area the probabilities give. `soft_volumetrics.csv` is the volume to report.

The niche model's validation and limits are in its [model card](docs/niches/MODEL_CARD.md). [`docs/niches/INTEGRATION.md`](docs/niches/INTEGRATION.md) covers the decisions behind building it into a 3D volume.

### Rebuilding or requantifying

To quantify a finished tissue volume again (for example after a change to the quantification) without re-running registration or segmentation:

```python
import spatialdata
from path3d.quantification import run_quantification

sdata = spatialdata.read_zarr("run_out/volume_8um.zarr")
run_quantification(
    sdata, "run_out/quantification_v2", organ="HGSC", voxel_um=8.0,
    section_thickness_um=4.0, sampling_interval=2,
)
```

Writing to a new folder leaves the original report in place. To rebuild the volume itself from the per-section outputs, `path3d.volume.build_volume_from_run("run_out", output_path=...)` reuses the section thickness and interval the run recorded.

On Nibi, either runs inside the image: save the snippet as a file and pass it to `$A` from step 3, adding `--env PYTHONPATH=$(pwd -P)/src` so the checkout's code is used.

---

## Installing on a desktop

For viewing results and for development. path3d is not on PyPI; it installs from a clone:

```bash
git clone git@github.com:sarapopovic5/path3d.git
cd path3d
pip install -e ".[binaries,viz]"
```

The base install is the whole tissue pipeline. The extras:

| Extra | Adds |
|-------|------|
| `binaries` | Bundled OpenSlide and libvips, so nothing needs installing system-wide. Best left out where those libraries already exist: it ships builds only for mainstream platforms, and elsewhere pip tries to compile them and fails |
| `viz` | Interactive 3D viewing (napari + Qt). Kept separate because Qt is dead weight on a compute node |
| `niches` | The niche model |
| `all` | All of the above |

Registration needs a Java runtime (VALIS uses Bio-Formats).

### Conda development environment

`environment.yml` builds an env with every extra and a bundled JDK, so VALIS works without a system Java:

```bash
conda env create -f environment.yml
conda activate path3d
```

It installs the project with `pip install -e .[all,dev]`, so `pyproject.toml` stays the single source of truth for Python dependencies.

### One process, no Slurm

`scripts/run_full.py` runs a tissue run in one process, for small stacks or a desktop with a GPU; `--niches` adds the niche volume:

```bash
python scripts/run_full.py --manifest manifest.csv --out run_out \
    --section-thickness-um 4 --sampling-interval 2
```

`--help` lists every option.

---

## Supported formats

| Format | Extension | Backend |
|--------|-----------|---------|
| Aperio SVS | `.svs` | openslide |
| Hamamatsu NDPI | `.ndpi` | openslide |
| TIFF | `.tiff`, `.tif` | openslide |
| Leica SCN | `.scn` | openslide |
| 3DHISTECH MRXS | `.mrxs` | openslide |
| Zeiss CZI | `.czi` | aicspylibczi |

## The segmentation model

The segmentation model is UNI2-h with a DPT decoder trained on top; the encoder is frozen in training. UNI2-h's licence does not allow redistributing its weights, so the repository ships only the decoder, `src/path3d/models/dpt_v2_decoder.pt` (54 MB). At load time the encoder is rebuilt from the Hugging Face cache and checked against a fingerprint of the exact weights the decoder was trained on; a mismatch stops the run rather than segmenting with the wrong encoder.

A newly trained model is turned into a decoder the same way. On Nibi it runs inside the image, from the checkout root, in an interactive job with about 16 GB of memory (`salloc --account=<def-xxx> --time=0:30:00 --mem=16G`):

```bash
module load apptainer
apptainer run -C -W $SLURM_TMPDIR -B /project -B /scratch --home $P3HOME --pwd "$(pwd -P)" \
    --env PYTHONPATH="$(pwd -P)/src" path3d.sif \
    scripts/make_dpt_decoder.py dpt_new.pt src/path3d/models/dpt_v2_decoder.pt
```

`$P3HOME` is the container home from step 3, which must hold UNI2-h in its cache. The script refuses unless every encoder weight in the full checkpoint equals UNI2-h's published weights, then checks that the full and rebuilt models give identical output, and prints each check as it passes. A full checkpoint can also be used as it is, by setting `DPT_CKPT` in the settings file.

## Adding a tissue type

Only HGSC is set up. A new tissue type needs a segmentation decoder trained on it and an entry in `src/path3d/config.py`: its classes in `TISSUE_CLASSES` (index 0 is `space`, and the order must match the decoder's training labels) and a colour per class in `TISSUE_CLASS_COLORS`. It is then selected with `--tissue-type <name>`. The niche model is HGSC-only and does not carry over.

## Tests

```bash
pytest tests/                                    # no data needed
pytest tests/ --ome-tiff /path/to/0000.ome.tiff  # + one registered section
```

Tests that need real slides take the path at runtime and skip without it — no data location is ever committed.

---

## Acknowledgements

path3d builds on the following work: 

**Method**

- **CODA**, the pipeline path3d reimplements: Kiemen, A. L. et al. CODA: quantitative 3D reconstruction of large tissues at cellular resolution. *Nature Methods* 19, 1490–1499 (2022). [github.com/ashleylk/CODA](https://github.com/ashleylk/CODA)

**Models**

- **UNI / UNI2-h**, the encoder under both models, frozen weights: Chen, R. J. et al. Towards a general-purpose foundation model for computational pathology. *Nature Medicine* 30, 850–862 (2024). [huggingface.co/MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h)
- **DPT**, the segmentation decoder's architecture: Ranftl, R., Bochkovskiy, A. & Koltun, V. Vision Transformers for Dense Prediction. *ICCV* (2021).
- **Cellpose**, nuclear detection with the Cellpose-SAM model: Stringer, C. et al. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 18, 100–106 (2021); Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv* (2025). [github.com/MouseLand/cellpose](https://github.com/MouseLand/cellpose)
- **Tissue neighbourhood model**: Cook Lab; see the [model card](docs/niches/MODEL_CARD.md).

**Registration and image handling**

- **VALIS**, serial-section registration: Gatenbee, C. D. et al. Virtual alignment of pathology image series for multi-gigapixel whole slide images. *Nature Communications* 14, 4502 (2023). [github.com/MathOnco/valis](https://github.com/MathOnco/valis)
- **Bio-Formats**, used by VALIS to read slides: Linkert, M. et al. Metadata matters: access to image data in the real world. *Journal of Cell Biology* 189, 777–782 (2010).
- **OpenSlide**: Goode, A. et al. OpenSlide: a vendor-neutral software foundation for digital pathology. *Journal of Pathology Informatics* 4, 27 (2013).
- **libvips / pyvips**: Martinez, K. & Cupitt, J. VIPS – a highly tuned image processing software architecture. *IEEE ICIP* (2005).
- **aicspylibczi**, Zeiss CZI reading: Allen Institute for Cell Science.
- **torchstain**, Macenko stain normalisation: Barbano, C. A. & Pedersen, A. torchstain: a stain normalization library for PyTorch (2022); Macenko, M. et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI* (2009).

**Volumes, analysis and viewing**

- **SpatialData**: Marconato, L. et al. SpatialData: an open and universal data framework for spatial omics. *Nature Methods* 22, 58–62 (2025).
- **napari** and **napari-spatialdata**, 3D viewing: napari contributors, napari: a multi-dimensional image viewer for Python, [napari.org](https://napari.org).
- **PyTorch**, **timm** (Wightman, R., PyTorch Image Models), **Hugging Face Hub**, **scikit-image**, **SciPy**, **NumPy**, **pandas**, **scikit-learn**, **OpenCV**, **zarr** and **Apache Arrow**.

## License

MIT — see [LICENSE](LICENSE).
