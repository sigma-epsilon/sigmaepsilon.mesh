# Implementation plan for the data model proposal

**Implements:** [data-model-proposal.md](data-model-proposal.md). Section numbers (§) refer to the proposal.

**Status:** in progress (3.8 released, P6 in progress). Progress is tracked per work package in section 2.

**Baseline:** `main` at `ad942db`, version 3.4.3, Python ≥ 3.10.

---

## 1. Strategy

### 1.1 Two release tracks

The proposal has non-breaking changes, which can ship with deprecation warnings, and breaking ones, which it puts in the next major version. The plan splits the work along that line:

| Track | Releases | Content | Compatibility |
|---|---|---|---|
| **3.x** | 3.5 – 3.8 | bug fixes, class layout, fields and schemas, frames, ids, methods on a subtree | old names, keywords and string access keep working and warn |
| **4.0** | 4.0 | block configuration, plotting backends, persistence and versioning, removal of k3d, Plotly, `rotate` and every alias | breaking, no shims |

Persistence goes into 4.0 rather than 3.x. The saved format holds the block configuration (§3.12), and that configuration only exists from 4.0 on (§3.6 replaces today's `config` without a shim). Saving files in 3.x would mean either a format without configuration or a format version bump in the next release, and both leave files behind that need a migration from day one.

### 1.2 One change to the order of §6

§6 adds the access API on top of the Awkward record (step 3) and replaces the record with per-field columns later (step 7). This plan does both in phase P3: `core` and `data` are built over the new storage straight away. Building them over the zipped record first would mean writing the uniform values, the spec validation and the read-only views twice, and the record is what causes the problems of §2.4 in the first place. Awkward stays a dependency, for `JaggedArray` and the `to_ak` export.

### 1.3 Working rules

- One branch per phase, `phase/pN`, cut from `dev`. The work packages of the phase (the `Pn.m` items below) land on it one by one, as commits or as PRs into it, and the phase goes to `dev` in one PR when its exit criteria are met. Every work package keeps the full test suite green, with and without `NUMBA_DISABLE_JIT`. Phases released together (P3 and P4, P6 and P7) can share a branch.
- Branch names never start with `test/`: the remote has a branch named `test` (TestPyPI), so git can't create refs below it.
- Behaviour the proposal changes is first pinned by a test of today's behaviour, so the PR that changes it shows up as a deliberate edit of that test.
- Every public symbol goes through `__all__` and gets a NumPy-style docstring with a runnable example (`--doctest-modules` is on).
- Docs notebooks compute the numbers they show and declare every variable they use; `docs/source/notebooks/data_model.ipynb` is updated in every phase that changes what it describes.
- `solid.fem` is ported in step with each phase (section 4), against an editable install of the `mesh` branch, so a broken extension point shows up before a release.
- The example of §3.16 becomes an end-to-end test, `tests/design/test_full_picture.py`. Every line starts as `xfail`, and each phase turns on the lines it implements, so the test shows how far the implementation has got.

### 1.4 Releasing without breaking dependants

The promise to users is Semantic Versioning: code that runs on 3.4 without warnings keeps running on every 3.x release, and 4.0 removes only what 3.x warned about. The rules below keep that promise for the packages of the namespace and for code outside it.

#### Deprecations

- Every deprecation goes through one helper in `sigmaepsilon/mesh/_deprecation.py`, which warns with `stacklevel` pointing at the caller's line. The message names the replacement, the version that removes the old form (always 4.0), and the page of the migration guide (P8.2), e.g. ``"`PolyCell` is deprecated, use `CellData`; it is removed in 4.0. See <url>."``
- Renamed names and keywords warn with `DeprecationWarning`. Python shows it for calls made from `__main__` (scripts, notebooks) and in test runs, so it reaches users and the developers of dependent packages without flooding the users of those packages. Changes of behaviour (a fall-through that will raise, a default that will go away, block creation on read) warn with `FutureWarning`, which is always shown, because they change results rather than names.
- Nothing is removed in 4.0 that hasn't warned in at least one 3.x release. 3.8 is the transition release: everything P8.1 removes warns in 3.8, and every replacement exists in 3.8. Code that runs on 3.8 without warnings runs on 4.0.
- `mesh`'s own tests turn its deprecation warnings into errors (P2), so no internal code uses an old name.

#### Dependent packages

- The packages of the namespace cap their dependency on `mesh` at the next major version (`sigmaepsilon-mesh>=3.x,<4.0.0` in `solid.fem`, `solid.fourier` and `solid.material`), so publishing 4.0 never breaks an installed release of them. Third-party dependencies (NumPy, SciPy, ...) stay without upper caps, so the packages still install next to preinstalled ones (e.g. on Databricks); the cap only applies within the namespace, whose major releases are planned together. Each dependant lifts its cap to `<5.0.0` in a release made after it passes against the 4.0 candidate (P8.5).
- Each dependant gets a CI job that installs `mesh` from `dev` and runs its test suite with `mesh`'s `DeprecationWarning` and `FutureWarning` turned into errors (`-W error::DeprecationWarning:sigmaepsilon.mesh`, likewise for `FutureWarning`), so a use of an old name fails the job while 3.x still accepts it. The job is allowed to fail until the dependant is ported, and required afterwards.
- Packages outside the namespace are reached through the warnings, the changelog and the announcement below.

#### Release candidates

- 4.0 is published as `4.0.0rc1` (and further candidates as needed) to PyPI, not only to TestPyPI, because dependencies only resolve there. pip and uv skip pre-releases unless asked (`--pre`, `--prerelease=allow`), so nobody gets a candidate by accident.
- The candidate is final when the test suites of `solid.fem`, `solid.fourier` and `solid.material` pass against it, and their docs notebooks run.

#### After 4.0

- A `maint/3.x` branch, cut from the 3.8 tag, takes bug fixes for six months after 4.0 and publishes 3.8.x releases. The CircleCI publish job gets a branch filter for it.
- Read the Docs keeps a `3.x` version next to `stable` and `latest`, so 3.x users find their documentation.
- Pickles are not compatible across major versions: a pickle written by 3.x that refers to a removed class or alias doesn't load in 4.0. The changelog and the migration guide say so, and point to the file format of P7 as the way to keep meshes across versions.

#### Communication

- The changelog lists every deprecation under `Deprecated` in the release that adds it, and every removal under `Removed` in 4.0, each with its replacement.
- A pinned GitHub discussion announces the plan when 3.6 (the first release with deprecations) is published, links the migration guide as it grows, and announces the candidate and the date of 4.0.

---

## 2. Phases

Each phase lists its work packages, the files touched, the tests that close it, and its exit criteria.

**Tracking progress.** The `Status` column of each work package is `–` (not started), `in progress` or `done`, followed by the pull request that brought it to `dev` (`done (#PR)`), which for most packages is the PR of their phase. The heading of a phase says `not started`, `in progress` or `released in x.y`, and the status line at the top of the file names the current phase. Update the row in the commit that does the work, so the plan and the code never disagree.

### P0. Preparation (no release) — done

| # | Work | Files | Status |
|---|---|---|---|
| P0.1 | Add `pydantic>=2` as a direct dependency (today it only comes through `sigmaepsilon.math`). Add `typing_extensions` for `Self` (Python 3.10). The `hdf5` extra with `h5py` is added in P7.5, where it is first used. | `pyproject.toml`, `uv.lock` | done (#177) |
| P0.2 | Characterization tests for every finding of §2 that the proposal changes, each marked with the section it comes from. They assert today's behaviour where it is going to change, and are `xfail(strict=True)` where they assert the target behaviour of a bug. | `tests/design/test_audit_*.py` (new) | done (#179) |
| P0.3 | Benchmarks for the numbers quoted in §2: `to_ak` on 216k H8 cells (2.9 s), memory of shared frames (2160 bytes for 30 cells), and `topology()` / `volumes()` on a large mixed subtree. Plain scripts, not part of CI. | `benchmarks/` (new) | done (#180) |
| P0.4 | Inventory of what `solid.fem` and `solid.material` use from `mesh`: `_attr_map_`, `_wrapped`, `PolyCell`, `data_class`, `.db`, `_init_config_`, `pd`/`cd`, `coords=`/`topo=`. Kept as a checklist sorted by work package; each fem port PR copies the items of its phase. | `design/dependants-inventory.md` (new) | done (#180) |

**Exit:** characterization tests merged; the inventory lists every use site.

### P1. Bugs and pickling — release 3.5 (§2.7, §2.8, §6 step 1) — released in 3.6 (3.5 was not published)

| # | Work | Files | Status |
|---|---|---|---|
| P1.1 | `CellData.set_nodal_distribution_factors`: look up the key correctly and index with `_id`. | `data/celldata.py` | done (#181) |
| P1.2 | `AkWrapper.to_dict` / `to_list`: copy `fields` instead of extending the caller's list. | `data/akwrapper.py` | done (#181) |
| P1.3 | `IndexManager.generate`: advance the counter only by the ids generated beyond the queue. `recycle`: raise `ValueError` for ids not in use, negative ids and duplicates. | `indexmanager.py` | done (#181) |
| P1.4 | `PointCloud.closest` / `furthest`: return `self.inds[id]`. `index_of_furthest`: infer the frame from the shape of the input like `index_of_closest`; fix its docstring. | `space/pointcloud.py` | done (#181) |
| P1.5 | `pickle` and `deepcopy` of `PolyData`, `PointData` and cells through `__getstate__` / `__setstate__` (and `__reduce__` on `PolyData`, since `DeepDict.__reduce__` passes only the items). | `data/polydata.py`, `data/pointdata.py`, `data/celldata.py`, `data/polycell.py` | done (#181) |
| P1.6 | `pvplot` works on a copy of the resolved config instead of popping `color` from the stored one (§2.5, third bullet). The rest of §2.5 is fixed by P6. | `plotting/pvplot.py` | done (#181) |

**Tests:** the `xfail` tests of P0.2 for §2.7 and §2.8 pass and lose their marker; round-trip tests for `pickle` and `deepcopy` of a nested mesh with point data, cell data, frames and user fields.

**Exit:** release 3.5.

### P2. Class layout — release 3.6 (§3.15, §6 step 2) — released in 3.6

| # | Work | Files | Status |
|---|---|---|---|
| P2.1 | One set of type variables, `PointDataT`, `CellDataT`, `PolyDataT`, invariant, defined once in `typing/`. Old names (`PointDataLike`, `PolyCellLike`, `PolyDataLike`, `MeshDataLike`, `CellDataLike`) re-exported as aliases. | `typing/data.py`, `typing/__init__.py`, `data/celldata.py`, `data/polycell.py` | done (#181) |
| P2.2 | Merge `PolyCell` into `CellData`: every method of `PolyCell` moves to `CellData`, `CellData` becomes the class cell types subclass. Add `CellData1d`, `CellData2d`, `CellData3d` and make every cell type subclass the one of its dimension. `PolyCell` stays as a deprecated alias of `CellData`; `.db` returns the instance itself with a warning, so `cd.db.db` still reaches the cell data, and Awkward attributes still resolve through the `__getattr__` fall-through until P3.4 deprecates it; `data_class` works in 3.x through a shim that warns (section 5, point 9). | `data/celldata.py`, `data/polycell.py` (alias module), `cells/*.py` | done (#181) |
| P2.3 | One metaclass `DataMeta` (deriving from `ABCMeta_Weak`) in place of `ABCMeta_AkWrapper` and `ABCMeta_PolyCell`. In this phase it still merges `_attr_map_` (with the subclass winning, fixing §2.2) and registers cell types by `label`, recording `base_label` from the inheritance. Registering a label twice warns in 3.x and raises in 4.0 (section 5, point 7). | `data/meta.py` (new), `typing/abcakwrapper.py`, `typing/abcpolycell.py` (aliases) | done (#181) |
| P2.4 | Renames with deprecated aliases: `PolyData.pd`/`cd` → `pointdata`/`celldata`; constructor keywords `pd=`/`cd=` → `pointdata=`/`celldata=`, `coords=` → `x=`, `topo=` → `topology=`; `_point_class_` → `pointdata_class`; `_point_array_class_` → `PointData.pointcloud_class` (with `pointdata.pointcloud()`); `PolyCellGeometry1d/2d/3d` → `CellGeometry1d/2d/3d`; `PolyCellProtocol`, `GeometryProtocol` → `CellDataProtocol`, `CellGeometryProtocol`. `CellDataProtocol` drops `pointdata` and `container` stays the only back-reference. | `data/*.py`, `geometry/geometry.py`, `typing/*.py`, every internal call site | done (#181) |
| P2.5 | Container registry for `PolyData` subclasses (`"PolyData"`, `"LineData"`, `"TriMesh"`), with `label` and `base_label`. Done with `__init_subclass__`, not a metaclass, so subclasses in other packages (fem's `FemMesh` uses its own `ABCMeta_FemMesh`) don't hit a metaclass conflict. | `data/registry.py` (new), `data/polydata.py`, `data/linedata.py`, `data/trimesh.py` | done (#181) |
| P2.6 | Port fem's cell classes to subclass `mesh`'s cell types directly, with fem's data class as a common base (`class H8Solid(FemCellData, H8)`). | `solid.fem` (section 4) | done |

**Tests:** every cell type is an instance of `CellData` and of the right `CellDataNd`; the registries hold every shipped label with the right `base_label`; each alias warns once with `DeprecationWarning` and returns the same object as the new name; the mesh test suite and fem's test suite pass, with the aliases filtered as errors in `mesh`'s own tests (`filterwarnings = error::DeprecationWarning` for `sigmaepsilon.mesh`), so no internal code still uses an old name.

**Exit:** release 3.6; fem released against it.

### P3. Fields, schemas and storage — release 3.7 (§3.1, §3.2, §3.4, §3.5, §3.8 storage, §6 steps 3, 4 and 7) — released in 3.7

| # | Work | Files | Status |
|---|---|---|---|
| P3.1 | `FieldSpec` (pydantic, JSON round trip) with `kind`, `location`, `at`, `dtype`, `shape`, `default`, `persist`. Spec inference from a first value (§3.2, "An inferred spec ..."). Validation of a value against a spec: item axes per location (points; cells; cells × nodes of the cell type; cells × rows of `at`), safe casts, component shape, uniform detection by shape. `sigmaepsilon.math` tensor objects raise `TypeError`. | `data/fields.py` (new) | done |
| P3.2 | Private storage of a data holder: a dict of NumPy arrays or single uniform values, plus user-field specs. `Fields`, `CoreFields`, `UserFields` as views over it (§3.4). `get(resolve=True)` expands uniform values on read; reads return arrays that share memory with storage, `copy=True` returns a copy. | `data/fields.py` | done |
| P3.3 | Nested `Schema` merged by `DataMeta`: reused names, changed specs of inherited fields and clashes with class attributes raise `TypeError` naming the first declaring class; diamonds allowed. Generated properties for core fields. `Schema.fields()`, `owner()`, `to_json()`. Owner package found by walking `__module__` up to the first module that defines `__schema_version__`; a data class with new fields and no such module raises. A subclass that still declares `_attr_map_` gets a `DeprecationWarning`, and its entries are honoured by the shim of P3.5 until 4.0. | `data/meta.py`, `data/schema.py` (new), `sigmaepsilon/mesh/__init__.py` (`__schema_version__ = 1`) | done |
| P3.4 | Rebuild `PointData` (`x`, `activity`) and `CellData` (`topology`, `activity`), `CellData1d` (`A`), `CellData2d` (`t`) on the new storage. Constructor keywords are the schema names. The `__getattr__` fall-through to Awkward and setting an undeclared attribute (`pd.temperature = arr`) keep working in 3.x but warn with `FutureWarning`, naming `pd.data`; from 4.0 on both raise `AttributeError` (§3.1, P8.1). `pd["name"]` stays a shortcut for `pd.data["name"]`. `AkWrapper` stays as a deprecated base class with no storage of its own; its export methods move to a mixin over the new storage. | `data/pointdata.py`, `data/celldata.py`, `data/akwrapper.py`, `data/holder.py` (new), `data/compat.py` (new), `data/export.py` (new) | done |
| P3.5 | Deprecation shim for string access by internal name (`cd.db["_topology"]`, `pd["__x"]`, `_attr_map_` lookups from subclasses): mapped to the core field with a warning. Writes of internal names into `data` are rejected rather than mapped, since that is the clash of §2.1. | `data/compat.py` (new) | done |
| P3.6 | Exports over per-field columns: `to_dataframe`, `to_parquet`, `to_ak` list user fields and declared core fields under their plain names, with no internal names (§2.1, last bullet), and without going through Python lists (§2.7, `to_ak`). | `data/export.py` (new), `data/polydata.py` | done |
| P3.7 | `to_master(x, frame)` on cell data: containing cells and master coordinates, built on `locate` and `glob_to_loc` (§3.2, "Utilities"). Document the master-coordinate convention of every cell type in its class docstring. | `data/celldata.py`, `cells/*.py` | done |
| P3.8 | `pull` on point and cell data over the new storage, for `"cell"` and `"node"` fields. | `data/pointdata.py`, `data/celldata.py` | | done |

**Tests:** one test module per rule of §3.2 (the code blocks of §3.1, §3.2 and §3.5 become tests nearly line by line); schema merging with diamonds, reuse, changed specs and attribute clashes; specs JSON round trip; uniform fields and the ambiguous first write; the P0.3 benchmark for `to_ak` shows the speed-up. fem's `_attr_map_` and `_wrapped` uses are gone (P0.4 checklist).

**Exit:** release 3.7; fem declares its fields in nested `Schema`s.

### P4. Frames — release 3.8 (§3.3, §6 step 4) — done

Planned with P3 for 3.7, released in 3.8 together with P5 (point 53).

| # | Work | Files | Status |
|---|---|---|---|
| P4.1 | Frame storage in three forms, `shared`, `per_cell`, `indexed` (with `frame_index`), never expanded to `(nE, 3, 3)`. A block created without frames gets the frame of its point cloud. | `data/frames.py` (new), `data/celldata.py` | done |
| P4.2 | `cd.frames` and `pd.frame` return a new frame object; assignment raises `AttributeError`. Frames of `sigmaepsilon.math` copy their axes on construction, so the returned frame is independent of the block (section 5, point 5). Changed with the user: `cd.frames` stays an array and assignment warns until 4.0 (points 54 and 55). | `data/frames.py`, `data/pointdata.py` | done |
| P4.3 | Deprecate `PolyData.rotate`, `spin` and `CellData._rotate_` with a warning that names §3.14; removed in 4.0. | `data/polydata.py`, `data/celldata.py` | done |
| P4.4 | Kernels that need per-cell frames (Jacobians, local coordinates of 1D cells) take the frame storage and expand on the fly or per chunk. | `data/celldata.py`, `utils/` | done |

**Tests:** the examples of §3.3; memory of a shared frame is one set of axes (P0.3); indexed frames with 10⁵ beams and 3 orientations give the same Jacobians as expanded frames.

### P5. Ids and methods on a subtree — release 3.8 (§3.7, §3.9, §6 step 7, second half) — done

| # | Work | Files | Status |
|---|---|---|---|
| P5.1 | Global ids from per-block offsets in tree order (depth first, insertion order), computed on demand and cached while the mesh is locked. Remove `_reindex`, the id parts of `__after_join_parent__` / `__after_leave_parent__`, and the use of the root's `pim` / `cim` for ids. The `pim` and `cim` properties are public, so they stay in 3.8 with a `DeprecationWarning` and go in 4.0 (`IndexManager` stays as a public utility). | `data/polydata.py`, `data/pointdata.py`, `data/celldata.py` | done |
| P5.2 | `@cascade(reduce=...)` decorator and one shared walk over `cellblocks(inclusive=True)`, with the filter arguments of `cellblocks()` and caching while locked. | `data/cascade.py` (new) | done |
| P5.3 | Cascading methods: `id`, `topology()` (always a `JaggedArray` of global point ids, adding each source's point offset), `celltypes()`, `lengths()`, `areas()` (`NaN` where not defined), `volumes()`, `centers()`, `cells_coords()`, `cell_field(name, missing=, fill_value=)`, `number_of_cells()`, `length()`, `area()`, `volume()`. `cell_ids()` becomes a warning alias of `id`. | `data/polydata.py` | done |
| P5.4 | Volume inputs: 2D cells need `t`, 1D cells need `A`, read through the field chain (per-cell array, uniform value). In 3.8 a missing input still counts as 1.0 but warns with `FutureWarning`; in 4.0 it raises `ValueError` naming the block and the field, and the chain gains the fallback to `config.attrs` (P6.3). | `data/celldata.py` | done |
| P5.5 | Check that `JaggedArray` of `sigmaepsilon.math` holds offsets over a regular array with regular trailing axes (`n * var * 4`) and hands `(offsets, flat_values)` to kernels. If it doesn't, extend it in `sigmaepsilon.math` first (section 4). | `sigmaepsilon.math/linalg/sparse/jaggedarray.py` | done |
| P5.6 | A read of a missing key that creates a block warns with `FutureWarning`, naming the tuple-key form `mesh["A", "Part1"] = ...`; it raises from 4.0 on (P6.6). | `data/polydata.py` | done |
| P5.7 | An item of a `PolyData` that is not a block, set with `__setitem__` or given as a keyword of the constructor, warns with `FutureWarning`; it raises from 4.0 on (P6.6). `frame=` gets a message of its own. Added before the release, because everything 4.0 removes must warn in 3.8 (section 1.4). | `data/polydata.py` | done |
| P5.8 | The K3D and Plotly support, removed in 4.0 (P6.7), warns with `DeprecationWarning`; `LineData.plot()` without a backend warns with `FutureWarning`, its default becomes PyVista. | `data/polydata.py`, `data/linedata.py`, `plotting/k3dplot.py`, `plotting/plotly/`, `io/to_k3d.py`, `_deprecation.py` | done |

**Tests:** the alignment checks of §3.16 ("subtree: checks") as a test module; the §2.9 characterization tests flip; moving a block in the tree leaves its stored arrays untouched; ids before and after `lock()` agree.

**Exit:** release 3.8, the last 3.x release with new features.

### P6. Block configuration and plotting — release 4.0 (§3.6, §3.10 plotting, §6 step 8) — in progress

| # | Work | Files | Status |
|---|---|---|---|
| P6.1 | Pydantic models `Attrs` (with `Cascade()` markers, `extra="allow"`), `Style` (`extra="forbid"`), `BlockConfig` (`attrs`, `style`, `backend_styles`, `named_styles`, `meta`); `config_class` on `PolyData`. Local values only through `model_fields_set`; a subclass that redeclares an attribute name raises. Values under undeclared keys of `Attrs` must be JSON-serializable, checked when they are set; keys that aren't valid Python names are reached through `get` / `set` methods of `Attrs`. | `data/blockconfig.py` (new) | done |
| P6.2 | Replace `PolyData.config`, `_init_config_`, `_get_config_` and the `("pv", "default")` keys. Port `LineData` and `TriMesh` defaults to presets (P6.4). | `data/polydata.py`, `data/linedata.py`, `data/trimesh.py`, `plotting/pvplot.py` | – |
| P6.3 | `resolved_attrs()`; `resolved_style(backend, name)` returning a new `Style`, with the lookup order of §3.6 (block override, block neutral, each ancestor the same way, preset, base default); named styles; backend options cascading per option. Volume inputs fall back to `config.attrs.t` / `A` and raise when the chain ends (P5.4). | `data/polydata.py`, `data/blockconfig.py` | – |
| P6.4 | Plotting registries: backends (with availability from `config.py`), renderers by backend and cell type with lookup by label, `base_label` chain, then dimension; presets keyed the same way, mutable for the session through `presets()`, never saved. Entry point group `sigmaepsilon.mesh.renderers`. | `plotting/registry.py` (new), `plotting/renderers/` (new) | – |
| P6.5 | PyVista renderers for 1D, 2D and 3D cells and matplotlib renderers for 1D and 2D cells, built from today's `pvplot`, `triplot` and `parallel` code. `plot(backend=None, style="default", skip_unsupported=False, **kwargs)` with the backend rules of §3.10; `pvplot` as a shortcut. | `plotting/`, `data/polydata.py` | – |
| P6.6 | Only `PolyData` blocks as items, and strict reads (section 5, point 3). `__setitem__` raises `TypeError` for anything else, naming `block.config.attrs` and `block.config.meta` as the places for other data (§3.6). `__getitem__` raises `KeyError` for a missing key whether or not the mesh is locked, with close matches from `difflib` (`'Solds' (did you mean 'Solids'?)`); nested blocks are created in one step with a tuple key, `mesh["A", "Part1"] = PolyData(...)`, which `DeepDict.__setitem__` already resolves through `__missing__`. No change to `deepdict` is needed. | `data/polydata.py` | – |
| P6.7 | Remove k3d and Plotly: `k3dplot`, `to_k3d`, `plotting/k3dplot.py`, `io/to_k3d.py`, `plotting/plotly/`, `LineData.__plot_plotly__`, the `__hask3d__` and `__hasplotly__` flags, `tests/plotting/test_plotly.py`, the dependency group entries and `sphinx-plotly-directive`. `docs/source/notebooks/plotting.ipynb` switches to PyVista. | as listed in §3.10 | – |

**Tests:** the examples of §3.6 and §3.10 as tests (resolution order, nearer neutral beats farther override, presets last, metadata never cascades, validation errors); the §2.5 characterization tests flip; renderer tests with the `agg` matplotlib backend and PyVista off-screen.

### P7. Persistence, versioning and migrations — release 4.0 (§3.12, §3.13, §3.10 classes, §6 step 5) — not started

| # | Work | Files | Status |
|---|---|---|---|
| P7.1 | `to_dict()` / `from_dict()`: tree of block paths with container class and `base_label` chain, configuration (local values), point and cell fields with specs (`persist=False` skipped), cell type label and chain, frames in their form, merged schemas with owners and schema versions, format marker and versions. | `io/description.py` (new) | – |
| P7.2 | Class resolution on load (§3.12, "Classes on load"): saved class if it subclasses `cls`, `TypeError` otherwise, block by block; unregistered labels through the entry point group `sigmaepsilon.mesh.classes`, read lazily; fallback along `base_label` with a warning; `resolve="base"`. | `data/registry.py`, `io/description.py` | – |
| P7.3 | Backend registry by suffix (case-insensitive, one backend per suffix); `save` / `load` choose by suffix and raise on a missing or unknown one; format marker checked first. | `io/backends/__init__.py` (new) | – |
| P7.4 | `.npz` backend: one member per field, the description as a JSON member. | `io/backends/npz.py` (new) | – |
| P7.5 | HDF5 backend (`h5py`, new extra `hdf5`, flag `__hash5py__` in `config.py`): the layout sketched in §3.12, datasets chunked along the item axis, gzip per chunk. | `io/backends/hdf5.py` (new) | – |
| P7.6 | Versioning and migrations: `StoredBlock` (lazy, dict-like view of a stored block that exposes only the fields of one owner), `@migration(package, from_version, to_version)`, the runner that chains them on load, the load policy table of §3.13 (`migrate`, `on_newer`, `on_missing`), opaque fields kept and written back, `sigmaepsilon.mesh.io.upgrade(path)`. | `io/migrations.py` (new) | – |
| P7.7 | Sample files: one small file per schema version of `mesh`, in `tests/data/`, written by a script kept next to them, and a test that loads each. | `tests/data/`, `tests/io/` | – |
| P7.8 | Lossy one-way exports stay (`to_vtk`, `to_pv`, meshio), now built on the subtree methods of P5 (global point ids, `celltypes()`, fields every block has). `to_parquet` stays a data export. | `io/to_vtk.py`, `io/to_pyvista.py` | – |

**Tests:** round trip of every example mesh of the test suite through both backends, compared field by field, spec by spec, frame by frame and config by config; class resolution cases of §3.12 with a dummy extension package installed in the test environment through an entry point (a small package under `tests/fixtures/` installed in editable mode by the `test` group); missing package, newer file and migration chains with synthetic owners.

### P8. Removals and release — release 4.0 — not started

| # | Work | Status |
|---|---|---|
| P8.1 | Remove every alias of P2 and P3.5, `_attr_map_` support, `AkWrapper`, the `__getattr__` fall-through and undeclared attribute assignment (both raise `AttributeError`), `pim` / `cim`, `cell_ids()`, `rotate`, `spin`, the 1.0 volume default, block creation on read, the warning for duplicate labels (an error, section 5, point 7), `PolyCell`, `data_class`, `data/akwrapper.py`, `data/polycell.py`, `data/_twolayer.py`, `typing/abcakwrapper.py`, `typing/abcpolycell.py`. | – |
| P8.2 | Migration guide in the docs: a table of old and new names (from §3.15), the config change, plotting backends, files. | – |
| P8.3 | Rewrite `docs/source/notebooks/data_model.ipynb`, `data.ipynb`, `mesh_structure.ipynb`, `mesh_composition.ipynb`, `plotting.ipynb`, `io.ipynb` against 4.0. Every example that creates a parent block implicitly (`mesh["A"]["Part1"] = ...` without `mesh["A"]`) switches to the tuple key, starting with the `PolyData` docstring. | – |
| P8.4 | Set the proposal's status to implemented and link the release. | – |
| P8.5 | Publish `4.0.0rc1` to PyPI; fix what the dependants' suites find, with further candidates as needed (section 1.4). | – |
| P8.6 | Cut `maint/3.x` from the 3.8 tag, add its branch filter to the CircleCI publish job, and add the `3.x` version on Read the Docs (section 1.4). | – |

**Exit:** `mesh` 4.0; `fem`, `solid.fourier` and `solid.material` released against it with their caps lifted to `<5.0.0`, `fem` the same day.

---

## 3. Dependency graph

```text
P0 ─ P1 ─ P2 ─┬─ P3 ─┬─ P5 ─┐
              ├─ P4 ─┘      ├─ P7 ─ P8
              └─ P6 ────────┘
```

- P3 and P4 can be developed in parallel once P2 is merged.
- P6 depends on P2 for the container registry (renderer and preset lookup by label). Two items reach further: the volume fallback of P6.3 builds on P5.4, and the strict reads of P6.6 replace the warning of P5.6. Everything else in P6 can start early, following §6, on a `release/4.0` branch kept rebased on `dev`.
- P7 needs P3 (specs), P4 (frame forms), P5 (one walk order) and P6 (configuration to save).

---

## 4. Work in other repositories

| Repository | Needed for | Work |
|---|---|---|
| `sigmaepsilon.math` | P5.5 | `JaggedArray` with regular trailing axes, if it lacks them. |
| `sigmaepsilon.core` | P3 | Remove the global filter that ignores `FutureWarning` (section 5, point 8). |
| `sigmaepsilon.deepdict` | P1.5 | Optional: a `__reduce__` that subclasses can extend with instance state, instead of overriding it in `PolyData`. Not blocking. |
| `sigmaepsilon.solid.fem` | P2, P3, P5, P6, P7 | Cells subclass `mesh`'s cell types (P2); fields in nested `Schema`s, `__schema_version__ = 1`, `K` and other caches with `persist=False`, own `activity` flag dropped or renamed (§2.2) (P3); remove its own id and walk code (P5); `BeamStyle` / `BeamConfig`, renderers and presets, `LineMesh._init_config_` removed (P6); entry points `sigmaepsilon.mesh.classes` and `sigmaepsilon.mesh.renderers`, its own sample files (P7). |
| `sigmaepsilon.solid.material` | P6, P8 | Check `bernoulliframe.py`'s use of `LineSection` and `triplot_mpl_mesh` against the new plotting layer. Capped at `<4.0.0`; CI job against `mesh` `dev`; cap lifted to `<5.0.0` after it passes against the 4.0 candidate (section 1.4). |
| `sigmaepsilon.solid.fourier` | P2, P8 | The package itself doesn't import `mesh`; its tests, docs notebooks and `apps/` use `grid`, `gridQ4`, `triangulate`, `Q4_to_T3`, `triplot_mpl_data` and `PointData` (check for `coords=`, renamed in P2.4). Capped at `<4.0.0`; CI job against `mesh` `dev`; cap lifted to `<5.0.0` after it passes against the 4.0 candidate (section 1.4). |

---

## 5. Decisions taken while planning

These came up while mapping the proposal onto the code. None changes a decision of §4 of the proposal; they fill in what it leaves open.

1. **Major version of the aliases — decided.** The aliases of P2 and P3.5 ship in 3.6–3.8 with deprecation warnings and are removed in 4.0, together with the configuration change (P8.1).
2. **Reading an unset core field — decided.** A core field that has no value yet reads as `None`, through the property, `get()` and `core[...]` alike (§3.5 shows `cd.K` returning `None`). The rule of §3.4 that reads return an `ndarray` applies to fields that have a value.
3. **Typos in keys — decided.** From 4.0 on, reading a missing key of a `PolyData` raises `KeyError`, also on an unlocked mesh, and suggests close matches; nested blocks are created with a tuple key (P6.6). In 3.8, a read that creates a block warns with `FutureWarning` and names the tuple-key form (P5.6). Items other than `PolyData` blocks are rejected (P6.6): data of the user goes to undeclared keys of `config.attrs`, data of other tools to `config.meta`, values per point or cell to `data`. `lock()` keeps its role of caching ids and subtree results (§3.7).
4. **Volume default in 3.x — decided.** A missing `t` or `A` still counts as 1.0 in 3.8 but warns with `FutureWarning`; from 4.0 on it raises `ValueError` (P5.4).
5. **Read-only frame views — settled by the code.** `ArrayWrapper.__init__` in `sigmaepsilon.math` always copies the axes (`np.array(buf, dtype=float)`), and `orient` assigns a new array instead of writing in place. So `cd.frames` returns a frame over a copy, and nothing done to it can reach the block; no change to `math` is needed. The cost is one copy per access, about 7 MB for 10⁵ per-cell frames, so internal kernels read the frame storage directly (P4.4) and never go through `cd.frames`.
6. **`activity` in fem — decided.** fem drops its own `activity` field and uses the `activity` declared by `mesh`: both mean the same, and fem's assembly already reads `mesh.cell_activity()`. A flag with another meaning gets its own name (like `dof_activity`).
7. **Duplicate labels in 3.x — decided in P2.3.** `solid.fem` 1.x labels its own cells `H8`, `H27`, `TET4`, `TET10`, `W6` and `W18`, like the cell types of `mesh`. If a duplicate label raised in 3.6, installing it would break the import of every installed `solid.fem`, against the promise of section 1.4. So in 3.x a duplicate warns with `FutureWarning` and the first class keeps the label; from 4.0 on it raises. P2.6 gives fem's cells their own labels.
8. **`FutureWarning` is hidden — done before 3.7.** `sigmaepsilon.core` called `warnings.simplefilter("ignore", FutureWarning)` on import, so the warnings that section 1.4 describes as "always shown" didn't reach users outside of pytest. `core` 1.4.1 removes the filter (sigma-epsilon/sigmaepsilon.core#23), and `mesh` 3.7 requires it. The PyVista and SciPy warnings that reached users then are avoided by passing the defaults explicitly.
9. **`data_class` in 3.x — decided in P2.2.** Released versions of `solid.fem` set `data_class` on their elements and allow every `mesh` below 4.0. Removing it in 3.6 would break them, so `DataMeta` puts `TwoLayerCellData` (`data/_twolayer.py`) into the bases of such a class and warns. P8.1 removes it.
10. **Order of the releases of P2 — decided in P2.6.** The ported `solid.fem` needs `mesh` 3.6. Its branch `refactor/mesh-class-layout` is merged after `mesh` 3.6 is on PyPI, with the minimum in its `pyproject.toml` raised to `>=3.6.0` and `uv.lock` updated. The fem elements that share the name of a `mesh` cell type have the labels `H8_Solid`, `H27_Solid`, `TET4_Solid`, `TET10_Solid`, `W6_Solid` and `W18_Solid`.

11. **Uniform first writes — decided in P3.1.** On the first write of a user field, a value without the item axes is taken as uniform only if it is a single number. Any other shape that doesn't start with the item axes raises and asks for `spec=`, because the shape alone doesn't say which axes are items. §3.2 asks for `spec=` in the ambiguous case; this extends it to every case that isn't a single number, so nothing is guessed.
12. **Point data has no location — decided in P3.1.** The spec of a point data field has `location=None`; giving point data a location raises `ValueError`, and a spec of cell data without a location gets `"cell"`. Values that must be read from a `FieldSpec` alone (in a saved file) don't depend on the host to make sense of `None`.
13. **Core specs completed per instance — decided in P3.2.** A declared spec may leave `dtype` or `shape` open, e.g. the component shape of `x`, which is 2 or 3 depending on the point cloud. The first write of the field on an instance fixes them for that instance, like for user fields. A `Schema` that should fix them for every instance declares them.
14. **No copy on write, shared memory on read — decided in P3.2.** A write keeps the array it is given if no cast is needed, and a read returns the stored array, as NumPy and PyVista do. Changing values in place isn't validated, but it can't change the shape or the dtype, which is what the spec fixes. `get(copy=True)` returns a copy.
15. **Expanded uniform values are read-only — decided in P3.2.** `get(resolve=True)` expands a uniform value with `np.broadcast_to`: a read-only view that takes no memory, so a write into it raises instead of being lost. `copy=True` gives an ordinary array.
16. **Unset core fields — decided in P3.2.** A declared core field without a value is not listed by `core` (`in`, iteration, `len`), and reads as `None` (point 2). The `default` of its spec isn't applied yet: P3.3 decides how a schema default is used.
17. **Separate namespaces — decided in P3.2.** The storage keys core fields and user fields apart, so `cd.data["topology"]` is a user field next to the core field `cd.topology` (§3.1). Field names are strings; other keys raise `TypeError`.
18. **What a `Schema` may hold — decided in P3.3.** A nested `Schema` declares fields only: every attribute that isn't a dunder must be a `FieldSpec`, and field names can't start with an underscore. Anything else raises `TypeError` at class creation, so a typo like `density = 1.0` can't pass for a field.
19. **Order of the merged fields — decided in P3.3.** `Schema.fields()` lists the fields of the bases first, in the order of `__bases__`, then the fields the class declares, in declaration order. A field reached through several bases keeps its first place.
20. **Finding the owning package — decided in P3.3.** The walk up `__module__` imports a parent module that isn't loaded yet, and `__schema_version__` must be an `int`. The owner records the class, the package and its version; `Schema.to_dict()` stores the class as its dotted path.
21. **Generated properties go through `core` — decided in P3.3.** The property of a core field reads `self.core.get(name)` and writes `self.core.set(name, value)`. A data class with fields needs a `core` view over its storage, which `PointData` and `CellData` get in P3.4.
22. **Defaults of core fields — decided in P3.3, done in P3.4.** A core field whose spec has a `default` gets it as its uniform value when its data holder is created without a value for it. A field without a default has no value until one is written, and reads as `None` (points 2 and 16).
23. **`_attr_map_` warns outside of `mesh` only — decided in P3.3.** A class that declares `_attr_map_` warns with `DeprecationWarning`, except the classes of `mesh` itself, which still use it until P3.4; they are recognized by the location of their file, because doctests import the sources under another module name. A class with `data_class` doesn't warn twice. The suite of `solid.fem` turns these warnings into errors, so it fails against `phase/p3` until its port (exit of P3).
24. **The core field of the topology is `connectivity` — decided in P3.4.** The proposal calls the field `topology`, but `topology()` is a method of `CellData`, and a field can't hide a method (§3.5). The method stays: it is the better practice, also because `PolyData.topology()` exists (the user's call). The field is called `connectivity`, the usual name in VTK and meshio. `cd.nodes` and `cd.has_nodes` are deprecated aliases until 4.0; `topology()` and `TopologyArray` don't change.
25. **`topology=` stays a keyword — decided in P3.4.** Constructor keywords are the names of the schema, so the cells accept `connectivity=`. `topology=` is what every example, notebook and dependant uses, and it matches `topology()`, so it stays without a warning in 3.x. Whether 4.0 deprecates it is left to P8. `areas=` becomes `A=` with a warning.
26. **Compatibility with the storage of 3.6 — decided in P3.4.** Released `solid.fem` 1.x reads and writes the record through `_wrapped`, `_dbkey_*` and the internal names of `_attr_map_`, and §1.4 promises that it keeps working. `_wrapped` returns a `LegacyRecord` (`data/compat.py`), a stand-in for the Awkward record over the store: `fields`, reads, writes and `del` by internal name, a list of names (an Awkward array), `len`, `in` and `to_list`, and anything else answered by an Awkward array built on the fly. Reads return `LegacyArray`, a NumPy array with a `to_numpy()` that warns. The internal name of a core field maps to that field; another entry of an attribute map (fem's `"_K"`) maps to a user field under its public name (`"K"`), so it exports without a prefix later; any other name is a user field under that name. A write through `_wrapped` replaces a user field as a whole, as the record did, instead of being checked against the earlier spec. The classes of `mesh` keep their `_attr_map_` as the table of internal names until 4.0. This takes the read side and the `_attr_map_` lookups of P3.5 into P3.4.
27. **Writes of internal names into `data` — done in P3.4.** As planned for P3.5: `cd["_id"] = ...` raises `ValueError` for the internal name of a core field. Another internal name of an attribute map goes to the user field under its public name, with a `DeprecationWarning`.
28. **Which warning for what — decided in P3.4.** `DeprecationWarning` for old forms of the same thing: `_wrapped`, `db`, `_dbkey_*`, reads by an internal or public name of the attribute map (`pd["__x"]`, `pd["x"]`), `to_numpy()` on field values, positional indexing (`pd[0]`), `nodes`, `has_nodes`, `areas=`, and creating an `AkWrapper`. `FutureWarning` for uses that raise in 4.0: reading a user field as an attribute, the attributes of the Awkward record (`cd.layout`), setting an attribute that stores no data, and ragged user fields. `pytest.ini` turns both into errors when they name 4.0.
29. **Ragged user fields — decided in P3.4.** Fields hold regular arrays (§3.8), but 3.6 took ragged user fields (`pd["a"] = [[0.0], [0.0, 0.0]]`). Until 4.0 they are kept apart from the store, as Awkward arrays, with a `FutureWarning`. They are in `fields`, in the exports and behind `pd[name]`, but not in `data`.
30. **Number of items — decided in P3.4.** The first write of the primary field (`x` of points, `connectivity` of cells) fixes the number of items of the store (`FieldStore(primary=...)`, `n_items`); before it, only uniform values fit. A holder without a primary field, `AkWrapper` itself, takes it from the first value with an item axis. The number of nodes of `"node"` fields comes from the connectivity, or from the `Geometry` before the connectivity is set.
31. **Frames stay outside the store until P4 — decided in P3.4.** Frames are not fields (§3.1). Until P4 decides how they are stored, the cells keep them in a private array, computed lazily as before, and the compatibility layer lists them as `_frames`.
32. **`t` and `A` on the dimension bases — done in P3.4.** `A` is declared by `CellData1d` and `t` by `CellData2d` (§3.9). `has_thickness` and `has_areas` stay on `CellData` and are False for the other dimensions. The fallback to 1.0 of `thickness()` and `areas()` stays until P5 removes it (§3.9).
33. **Activity of merged blocks — decided in P3.4.** `to_standard_form` filled the fields a block lacks with NaN, which turned the boolean `activity` into floats. A bool core field is filled with True now (a block without activity is active), because NaN can't be stored in it; other fields keep NaN, or the default the caller gives.
34. **`fields` and the exports keep the internal names until P3.6 — decided in P3.4.** `to_dict`, `to_list`, `to_ak`, `to_dataframe`, `to_parquet` and `from_parquet` moved to `ExportMixin` (`data/export.py`) over the store, still under the internal names of the core fields, so that the names change in one step in P3.6 and `from_parquet` keeps reading the files of 3.6. `fields` isn't deprecated yet; P3.6 decides.
35. **Pickles of 3.6 load — done in P3.4.** `__setstate__` loads a state that holds `_wrapped`, as 3.6 pickled it, into the store.
36. **Item assignment replaces a field — decided in P3.4.** In 3.6, `cd[key] = value` replaced a field whatever it held, and the getting-started page wrote a field per cell and then per node. Until 4.0, `holder[key] = value` replaces a user field whose spec the value doesn't fit, with a `FutureWarning`; `holder.data[key] = value` raises, as §3.4 says, and so does `holder[key] = value` from 4.0.
37. **What P3.5 adds to P3.4 — done in P3.5.** P3.4 already maps the internal names on reads, through `_wrapped`, `db` and `holder[key]`, and rejects `holder["_id"] = ...` (points 26 and 27). P3.5 closes the other way in: `data` is a `GuardedUserFields` (`data/compat.py`) whose writes reject every internal name of the attribute map of the class, also the ones of a subclass (fem's `"_K"`), naming the property or user field to use. Until P3.6 the exports list fields under these names, so a user field under one would clash with the field it names. The rule goes with the attribute maps in 4.0, and `UserFields` itself keeps no naming rules. The attribute map of a subclass wins over the one of its bases since P3.3, which fixes the merge order of §2.2; a test pins it.
38. **The exports switch names without a warning — decided in P3.6.** The plain names in `fields` and the exports change the output of `to_dataframe`, `to_ak` and `to_parquet`, and columns can't warn, so code that reads `df["_topology"]` breaks in 3.7 although §1.4 promises otherwise. The alternatives were a `names=` keyword whose default stays internal with a `FutureWarning` until 4.0, or plain names with `names="internal"` to opt out. The user chose to switch in 3.7, as this plan says, as the fix of §2.1, documented in the changelog and the migration guide. Selecting a field by its internal name (`fields=["_topology"]`, `to_numpy("_topology")`, `pull("_K")`) keeps working with a `DeprecationWarning`, and `from_parquet` reads both kinds of file: a file with an internal name of the attribute map is read as one of 3.6.
39. **Names of the exports — decided in P3.6.** A core field is exported under its name, and so is a user field, unless that name is the name of a core field (or `frames` for cells), or starts with `data.`: then it is exported as `data.<name>`, so that every column maps back to one field. The order is the primary field, the frames, the other core fields in the order of their first write, then the user fields. Frames aren't fields (point 31), but they keep their column as `frames`. `fields` lists the names of the exports; it stays, because `PolyData` and the plotting functions select data by these names.
40. **The record of 3.6 keeps its names — decided in P3.6.** `_wrapped`, `db[...]` and the `_dbkey_*` attributes still read and write by internal name, and `_wrapped.fields` lists the internal names, as released `solid.fem` 1.x expects. A read through the record also takes the name of an export, because fem 1.x passes names of `fields` to `_wrapped[[...]]`.
41. **Exports of a mesh — done in P3.6.** `PolyData.to_ak` concatenates the exports of the blocks with `ak.concatenate`. A field that a block lacks is None for its items, so it keeps the option type of 3.6 (`?float64`) instead of becoming a union of records; `to_lists` is `to_ak` followed by `to_list`. `to_ak` on 216 000 H8 cells takes 0.3 ms instead of 2.7 s (P0.3 benchmark), since the columns are the arrays of the fields.
42. **`to_master` uses Newton's method, not `locate` — decided in P3.7.** `locate` works only for 3d cells with a `tetmap` (not TET10 or H27), and its master coordinates are those of the linear sub-tetrahedra, which are exact only for affine cells. `to_master` iterates on the isoparametric map of each cell from the master center instead, with the Gauss-Newton form for lines and surfaces in 3d, so every cell type works and curved cells are exact. `locate` and `glob_to_loc` are unchanged.
43. **Candidate cells by bounding box — decided in P3.7.** The candidates of a point are the cells whose bounding box contains it, found with a KD-tree over the centers of the boxes, so a point is never missed the way the `k` nearest centers of `locate` can miss it. The boxes of quadratic cells are enlarged by a quarter of their diagonal, because the nodes don't bound curved edges. 20 000 points in 216 000 H8 cells take 0.4 s, in 8 000 H27 cells 2.3 s.
44. **What counts as inside — decided in P3.7.** A point is in a cell if its master coordinates are in the master cell within `tol` (default 1e-8) and its distance from the cell is at most `tol` times the diagonal of the box of the cell; the second condition is what makes points of lines and surfaces in 3d lie on them. The master cell is the convex hull of the master coordinates of the nodes, which holds for every cell type of the library.
45. **Results of `to_master` — decided in P3.7.** Arrays aligned with the input: block-local cell indices `(nP,)`, -1 outside the block, and master coordinates `(nP, nDM)`, NaN outside, also for a single point and for 1d cells, so they fit the `at` of a `"master"` field. A point shared by several cells gets the one with the smallest index. Points are given in the frame of the point cloud unless `frame` says otherwise.
46. **The master cells are documented in the class docstrings — done in P3.7.** Every cell class has a "Master cell" section with the domain and the order of the nodes, and a doctest of the master coordinates for the cells with few nodes. Triangles, tetrahedra and wedges use the shifted simplex with corners at -1/3 and 2/3, not the unit simplex. L3 has its midpoint as node 1, while VTK's quadratic edge (cell type 21), under which it is exported, has it last; this is a separate issue.
47. **`pull` reads the location from the spec — decided in P3.8.** A field with location `"cell"` is repeated at the nodes of its cells, a field with location `"node"` is taken as it is, and a field with location `"master"` raises `NotImplementedError`, since it would need an extrapolation to the nodes. In 3.6 the shape decided, so an `(nE, k)` cell field with k ≠ nNE failed or gave wrong values; it is now pulled with its component axis.
48. **The `(nE, nNE)` arrays of 3.6 — decided in P3.8.** An array of shape `(nE, nNE, ...)` written without a location becomes a `"cell"` field with components `(nNE, ...)`, but in 3.6 `pull` took it as values at the nodes. In 3.7 `pull` keeps that reading with a `FutureWarning` that names `location="node"`; from 4.0 it is pulled as one value per cell. The warning also hits a genuine per-cell vector whose length happens to be nNE; it can't be told apart from the inferred spec, and the case is rare.
49. **Blocks without the field — decided in P3.8.** `pd.pull(name)` leaves out the cell blocks that lack the field (3.6 raised `KeyError`), and raises `KeyError` only if no block has it, as in the example of §3.16 (`pd.pull("damage")` with damage on the solids only). The default weights are the volumes of the cells, normalized over the blocks that have the field, so a point shared with a block without it gets the full value instead of a share. With every block having the field, this is the computation of 3.6 (checked by a test); an explicit `ndf` is used as given.
50. **Shapes stay as in 3.6 — decided in P3.8.** `pd.pull` returns `(nP, ...)` with the component axes of the field, so a scalar gives `(nP,)` and not `(nP, 1)` as §3.16 writes; `cd.pull` returns `(nE, nNE, 1)` for a scalar point field, as before, and `(nE, nNE, ...)` with the component axes otherwise (3.6 only took 1d and 2d point fields). Points that no cell with the field refers to get zeros, as before.
51. **Core fields can be cleared — decided in the fem port of P3.** §3.4 says core fields can't be deleted. The port of `solid.fem` needs to remove its strain loads, and to give the loads and the fixity of a mesh another shape when it fits them to the degrees of freedom or to another number of load cases; a core field's spec is fixed by its first write, so without a way back the shape can never change. `del cd.core[name]` removes the value and the spec of the first write, and the field stays declared, as before its first write. The primary field (`x`, `connectivity`) can't be cleared, since it fixes the number of items. `FieldStore.primary` names it.
52. **Open parts of a declared spec follow the values — decided with the user in the fem port of P3.** Rule 1 of §3.2 fixes a spec once the field exists, but fem rewrites its core fields with other shapes all the time: the results after each analysis (`dofsol`, `reactions`, `forces`, `shapes`) when the number of load cases or modes changes, the loads and the fixity when they are fitted to the degrees of freedom, the mass matrix full or diagonal; and users assign `pd.dofsol = ...` themselves. For a core field, a write that doesn't fit the spec of the earlier writes now completes the declared spec again: what the `Schema` declares (kind, location, the number of items, a declared dtype or shape) is still checked on every write, and only the parts it leaves open (`dtype=None`, `shape=None`) change. A write that fits keeps the spec, so a safe cast keeps the dtype and a uniform value stays uniform. The primary field keeps its spec. User fields are unchanged: their inferred spec is fixed (a mismatch still replaces them with a `FutureWarning` until 4.0). A package that wants a fixed shape declares it. The alternatives were to keep the rule and clear the field before every write (a breaking change for fem users) or a new spec option per field.

---

53. **P4 ships in 3.8 — decided after 3.7.** 3.7 was released with P3 alone. P4 goes to `dev` before P5, and both are released in 3.8, the last 3.x release with new features.
54. **`cd.frames` stays an array — decided with the user in P4.2.** The plan said `cd.frames` returns a new `ReferenceFrame`. But code slices the frames and passes them to Numba kernels (`points_of_cells`, fem's `nodal_dcm_bulk`), and a slice of a `ReferenceFrame` is a wrapper of `sigmaepsilon.math` that Numba rejects; a change of return type can't warn either. `cd.frames` returns a read-only array of shape `(nE, d, d)` in 3.x and in 4.0: a view without a copy for the shared form (`np.broadcast_to`) and the per-cell form, a new array for the indexed form. Writing into it raises, so the block can't change, which is what §3.3 asks for. `ReferenceFrame(cd.frames)` gives a frame object. Point 5 no longer applies: there is no copy on every access.
55. **Assignment of frames warns until 4.0 — decided with the user in P4.2.** Released `solid.fem` 1.x sets `cd.frames` after construction (missing frames of a structure, and the lazy default frames of its beams and shells). Setting the frames warns with `DeprecationWarning` in 3.8 and still sets them, and raises from 4.0 on. Cell types that compute their frames override `_default_frames_()`, which the cells call once, when the frames are first needed. A subclass of 3.6 that computes them in the `frames` property still works: the kernels go through its property.
56. **`pd.frame` is a copy — decided with the user in P4.2.** `PointData` copies the frame at construction, and `pd.frame` returns a copy, so orienting the frame given to the constructor or the one returned no longer moves the points. Neither change can warn; they are in the changelog and the migration guide. The frames of `sigmaepsilon.math` have no parent, so a copy of the class, the axes, the name and the origin is exact.
57. **Frames are validated — decided in P4.1.** The axes must be square matrices of finite numbers, and the index integers within the frames given. In 3.7, `to_standard_form` filled the frames of a block without them with NaN, and `PolyData.surface` stored NaN frames for the degenerate triangles of a surface whose points were matched in the wrong frame (points with a rotated frame, as `TriMesh.extrude` gives). Both are fixed: a block without frames gets the frames of its cell type before it is rewired, and `extract_surface` matches the points of the grid in the ambient frame, as `to_vtk` builds it.
58. **The rotations turn each stored frame once — decided in P4.3.** Until 4.0 removes them, `rotate` and `spin` turn the stored axes and keep the form of the storage, so a shared frame stays shared and indexed frames stay indexed.
59. **Exports expand the frames — decided in P4.1.** `to_ak`, `to_dataframe`, `to_parquet` and the record of 3.6 hold the frames as `(nE, d, d)`, as before; the forms are saved from 4.0 on with persistence (P7). `_take` keeps the form.
60. **Setting ids warns until 4.0 — decided with the user in P5.1.** Released code sets `pd.id` and `cd.id` (the `i` and `id` keywords, `fields={"id": ...}`, `solid.fem` 1.x). In 3.8 it warns with `DeprecationWarning` and the ids set are returned instead of the computed ones until 4.0, where `id` is read-only. A numbering of the user's own goes to a user field.
61. **Ids of earlier files are dropped — decided in P5.1.** The ids that 3.7 stored in the arrays of a block are not loaded from files or pickles of 3.6 and 3.7 (`__setstate__`, `_legacy_load`, `_export_load`): they would hide the computed ids for good, since a loaded value counts as set. A pickle of 3.8 records whether the ids were set (`_id_set_`).
62. **`id` is a core field without a stored value.** It stays in the `Schema` (its spec, and the internal name `_id` of 3.6), but it is not stored unless set, so `list(cd.core)` no longer lists it, while `fields` and the exports still have an `id` column, after the other core fields. To give `id` a property of its own, the clash check of `merge_schemas` lets a class define a property for a field it declares.
63. **Offsets are keyed by block.** The offsets of all blocks are computed in one walk of the root and cached while the mesh is locked; `_id_offset_` looks a block up by `id()`. A two-layer cell of 3.6 links its data object back to it with a weak reference, so `cells.db.id` is the id of the cells.
64. **Writes drop the cache.** `lock()` and `unlock()` reset the cache of the root, and so does a new `pointdata` or `celldata` and, through `FieldStore.on_change`, every write or removal of a field of a block of the mesh. In-place edits of an array (`cd.connectivity[0] = ...`) are not seen. Cached arrays are returned as copies.
65. **The cascade decorator — P5.2.** `@cascade(reduce=...)` wraps a method written for one block with cells; the reductions are `concat`, `sum` (ignoring `NaN`), `count`, `ragged` (a NumPy array if the rows agree, a `JaggedArray` of type `n * var * ...` otherwise) and `topology` (a `TopologyArray`). The filters are `blocktype` and `deep`, as keywords; `inclusive` is always true. Calls with arguments that can't be hashed are not cached.
66. **Global point ids and local helpers — P5.3.** `PolyData.topology()` adds the point offset of each block's source, as §3.9 says, so it indexes `root.coords()`, whose rows are the point blocks in tree order. For a mesh with one point cloud nothing changes; a block with its own point cloud after another one gets other numbers than in 3.7, a change that can't warn and is in the changelog. The methods of the package that pair `self.coords()` with the topology (`TriMesh`, `LineData`, `cells_at_nodes`, `nodal_distribution_factors`, `nodal_adjacency`) use `_local_topology_()`, the global ids shifted by the offset of the first point block of the subtree, so they keep the numbers of 3.7. `TopologyArray` has no arithmetic for jagged arrays, so the shift is applied per block.
67. **`cells_coords()` stays a NumPy array where it can.** §3.9 gives `(nE, var, 3)`; over blocks with one number of nodes per cell, `cells_coords()` returns the `(nE, nNE, 3)` array of 3.7, and a `JaggedArray` only where 3.7 failed. `cell_field` does the same. `topology()` is always a `TopologyArray`, as before.
68. **Volume weights don't warn — decided in P5.4.** The missing `t` or `A` warns in `thickness()` and in `areas()` of 1d cells, so `volumes()`, `volume()` and fem's masses warn. The default weights of `pull` and `nodal_distribution_factors` are volumes too, and would make averaging data on a shell mesh without `t` warn, and raise in 4.0. They use the measure of the cell (length or area) where the input is missing: the same numbers as the fallback of 1.0, without a warning, also in 4.0.
69. **The missing-key warning — P5.6 and P5.5.** `PolyData.__getitem__` warns when an unlocked mesh lacks a plain key; the tuple-key assignment goes through `__missing__` directly and doesn't warn. P5.5 needs no change in `sigmaepsilon.math`: `JaggedArray(wrap=...)` holds an Awkward array of type `n * var * 3`, and `flatten(return_cuts=True)` gives the widths and the flat `(N, 3)` values.
70. **Items other than blocks warn — P5.7.** `PolyData.__setitem__` and the keywords of the constructor warn for a value that is not a `PolyData`, a plain `DeepDict` included. A copy made by the package sets the items again without warning, so a mesh with an old item warns once, where the item is set. `PolyData(..., frame=frame)` stored the frame as an item and never set a frame (the frame of a block is the one of its points); its message says so and names `PointData(x=coords, frame=frame)`. `detach()` passed this keyword itself, and the tests and notebooks of `mesh` that passed it no longer do. `solid.fem` passes it to its mesh classes in about 40 places, which the fem port removes.
71. **K3D and Plotly warn once per call — P5.8.** The functions and methods warn only when they are called from outside the package, so a method that delegates to a function warns once, naming the method. `LineData.plot(backend="plotly")` warns with `DeprecationWarning`; without a backend it plots with Plotly as before and warns with `FutureWarning`, because the result of the same call changes in 4.0. `plotting.ipynb` keeps its K3D section, with a note, until P6.7 switches it to PyVista.
72. **`config` doesn't warn in 3.8.** The block configuration of 4.0 replaces `PolyData.config` without a shim (section 1.1). Most uses of `config` set PyVista options that keep their meaning, and a warning on every access would show on every plot; the change is described in the changelog and the migration guide of 4.0 (P8.2).
73. **No 3.9 — decided with the user after 3.8.** 3.8 is the last 3.x release, so P6 and P7 land on `dev` through `phase/p6`, without a `release/4.0` branch. Fixes for 3.x go to `maint/3.x` (P8.6).
74. **Local values of the configuration — P6.1.** A value counts as set if it is in `model_fields_set`, or, for a nested model or a dict, if it holds anything, since those are changed in place (`config.attrs.material = ...`, `config.meta["axisvm"] = {...}`), which pydantic doesn't record. `local_values()` returns the values set as JSON values, and `model_validate` turns them back into an equal model with the same values set; `unset(name)` removes a value, so that the default or the value of the blocks above applies again. The undeclared keys of `Attrs` are typed `JsonValue` (pydantic 2.5, the new minimum), so a value that isn't JSON raises a `ValidationError` and is not stored. `BlockConfig` rejects unknown parts; a subclass that changes the style model declares it for `style`, `backend_styles` and `named_styles` alike, or raises. `Style` checks its ranges (opacity in [0, 1], positive widths and sizes).

## 6. Risks

| Risk | Mitigation |
|---|---|
| The class merge of P2 touches every cell type and every fem element at once. | P2 changes no behaviour; fem's suite runs against each P2 PR; aliases keep old imports working. |
| Losing the `__getattr__` fall-through breaks user code that reads Awkward attributes through a cell block. | P3.4 warns on every fall-through that succeeds, naming the attribute, and P8.1 removes it in 4.0. The proposal removes it outright; the warning period is an addition of this plan, to keep the 3.x promise of section 1.1. |
| Uniform values and read-only frame views break kernels that assume full arrays. | Kernels receive expanded arrays through `get(resolve=True)`; only storage stays compact. Benchmarks of P0.3 track the cost. |
| The 4.0 branch drifts from `dev` while P3–P5 land. | Rebase `release/4.0` after every 3.x release. P6 mostly touches configuration and plotting, which P3–P5 leave alone; the overlaps are P6.3 / P5.4 and P6.6 / P5.6, both in `PolyData`. |
| Saved files lock in mistakes of the first format. | P7 lands as the last feature before 4.0, after P3–P6 settle; format version 1 is tested against the sample files before release. |
