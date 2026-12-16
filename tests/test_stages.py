import dataclasses
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import icechunk
import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
import xarray as xr
from geoparquet_lod import validate
from pydantic import ValidationError

from ocr import stages
from ocr.config import OutputPaths, Risk, StorageConfig
from ocr.duck import duckdb_connect
from ocr.geoparquet import bbox_sql
from ocr.regions import RegionLevel
from ocr.stages import RISKS, positive, write_buildings, write_regions

# Four blocks in one county, split at (-105.25, 40.0).
BLOCKS = {
    '080130001001000': (-105.4, 39.9, -105.25, 40.0),
    '080130001001001': (-105.25, 39.9, -105.1, 40.0),
    '080130001001002': (-105.4, 40.0, -105.25, 40.1),
    '080130001001003': (-105.25, 40.0, -105.1, 40.1),
}


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(3)
    n = 3000
    x = -105.4 + rng.random(n) * 0.3
    y = 39.9 + rng.random(n) * 0.2
    boxes = shapely.box(x, y, x + 1e-4, y + 1e-4)
    p = {'source': tmp_path / 'source.parquet', 'blocks': tmp_path / 'blocks.parquet'}
    rows = ', '.join(f"('b{i}', '{g.wkt}')" for i, g in enumerate(boxes))
    blocks = ', '.join(f"('{k}', ST_MakeEnvelope{v})" for k, v in BLOCKS.items())
    with duckdb_connect() as con:
        con.sql(f"""
            COPY (SELECT id, geometry, {bbox_sql('geometry')} AS bbox FROM (
                SELECT id, ST_SetCRS(ST_GeomFromText(wkt), 'OGC:CRS84') AS geometry
                FROM (VALUES {rows}) t(id, wkt)))
            TO '{p['source']}' (FORMAT parquet)
        """)
        con.sql(f"""
            COPY (SELECT GEOID, geometry, {bbox_sql('geometry')} AS bbox
                  FROM (VALUES {blocks}) t(GEOID, geometry))
            TO '{p['blocks']}' (FORMAT parquet)
        """)
    return p


def _ds() -> xr.Dataset:
    rng = np.random.default_rng(0)
    attrs = {'crs': 'EPSG:4326'}
    lat, lon = 39.85 + 0.01 * np.arange(30), -105.45 + 0.01 * np.arange(40)
    risk = rng.random((lat.size, lon.size)).astype('float32')
    risk[:, ::3] = 0
    return xr.Dataset(
        {
            'rps_2011': (('latitude', 'longitude'), risk),
            'rps_2047': (('latitude', 'longitude'), risk * 1.5),
            'bp_2011': (('latitude', 'longitude'), risk / 100),
            'bp_2047': (('latitude', 'longitude'), risk / 50),
        },
        coords={'latitude': ('latitude', lat, attrs), 'longitude': ('longitude', lon, attrs)},
        attrs={'title': 'fire'},
    )


OUT = OutputPaths(Risk.FIRE, 'v2.0.0')


def test_write_buildings_then_regions(inputs, local_root: Path) -> None:
    root = local_root
    (root / RegionLevel.BLOCK.key).parent.mkdir(parents=True)
    shutil.copy(inputs['blocks'], root / RegionLevel.BLOCK.key)

    write_buildings(
        _ds(),
        OUT,
        blocks=inputs['blocks'],
        source=inputs['source'],
        workers=1,
        log=lambda *_: None,
    )
    buildings = root / 'output/fire/v2.0.0/vector/buildings.geoparquet'
    validate(str(buildings))
    assert [p.name for p in (root / 'output/fire/v2.0.0/vector').iterdir()] == [
        'buildings.geoparquet'
    ]
    tbl = pq.read_table(buildings, columns=['id', 'GEOID', 'rps_2011', 'rps_2047'])
    # A few boxes on the outer block edge have their centroid in no block, so they're dropped.
    assert 2900 < tbl.num_rows <= 3000
    assert tbl['GEOID'].null_count == 0
    assert len(set(tbl['id'].to_pylist())) == tbl.num_rows
    meta = pq.read_schema(buildings).metadata
    assert meta[b'dataset_title'] == b'fire' and b'tiger_vintage' in meta and b'notice' in meta
    assert meta[b'version'] == b'v2.0.0'

    write_regions(OUT, [RegionLevel.BLOCK])
    files = list((root / 'output/fire/v2.0.0/vector/regions').rglob('*.geoparquet'))
    assert (
        sum(
            pq.read_table(f, columns=['building_count'])['building_count'].to_numpy().sum()
            for f in files
        )
        == tbl.num_rows
    )
    for f in files:
        schema = pq.read_schema(f)
        geo = json.loads(schema.metadata[b'geo'])
        assert 'lod_columns' not in geo  # LOD info stays in the buildings file
        assert b'notice' in schema.metadata and schema.metadata[b'version'] == b'v2.0.0'
        assert {'rps_2011_mean', 'rps_2011_median', 'rps_2011_hist'} <= set(schema.names)


def test_bbox_subsets_buildings_and_regions(inputs, local_root: Path) -> None:
    root = local_root
    (root / RegionLevel.BLOCK.key).parent.mkdir(parents=True)
    shutil.copy(inputs['blocks'], root / RegionLevel.BLOCK.key)

    west = (-105.4, 39.9, -105.25, 40.1)  # the two western blocks
    write_buildings(
        _ds(),
        OUT,
        blocks=inputs['blocks'],
        source=inputs['source'],
        bbox=west,
        workers=1,
        log=lambda *_: None,
    )
    tbl = pq.read_table(root / 'output/fire/v2.0.0/vector/buildings.geoparquet')
    b = tbl['bbox'].to_pylist()
    assert 0 < tbl.num_rows < 3000
    assert all(west[0] <= r['xmin'] and r['xmax'] <= west[2] for r in b)

    write_regions(OUT, [RegionLevel.BLOCK])
    files = list((root / 'output/fire/v2.0.0/vector/regions').rglob('*.geoparquet'))
    got = {g for f in files for g in pq.read_table(f, columns=['GEOID'])['GEOID'].to_pylist()}
    assert got == {'080130001001000', '080130001001002'}


def test_positive_excludes_nan_and_null() -> None:
    rows = "(1.0), (0.0), ('NaN'::DOUBLE), (NULL)"
    sql = f'SELECT count(*) FROM (VALUES {rows}) t(x) WHERE {positive("x")}'
    with duckdb_connect() as con:
        assert con.sql(sql).fetchall() == [(1,)]


def test_preflight_inputs(local_root: Path) -> None:
    out, flood = OutputPaths(Risk.FLOOD, 'v2.0.0'), RISKS[Risk.FLOOD]
    for level in RegionLevel:
        (local_root / level.key).parent.mkdir(parents=True)
        (local_root / level.key).touch()
    problems = stages.preflight(['pyramid', 'buildings'], flood, out)
    assert len(problems) == 2 and problems[0].endswith('run score first')
    assert stages.preflight(['score', 'pyramid', 'buildings'], flood, out) == []
    assert stages.preflight(['regions'], flood, out)[0].endswith('run buildings first')
    # A risk without score has its store written by its ETL.
    etl = dataclasses.replace(flood, score=None)
    assert stages.preflight(['buildings'], etl, out)[0].endswith('run the flood ETL first')
    (local_root / out.store).mkdir(parents=True)
    (local_root / out.store / 'repo').touch()
    assert stages.preflight(['buildings', 'regions'], flood, out) == []
    assert stages.preflight(['buildings', 'regions'], etl, out) == []


def test_preflight_unimplemented(local_root: Path) -> None:
    out = OutputPaths(Risk.HURRICANE, 'v2.0.0')
    problems = stages.preflight(['score', 'pyramid'], RISKS[Risk.HURRICANE], out)
    assert problems == [
        'score: not implemented for hurricane',
        'pyramid: not implemented for hurricane',
    ]


def test_preflight_tiger(local_root: Path) -> None:
    out, flood = OutputPaths(Risk.FLOOD, 'v2.0.0'), RISKS[Risk.FLOOD]
    (local_root / out.store).mkdir(parents=True)
    (local_root / out.store / 'repo').touch()
    # The store exists and buildings writes the buildings file, so only TIGER is missing.
    problems = stages.preflight(['buildings', 'regions'], flood, out)
    assert len(problems) == 1 + len(RegionLevel) and 'regions-etl' in problems[0]
    # Own blocks file, and only the levels asked for.
    kw = {'buildings': {'blocks': 'x.parquet'}, 'regions': {'levels': ['states']}}
    assert stages.preflight(['buildings', 'regions'], flood, out, kw) == [
        f'regions needs TIGER states at {RegionLevel.STATE.uri}: run pixi run regions-etl'
    ]


def test_delete_prefix_local(local_root: Path) -> None:
    for key in ('a/b/x', 'a/b/c/y', 'a/bc/z'):
        (local_root / key).parent.mkdir(parents=True, exist_ok=True)
        (local_root / key).touch()
    stages._delete_prefix('a/b')
    assert sorted(str(f.relative_to(local_root)) for f in local_root.rglob('*') if f.is_file()) == [
        'a/bc/z'
    ]


@pytest.mark.parametrize('prefix', ['', '/', '/a', 'a/', '..'])
def test_delete_prefix_rejects_bad_prefix(prefix: str, local_root: Path):
    # obstore lists the whole bucket for '' and '/'.
    (local_root / 'a').mkdir(parents=True)
    (local_root / 'a/x').touch()
    with pytest.raises(ValueError, match='prefix'):
        stages._delete_prefix(prefix)
    assert (local_root / 'a/x').exists()


def test_score_overwrite_deletes_store(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted, scored = [], MagicMock()
    monkeypatch.setattr(stages, '_delete_prefix', deleted.append)
    monkeypatch.delenv(stages.TASK_INPUT, raising=False)
    monkeypatch.setattr(stages, '_drop_pyramid', lambda out: None)  # no store here
    out = OutputPaths(Risk.FLOOD, 'v2.0.0')
    spec = dataclasses.replace(RISKS[Risk.FLOOD], score=scored, score_parts=lambda out: ['a', 'b'])
    stages.score(spec, out, overwrite=False)
    assert deleted == []
    stages.score(spec, out, overwrite=True)
    assert deleted == [out.store]
    assert [c.args for c in scored.call_args_list] == [(out, 'a'), (out, 'b')] * 2


def test_score_without_parts_is_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted, scored, dropped = [], MagicMock(), MagicMock()
    monkeypatch.setattr(stages, '_delete_prefix', deleted.append)
    monkeypatch.setattr(stages, '_drop_pyramid', dropped)
    out = OutputPaths(Risk.FLOOD, 'v2.0.0')
    spec = dataclasses.replace(RISKS[Risk.FLOOD], score=scored)
    stages.score(spec, out, overwrite=True, hucs=('03',))
    assert deleted == [out.store]
    scored.assert_called_once_with(out, hucs=('03',))
    dropped.assert_not_called()


def test_score_overwrite_with_subset_raises_before_deleting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A subset with overwrite would delete every other region.
    deleted = MagicMock()
    monkeypatch.setattr(stages, '_delete_prefix', deleted)
    spec = dataclasses.replace(RISKS[Risk.FIRE], score_parts=MagicMock())
    with pytest.raises(ValueError, match='region_ids'):
        stages.plan_score(spec, OutputPaths(Risk.FIRE, 'v2.0.0'), True, region_ids=['y14_x5'])
    deleted.assert_not_called()


def test_score_task_writes_its_part(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Coiled task never plans or deletes, even if passed overwrite.
    scored, planned = MagicMock(), MagicMock()
    monkeypatch.setattr(stages, '_delete_prefix', planned)
    monkeypatch.setenv(stages.TASK_INPUT, 'y14_x5')
    out = OutputPaths(Risk.FLOOD, 'v2.0.0')
    spec = dataclasses.replace(RISKS[Risk.FLOOD], score=scored, score_parts=planned)
    stages.score(spec, out, overwrite=True)
    scored.assert_called_once_with(out, 'y14_x5')
    planned.assert_not_called()


def test_regions_overwrite_deletes_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted, written = [], MagicMock()
    monkeypatch.setattr(stages, '_delete_prefix', deleted.append)
    monkeypatch.setattr(stages, 'write_regions', written)
    out = OutputPaths(Risk.FLOOD, 'v2.0.0')
    stages.regions(RISKS[Risk.FLOOD], out, overwrite=False)
    assert deleted == []
    stages.regions(RISKS[Risk.FLOOD], out, overwrite=True)
    assert deleted == [f'{out.regions}/{level}' for level in RegionLevel]
    written.assert_called_with(out)
    deleted.clear()
    stages.regions(RISKS[Risk.FLOOD], out, overwrite=True, levels=[RegionLevel.COUNTY])
    assert deleted == [f'{out.regions}/counties']  # other levels kept


def test_pyramid_kwargs() -> None:
    kw = stages.stage_kwargs('pyramid', {'levels': 8, 'branch': 'x'})
    assert kw.model_dump(exclude_unset=True) == {'levels': 8, 'branch': 'x'}
    for bad in ({'bogus': 1}, {'overwrite': True}):  # overwrite is --overwrite, not a kwarg
        with pytest.raises(ValidationError):
            stages.stage_kwargs('pyramid', bad)


def test_score_kwargs_come_from_the_risk() -> None:
    flood = RISKS[Risk.FLOOD]
    kw = stages.stage_kwargs('score', {'hucs': ['03', '05'], 'run': 'r'}, flood)
    assert kw.model_dump(exclude_unset=True) == {'hucs': ('03', '05'), 'run': 'r'}
    for bad in ({'hucs': ['3']}, {'hucs': []}, {'distance': 'metres'}, {'bogus': 1}):
        with pytest.raises(ValidationError):
            stages.stage_kwargs('score', bad, flood)
    # A risk without score takes no score kwargs.
    with pytest.raises(ValidationError):
        stages.stage_kwargs('score', {'hucs': ['03']}, RISKS[Risk.HURRICANE])


def test_regions_kwargs() -> None:
    kw = stages.stage_kwargs('regions', {'levels': ['states', 'counties']})
    assert kw.levels == [RegionLevel.STATE, RegionLevel.COUNTY]
    with pytest.raises(ValidationError):
        stages.stage_kwargs('regions', {'levels': ['bogus']})


def test_buildings_bbox_kwarg() -> None:
    kw = stages.stage_kwargs('buildings', {'bbox': [-122.5, 37.7, -122.3, 37.8]})
    assert kw.bbox == (-122.5, 37.7, -122.3, 37.8)
    with pytest.raises(ValidationError):
        stages.stage_kwargs('buildings', {'bbox': [1, 2, 3]})
    for bad in ({'metadata': {}}, {'log': 'print'}):  # set by write_buildings
        with pytest.raises(ValidationError):
            stages.stage_kwargs('buildings', bad)


@pytest.mark.parametrize('risk', list(Risk))
def test_pipeline_from_store(risk: Risk, inputs, local_root: Path) -> None:
    # Every stage, through the CLI on local storage, from a hand-written store.icechunk:
    # checks each stage reads what the previous one wrote (the hand-off Coiled jobs rely on), with
    # real preflight. Each risk's etl, which writes that store, has its own test.
    import xproj  # noqa: F401
    from icechunk.xarray import to_icechunk
    from pyproj import Transformer
    from typer.testing import CliRunner

    from ocr import cli

    root = local_root
    (root / RegionLevel.BLOCK.key).parent.mkdir(parents=True)
    shutil.copy(inputs['blocks'], root / RegionLevel.BLOCK.key)
    spec, out = RISKS[risk], OutputPaths(risk, 'v2.0.0')

    # A 512x512 grid over the blocks in the risk's store CRS, one variable per hist column.
    crs = spec.crs or 'EPSG:4326'
    x0, y1 = Transformer.from_crs(4326, crs, always_xy=True).transform(-105.5, 40.2)
    n, step = 512, (0.002 if crs == 'EPSG:4326' else 100)
    variables = [v for h in spec.hists for v in h.variables] or ['risk']
    rng = np.random.default_rng(1)
    ds = xr.Dataset(
        {v: (('y', 'x'), rng.random((n, n), dtype='float32')) for v in variables},
        coords={'y': y1 - step * np.arange(n), 'x': x0 + step * np.arange(n)},
    )
    ds = ds.proj.assign_crs(spatial_ref=crs).proj.write_crs_info()
    repo = icechunk.Repository.create(StorageConfig().icechunk_storage(out.store))
    session = repo.writable_session('main')
    to_icechunk(ds, session, group='0')
    session.commit('test store')

    run = ['pyramid', 'buildings', 'regions'] if spec.crs else ['buildings', 'regions']
    kwargs = {
        'pyramid': {'levels': 2},
        'buildings': {
            'blocks': str(inputs['blocks']),
            'source': str(inputs['source']),
            'workers': 1,
        },
        'regions': {'levels': ['blocks']},
    }
    kwargs = {k: v for k, v in kwargs.items() if k in run}
    args = ['stage', '--version', 'v2.0.0', '--kwargs', json.dumps(kwargs), risk.value]
    r = CliRunner().invoke(cli.app, [*args, *run])
    assert r.exit_code == 0, r.output
    tbl = pq.read_table(root / out.buildings)
    assert 2900 < tbl.num_rows <= 3000
    assert all(tbl[v].null_count == 0 for v in variables if v in tbl.column_names)
    assert list((root / out.regions).rglob('*.geoparquet'))
