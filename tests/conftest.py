import zipfile
from collections.abc import Callable
from pathlib import Path

import duckdb
import pytest


@pytest.fixture
def local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """StorageConfig's local root, beside (not over) the test's own files in tmp_path."""
    root = tmp_path / 'store'
    monkeypatch.setenv('OCR_STORAGE_LOCAL_ROOT', str(root))
    return root


@pytest.fixture
def zip_shapefile(tmp_path: Path) -> Callable[[duckdb.DuckDBPyConnection, str, str], Path]:
    """Writes the connection's `src` table as a zipped shapefile."""

    def write(con: duckdb.DuckDBPyConnection, shapefile: str, zip_name: str) -> Path:
        shp_dir = tmp_path / 'shp'
        shp_dir.mkdir()
        con.sql(
            f"""
            COPY (SELECT * FROM src) TO '{shp_dir}/{shapefile}'
            (FORMAT GDAL, DRIVER 'ESRI Shapefile')
            """
        )
        zip_path = tmp_path / zip_name
        with zipfile.ZipFile(zip_path, 'w') as z:
            for f in shp_dir.iterdir():
                z.write(f, f.name)
        return zip_path

    return write
