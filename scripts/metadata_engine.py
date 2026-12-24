#!/usr/bin/env python3
"""Preserve and verify source metadata on final photo files with ExifTool."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from color_engine import RAW_EXTENSIONS

from runtime_config import EXIFTOOL, TOOL_HOME

EXIFTOOL_CANDIDATES = (
    EXIFTOOL,
    TOOL_HOME / "exiftool" / "exiftool.exe",
    Path(r"C:\Program Files\ExifTool\exiftool.exe"),
    Path(r"C:\Program Files (x86)\ExifTool\exiftool.exe"),
)
PRESERVED_PREFIXES = ("EXIF:", "MakerNotes:", "GPS:", "XMP:", "IPTC:", "ICC_Profile:")
REQUIRED_TAGS = {
    "make", "model", "lensmodel", "lensinfo", "lensserialnumber", "serialnumber", "bodyserialnumber",
    "datetimeoriginal", "createdate", "offsettimeoriginal", "offsettimedigitized", "subsectimeoriginal",
    "exposuretime", "fnumber", "iso", "focallength", "focallengthin35mmformat", "exposureprogram",
    "exposurecompensation", "meteringmode", "flash", "whitebalance", "colorspace", "artist", "copyright",
    "gpslatitude", "gpslongitude", "gpslatituderef", "gpslongituderef", "gpsaltitude", "gpsaltituderef",
    "gpstimestamp", "gpsdatestamp", "gpsimgdirection", "gpsimgdirectionref",
}
STRUCTURAL_TAGS = {
    "orientation", "imagewidth", "imageheight", "exifimagewidth", "exifimageheight", "pixelxdimension",
    "pixelydimension", "rowsperstrip", "samplesperpixel", "bitsample", "compression", "photometricinterpretation",
    "planarconfiguration", "subfiletype", "newsubfiletype", "documentname", "pagename", "pagenumber",
    "ycbcrpositioning", "ycbcrsubsampling", "compressedbitsperpixel",
    "interopindex", "interopversion", "relatedimagewidth", "relatedimageheight",
}
STRUCTURAL_PARTS = (
    "thumbnail", "preview", "jpgfromraw", "otherimage", "rawdata", "rawimage", "originalraw", "stripoffset",
    "stripbytecount", "tileoffset", "tilebytecount", "jpeginterchangeformat", "subifd", "exifoffset", "gpsoffset",
    "interopoffset", "makernoteoffset", "rawdatauniqueid", "originaldecisiondata",
)


def find_exiftool() -> Path:
    override = os.environ.get("EXIFTOOL")
    if override and Path(override).is_file():
        return Path(override)
    for candidate in EXIFTOOL_CANDIDATES:
        if candidate.is_file():
            return candidate
    on_path = shutil.which("exiftool") or shutil.which("exiftool.exe")
    if on_path:
        return Path(on_path)
    raise RuntimeError("ExifTool is required for final metadata preservation but was not found")


@lru_cache(maxsize=1)
def exiftool_version() -> str:
    """Version label for reports only; never fail a finished file because this lookup hiccups.

    ExifTool's Windows launcher can fail to load its Perl DLL on the first attempt, so use the same
    sanitized environment and retries as run_exiftool and fall back to a label instead of raising.
    """
    executable = find_exiftool()
    environment = os.environ.copy()
    environment["PATH"] = os.pathsep.join([
        str(executable.parent), str(executable.parent / "exiftool_files"),
        r"C:\Windows\System32", r"C:\Windows",
    ])
    environment.pop("PERL5LIB", None)
    environment.pop("PERLLIB", None)
    failure = ""
    for attempt in range(3):
        try:
            result = subprocess.run(
                [str(executable), "-ver"], capture_output=True, text=True, timeout=30,
                cwd=str(executable.parent), env=environment,
            )
        except subprocess.SubprocessError as exc:
            failure = str(exc)
        else:
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            failure = (result.stderr or result.stdout).strip() or f"exit status {result.returncode}"
        time.sleep(0.75 * (attempt + 1))
    return f"unknown ({failure[:80]})"


def run_exiftool(arguments: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    """Use a UTF-8 argument file so Windows does not corrupt non-ASCII photo paths."""
    argfile_dir = TOOL_HOME / "work"
    argfile_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", prefix="exiftool-args-", suffix=".txt",
        dir=argfile_dir, delete=False,
    ) as handle:
        argfile = Path(handle.name)
        handle.write("\n".join(["-charset", "filename=UTF8", *arguments]) + "\n")
    executable = find_exiftool()
    environment = os.environ.copy()
    environment["PATH"] = os.pathsep.join([
        str(executable.parent), str(executable.parent / "exiftool_files"),
        r"C:\Windows\System32", r"C:\Windows",
    ])
    environment.pop("PERL5LIB", None)
    environment.pop("PERLLIB", None)
    try:
        for attempt in range(3):
            result = subprocess.run(
                [str(executable), "-@", str(argfile)], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
                cwd=str(executable.parent), env=environment,
            )
            if result.returncode == 0 or "Failed to load Perl DLL" not in result.stderr:
                break
            # This launcher failure happens before any argument is executed, so retrying is safe.
            time.sleep(0.75 * (attempt + 1))
    finally:
        argfile.unlink(missing_ok=True)
    if result.returncode != 0:
        raise RuntimeError(f"ExifTool failed ({result.returncode}): {result.stderr.strip() or result.stdout.strip()}")
    return result


def read_metadata(*paths: str | Path) -> list[dict[str, Any]]:
    if not paths:
        return []
    result = run_exiftool(["-json", "-a", "-n", "-G0:1:2", "-s", *[str(Path(p).resolve()) for p in paths]])
    return json.loads(result.stdout)


def _tag_name(key: str) -> str:
    return key.rsplit(":", 1)[-1].lower()


def _is_structural(key: str) -> bool:
    tag = _tag_name(key)
    return tag in STRUCTURAL_TAGS or any(part in tag for part in STRUCTURAL_PARTS)


def _is_preserved(key: str) -> bool:
    return key.startswith(PRESERVED_PREFIXES) and not _is_structural(key)


def _same_value(source: Any, output: Any, tag: str | None = None) -> bool:
    if isinstance(source, (int, float)) and isinstance(output, (int, float)):
        # APEX values may be re-quantized into a slightly different rational on JPEG rewrite.
        tolerance = 1e-5 if tag in {"aperturevalue", "maxaperturevalue", "shutterspeedvalue"} else 1e-7
        return math.isclose(float(source), float(output), rel_tol=tolerance, abs_tol=1e-7)
    if isinstance(source, list) and isinstance(output, list):
        return len(source) == len(output) and all(_same_value(a, b, tag) for a, b in zip(source, output))
    return source == output


def _icc_fields(metadata: dict[str, Any]) -> dict[str, list[Any]]:
    """Compare decoded ICC fields by tag, independent of container-specific group paths."""
    fields: dict[str, list[Any]] = {}
    for key, value in metadata.items():
        if key.startswith("ICC_Profile:"):
            fields.setdefault(_tag_name(key), []).append(value)
    return fields


def _has_icc(metadata: dict[str, Any]) -> bool:
    return bool(_icc_fields(metadata))


def _orientation(metadata: dict[str, Any]) -> Any:
    for key, value in metadata.items():
        if key.startswith("EXIF:") and _tag_name(key) == "orientation":
            return value
    return None


def _has_exif_colorspace(source: Path) -> bool:
    for entry in read_metadata(source):
        for key in entry:
            if key.startswith("EXIF:") and _tag_name(key) == "colorspace":
                return True
    return False


def preserve_metadata(source: str | Path, output: str | Path, width: int, height: int) -> dict[str, Any]:
    """Copy all safely writable metadata, then compare source and final file tag by tag."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if not output.is_file():
        raise RuntimeError(f"Cannot preserve metadata; output does not exist: {output}")
    arguments = [
        "-TagsFromFile", str(source), "-all:all", "-icc_profile",
        "-EXIF:Orientation#=1", f"-EXIF:ExifImageWidth={int(width)}", f"-EXIF:ExifImageHeight={int(height)}",
        "-ThumbnailImage=", "-PreviewImage=",
    ]
    if not _has_exif_colorspace(source):
        # RAW containers usually carry no ExifIFD ColorSpace, so the copied value ends up as
        # "Uncalibrated" on the JPEG. The rendered pixels are sRGB, so declare it explicitly.
        arguments.append("-EXIF:ColorSpace#=1")
    arguments.extend(["-overwrite_original", str(output)])
    run_exiftool(arguments)
    source_data, output_data = read_metadata(source, output)
    source_fields = {key: value for key, value in source_data.items() if _is_preserved(key) and not key.startswith("ICC_Profile:")}
    output_fields = {key: value for key, value in output_data.items() if _is_preserved(key) and not key.startswith("ICC_Profile:")}
    missing_exif, missing_maker, missing_auxiliary, missing_required = [], [], [], []
    matched_exif = 0
    for key, value in sorted(source_fields.items()):
        matched = key in output_fields and _same_value(value, output_fields[key], _tag_name(key))
        is_exif = key.startswith(("EXIF:", "GPS:"))
        is_maker = key.startswith("MakerNotes:")
        if is_exif and matched:
            matched_exif += 1
        if not matched:
            if is_exif:
                missing_exif.append(key)
            elif is_maker:
                missing_maker.append(key)
            else:
                missing_auxiliary.append(key)
            if _tag_name(key) in REQUIRED_TAGS and not is_maker:
                missing_required.append(key)
    source_icc_fields, output_icc_fields = _icc_fields(source_data), _icc_fields(output_data)
    source_icc, output_icc = bool(source_icc_fields), bool(output_icc_fields)
    missing_icc = [
        f"ICC_Profile:{tag}" for tag, values in sorted(source_icc_fields.items())
        if tag not in output_icc_fields or not _same_value(values, output_icc_fields[tag], tag)
    ]
    raw = source.suffix.lower() in RAW_EXTENSIONS
    # RAW containers and proprietary MakerNotes can contain non-transferable fields; never hide them.
    strict_missing = missing_required if raw else missing_required + [k for k in missing_exif + missing_maker if k not in missing_required]
    icc_ok = not source_icc or (output_icc and not missing_icc)
    if not icc_ok:
        strict_missing = strict_missing + (missing_icc or ["ICC_Profile"])
    orientation = _orientation(output_data)
    orientation_ok = orientation == 1
    ok = not strict_missing and icc_ok and orientation_ok
    warnings = []
    if raw and (missing_exif or missing_maker):
        warnings.append("RAW-specific or proprietary fields not transferable to the final format are listed explicitly")
    if missing_auxiliary:
        warnings.append("Some auxiliary XMP/IPTC fields differ; see missing_auxiliary_fields")
    backend = f"ExifTool {exiftool_version()}"
    if "unknown" in backend:
        warnings.append("ExifTool version lookup failed; metadata copy and verification still completed")
    return {
        "ok": ok,
        "backend": backend,
        "source": str(source),
        "output": str(output),
        "source_exif_field_count": sum(key.startswith(("EXIF:", "GPS:")) for key in source_fields),
        "matched_exif_field_count": matched_exif,
        "missing_required_fields": missing_required,
        "missing_exif_fields": missing_exif,
        "missing_makernote_fields": missing_maker,
        "missing_auxiliary_fields": missing_auxiliary,
        "missing_icc_fields": missing_icc,
        "source_icc": source_icc,
        "output_icc": output_icc,
        "source_icc_field_count": sum(len(values) for values in source_icc_fields.values()),
        "matched_icc_field_count": sum(len(values) for tag, values in source_icc_fields.items() if f"ICC_Profile:{tag}" not in missing_icc),
        "icc_preserved": icc_ok,
        "orientation": orientation,
        "orientation_ok": orientation_ok,
        "expected_dimensions": [int(width), int(height)],
        "derived_or_recomputed_fields": sorted(key for key in source_data if key.startswith(("EXIF:", "GPS:", "MakerNotes:")) and _is_structural(key)),
        "raw_source": raw,
        "warnings": warnings,
    }
