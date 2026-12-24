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

from PIL import Image
from runtime_config import EXIFTOOL as RUNTIME_EXIFTOOL

EXIFTOOL_CANDIDATES = (
    Path(r"C:\Program Files\ExifTool\exiftool.exe"),
    Path(r"C:\Program Files (x86)\ExifTool\exiftool.exe"),
    Path("/usr/bin/exiftool"),
    Path("/usr/local/bin/exiftool"),
    Path("/opt/homebrew/bin/exiftool"),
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
IDENTITY_AUX_TAGS = {"creator", "artist", "copyright", "rights", "by-line", "byline", "credit", "creditline", "source", "title", "headline", "caption", "description", "subject", "keywords", "city", "country", "location", "locationcreated", "city"}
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
    for env_key in ("PHOTO_EXIFTOOL", "EXIFTOOL"):
        override = os.environ.get(env_key, "").strip()
        if override:
            candidate = Path(override)
            if candidate.is_file():
                return candidate
            raise RuntimeError(f"{env_key} is set to a non-existent file: {candidate}")
    if RUNTIME_EXIFTOOL.is_file():
        return RUNTIME_EXIFTOOL
    on_path = shutil.which("exiftool") or shutil.which("exiftool.exe")
    if on_path:
        return Path(on_path)
    for candidate in EXIFTOOL_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise RuntimeError("ExifTool is required for metadata preservation but was not found; install it or set EXIFTOOL / local config")


def _exiftool_env(executable: Path) -> dict[str, str]:
    environment = os.environ.copy()
    if os.name == "nt":
        windir = environment.get("SystemRoot", r"C:\Windows")
        environment["PATH"] = os.pathsep.join([
            str(executable.parent), str(executable.parent / "exiftool_files"),
            str(Path(windir) / "System32"), windir,
        ])
    else:
        current_path = environment.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        environment["PATH"] = os.pathsep.join([str(executable.parent), current_path])
    environment.pop("PERL5LIB", None)
    environment.pop("PERLLIB", None)
    return environment


@lru_cache(maxsize=1)
def exiftool_version() -> str:
    """Version label for reports only; never fail a finished file because this lookup hiccups.

    ExifTool's Windows launcher can fail to load its Perl DLL on the first attempt, so use the same
    sanitized environment and retries as run_exiftool and fall back to a label instead of raising.
    """
    executable = find_exiftool()
    environment = _exiftool_env(executable)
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
    """Use a per-call isolated UTF-8 argument file so Windows never corrupts non-ASCII paths."""
    executable = find_exiftool()
    environment = _exiftool_env(executable)
    with tempfile.TemporaryDirectory(prefix="photo-exiftool-") as tmp_dir:
        argfile = Path(tmp_dir) / "args.txt"
        argfile.write_text("\n".join(["-charset", "filename=UTF8", *arguments]) + "\n", encoding="utf-8", newline="\n")
        result: subprocess.CompletedProcess[str] | None = None
        for attempt in range(3):
            result = subprocess.run(
                [str(executable), "-@", str(argfile)], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
                cwd=str(executable.parent) if os.name == "nt" else None, env=environment,
            )
            if result.returncode == 0 or "Failed to load Perl DLL" not in result.stderr:
                break
            time.sleep(0.75 * (attempt + 1))
    assert result is not None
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
        if len(source) == len(output) and all(_same_value(a, b, tag) for a, b in zip(source, output)):
            return True
        # XMP bags/lists may be re-ordered by a writer; treat multiset equality as identical.
        dump = lambda items: sorted(json.dumps(item, ensure_ascii=False, sort_keys=True, default=str) for item in items)
        return len(source) == len(output) and dump(source) == dump(output)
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
        # '#' copies raw tag values (exact rationals/numbers) instead of print-converted strings, so
        # non-standard rational values (e.g. PaintShop Pro ShutterSpeedValue) never round-trip-shift.
        "-TagsFromFile", str(source), "-all:all#", "-icc_profile",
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
    exif_matched_tags: dict[str, list[tuple[str, Any]]] = {}
    for k, v in source_fields.items():
        if k.startswith(("EXIF:", "GPS:")) and k in output_fields and _same_value(v, output_fields[k], _tag_name(k)):
            exif_matched_tags.setdefault(_tag_name(k), []).append((k, output_fields[k]))

    missing_exif, missing_maker, missing_auxiliary, missing_required = [], [], [], []
    preserved_via_exif_equivalent: list[dict[str, str]] = []
    matched_exif = 0
    for key, value in sorted(source_fields.items()):
        matched = key in output_fields and _same_value(value, output_fields[key], _tag_name(key))
        is_exif = key.startswith(("EXIF:", "GPS:"))
        is_maker = key.startswith("MakerNotes:")
        if is_exif and matched:
            matched_exif += 1
        if not matched:
            tag = _tag_name(key)
            # Legacy sources may carry non-standard XMP-exif mirror properties (e.g. <exif:Artist>,
            # <exif:FlashPixVersion>) that ExifTool deliberately refuses to re-encode as XMP. Only when
            # the same-named real EXIF/GPS tag was verified identical on the output do we treat that
            # mirror as preserved via its EXIF equivalent (and report it explicitly). EXIF/GPS/MakerNotes
            # tags themselves never receive this exemption.
            exif_equiv = None if (is_exif or is_maker) else exif_matched_tags.get(tag)
            if exif_equiv:
                preserved_via_exif_equivalent.append({"source_key": key, "preserved_as": exif_equiv[0][0]})
                continue
            if is_exif:
                missing_exif.append(key)
            elif is_maker:
                missing_maker.append(key)
            else:
                missing_auxiliary.append(key)
            if tag in REQUIRED_TAGS and is_exif:
                missing_required.append(key)
    source_icc_fields, output_icc_fields = _icc_fields(source_data), _icc_fields(output_data)
    source_icc, output_icc = bool(source_icc_fields), bool(output_icc_fields)
    missing_icc = [
        f"ICC_Profile:{tag}" for tag, values in sorted(source_icc_fields.items())
        if tag not in output_icc_fields or not _same_value(values, output_icc_fields[tag], tag)
    ]
    raw = source.suffix.lower() in RAW_EXTENSIONS
    # RAW containers and proprietary MakerNotes can contain non-transferable fields; never hide them.
    strict_aux = [
        k for k in missing_auxiliary
        if not raw and k.startswith(("XMP:", "IPTC:")) and _tag_name(k) in IDENTITY_AUX_TAGS
    ]
    strict_missing = list(missing_required)
    if not raw:
        strict_missing += [k for k in missing_exif + missing_maker if k not in strict_missing]
        strict_missing += [k for k in strict_aux if k not in strict_missing]
    icc_ok = not source_icc or (output_icc and not missing_icc)
    if not icc_ok:
        strict_missing = strict_missing + (missing_icc or ["ICC_Profile"])
    orientation = _orientation(output_data)
    orientation_ok = orientation == 1
    with Image.open(output) as out_image:
        actual_w, actual_h = out_image.size
    dimensions_ok = (int(actual_w), int(actual_h)) == (int(width), int(height))
    ok = not strict_missing and icc_ok and orientation_ok and dimensions_ok
    warnings = []
    if raw and (missing_exif or missing_maker):
        warnings.append("RAW-specific or proprietary fields not transferable to the final format are listed explicitly")
    non_identity_aux = [k for k in missing_auxiliary if k not in strict_aux]
    if non_identity_aux:
        warnings.append("Some non-identity auxiliary XMP/IPTC fields differ (e.g. writer MetadataDate); identity/copyright fields are strictly verified")
    backend = f"ExifTool {exiftool_version()}"
    if "unknown" in backend:
        warnings.append("ExifTool version lookup failed; metadata copy and verification still completed")
    failed_checks = []
    if strict_missing:
        failed_checks.append("required/exif/identity metadata fields missing or changed")
    if not icc_ok:
        failed_checks.append("embedded ICC profile missing or changed")
    if not orientation_ok:
        failed_checks.append(f"Orientation must be 1, got {orientation}")
    if not dimensions_ok:
        failed_checks.append("output pixel dimensions do not match expected width/height")
    derived_fields = sorted(key for key in source_data if key.startswith(("EXIF:", "GPS:", "MakerNotes:")) and _is_structural(key))
    if not _has_exif_colorspace(source):
        derived_fields.append("EXIF:ColorSpace (explicitly set to 1 / sRGB because source had no EXIF ColorSpace)")
    return {
        "ok": ok,
        "failed_checks": failed_checks,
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
        "preserved_via_exif_equivalent": preserved_via_exif_equivalent,
        "source_icc": source_icc,
        "output_icc": output_icc,
        "source_icc_field_count": sum(len(values) for values in source_icc_fields.values()),
        "matched_icc_field_count": sum(len(values) for tag, values in source_icc_fields.items() if f"ICC_Profile:{tag}" not in missing_icc),
        "icc_preserved": icc_ok,
        "orientation": orientation,
        "orientation_ok": orientation_ok,
        "pixel_dimensions_ok": dimensions_ok,
        "actual_pixel_dimensions": [int(actual_w), int(actual_h)],
        "expected_dimensions": [int(width), int(height)],
        "derived_or_recomputed_fields": derived_fields,
        "raw_source": raw,
        "warnings": warnings,
    }
