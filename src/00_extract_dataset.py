"""Extract NREL 738.zip (Healthy.zip, Damaged.zip, PDF, License) into data/raw/."""

import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def find_zip_path() -> Path:
    candidates = [
        PROJECT_ROOT / "738.zip",
        RAW_DIR / "738.zip",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "738.zip not found in workspace. Expected at:\n"
        f"  - {candidates[0]}\n"
        f"  - {candidates[1]}"
    )


def extract_dataset() -> None:
    zip_path = find_zip_path()
    print(f"Found archive: {zip_path} ({zip_path.stat().st_size / (1024**3):.2f} GB)")

    with zipfile.ZipFile(zip_path, "r") as zf:
        for doc_name in [
            "Vibration Condition Monitoring Benchmarking Datasets.pdf",
            "WindTurbineConditionMonitoringLicenseInfo.txt",
        ]:
            target = RAW_DIR / doc_name
            data = zf.read(doc_name)
            if not target.exists() or target.stat().st_size != len(data):
                target.write_bytes(data)
                print(f"Extracted {doc_name} ({len(data):,} bytes)")

        extracted_records = []
        for inner_zip_name in ["Healthy.zip", "Damaged.zip"]:
            print(f"\nValidating & extracting {inner_zip_name}...")
            with zf.open(inner_zip_name) as inner_stream:
                with zipfile.ZipFile(inner_stream, "r") as izf:
                    for info in sorted(izf.infolist(), key=lambda x: x.filename):
                        if info.is_dir():
                            continue
                        out_path = RAW_DIR / info.filename
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if not (out_path.exists() and out_path.stat().st_size == info.file_size):
                            with izf.open(info, "r") as src, open(out_path, "wb") as dst:
                                while chunk := src.read(4 * 1024 * 1024):
                                    dst.write(chunk)
                        actual_size = out_path.stat().st_size
                        status = "OK" if actual_size == info.file_size else "SIZE_MISMATCH"
                        print(f"  {info.filename}: {actual_size:,} bytes (expected {info.file_size:,}) [{status}]")
                        extracted_records.append((info.filename, actual_size, info.file_size, status))

        expected_files = {f"Healthy/H{i}.mat" for i in range(1, 11)} | {f"Damaged/D{i}.mat" for i in range(1, 11)}
        found_files = {r[0] for r in extracted_records}
        missing = sorted(expected_files - found_files)
        mismatches = [r for r in extracted_records if r[3] != "OK"]
        if missing:
            raise RuntimeError(f"Missing expected .mat files: {missing}")
        if mismatches:
            raise RuntimeError(f"Size mismatches detected: {mismatches}")
        print(f"\nVerified all {len(expected_files)} .mat recordings extracted with exact byte sizes.")


if __name__ == "__main__":
    extract_dataset()
