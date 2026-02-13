#!/usr/bin/env python3
"""Google Colab helper: download a Google Drive folder by link and run condensate detection in batch."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def parse_drive_folder_id(link: str) -> str:
    patterns = [
        r"/folders/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, link)
        if match:
            return match.group(1)
<<<<<<< ours
    raise ValueError("Google DriveフォルダIDをリンクから抽出できませんでした。")
=======
    raise ValueError("Could not extract a Google Drive folder ID from the provided link.")
>>>>>>> theirs


def maybe_mount_drive(enable_mount: bool) -> None:
    if not enable_mount:
        return
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
    except Exception as exc:
<<<<<<< ours
        print(f"[WARN] Driveマウントをスキップしました: {exc}")
=======
        print(f"[WARN] Skipped Drive mount: {exc}")
>>>>>>> theirs


def download_drive_folder(link: str, download_dir: Path) -> None:
    try:
        import gdown  # type: ignore
    except ImportError as exc:
<<<<<<< ours
        raise ImportError("gdown が必要です。Colabで `pip install gdown` を実行してください。") from exc
=======
        raise ImportError("gdown is required. Run `pip install gdown` in Colab.") from exc
>>>>>>> theirs

    folder_id = parse_drive_folder_id(link)
    normalized = f"https://drive.google.com/drive/folders/{folder_id}"
    download_dir.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(url=normalized, output=str(download_dir), quiet=False, use_cookies=False)


def select_script(extension: str, watershed: bool) -> str:
    extension = extension.lower()
    if extension == ".nd2":
        return "edge_detectCondensates.py" if watershed else "edgeDetect_noSegmentation.py"
    if extension in {".tif", ".tiff", ".jp2", ".j2k", ".jpf", ".jpx"}:
        return "forTifs/tif_edge_detectCondensates.py" if watershed else "forTifs/tif_edgeDetect_noSegmentation.py"
    return ""


def run_batch(repo_root: Path, input_root: Path, watershed: bool) -> tuple[list[Path], list[Path]]:
    success, failed = [], []
    for path in sorted(input_root.rglob("*")):
        if not path.is_file():
            continue
        script = select_script(path.suffix, watershed)
        if not script:
            continue

        cmd = [sys.executable, script, str(path.resolve())]
        print("[RUN]", " ".join(cmd))
        result = subprocess.run(cmd, cwd=repo_root, text=True)
        if result.returncode == 0:
            success.append(path)
        else:
            failed.append(path)

    return success, failed


def export_results(repo_root: Path, out_dir: Path) -> Path:
    figs_dir = repo_root / "_figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"condensate_results_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if figs_dir.exists():
        for item in figs_dir.iterdir():
            src = item
            dst = run_dir / item.name
            if item.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
    return run_dir


def main() -> None:
<<<<<<< ours
    parser = argparse.ArgumentParser(description="Driveフォルダリンクから画像を取得して一括解析")
    parser.add_argument("--drive-folder-link", required=True, help="Google Driveフォルダリンク")
    parser.add_argument("--repo-root", default=".", help="このリポジトリのルート")
    parser.add_argument("--download-dir", default="/content/condensate_input", help="ダウンロード先")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/condensate_outputs", help="結果保存先")
    parser.add_argument("--watershed", action="store_true", help="watershed版スクリプトを使う")
    parser.add_argument("--mount-drive", action="store_true", help="/content/drive をマウント")
=======
    parser = argparse.ArgumentParser(description="Batch analysis from a Google Drive folder link")
    parser.add_argument("--drive-folder-link", required=True, help="Google Drive folder link")
    parser.add_argument("--repo-root", default=".", help="Repository root")
    parser.add_argument("--download-dir", default="/content/condensate_input", help="Download directory")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/condensate_outputs", help="Output directory")
    parser.add_argument("--watershed", action="store_true", help="Use watershed scripts")
    parser.add_argument("--mount-drive", action="store_true", help="Mount /content/drive")
>>>>>>> theirs
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    download_dir = Path(args.download_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    maybe_mount_drive(args.mount_drive)
    download_drive_folder(args.drive_folder_link, download_dir)

    success, failed = run_batch(repo_root, download_dir, args.watershed)
    run_dir = export_results(repo_root, output_dir)

    print("\n=== Summary ===")
    print(f"Success: {len(success)} files")
    print(f"Failed : {len(failed)} files")
    print(f"Results: {run_dir}")
    if failed:
        print("Failed files:")
        for f in failed:
            print(" -", f)


if __name__ == "__main__":
    main()
