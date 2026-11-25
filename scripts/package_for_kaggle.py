import os
import zipfile

def package_project(output_zip: str = "bns_legal_predictor_kaggle_bundle.zip"):
    """
    Bundles the src/ and data/ directories and requirements.txt
    into a single zip archive ready for uploading to Kaggle as a private Dataset or Notebook input.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_zip = os.path.join(base_dir, output_zip)

    include_dirs = ["src", "data"]
    include_files = ["requirements.txt"]

    print(f"Packaging project from {base_dir} to {target_zip}...")
    with zipfile.ZipFile(target_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file in include_files:
            file_path = os.path.join(base_dir, file)
            if os.path.exists(file_path):
                zipf.write(file_path, arcname=file)
                print(f"  Added file: {file}")

        for folder in include_dirs:
            folder_path = os.path.join(base_dir, folder)
            if os.path.exists(folder_path):
                for root, dirs, files in os.walk(folder_path):
                    # Skip __pycache__
                    dirs[:] = [d for d in dirs if d != "__pycache__"]
                    for file in files:
                        if file.endswith((".pyc", ".pyo")):
                            continue
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, base_dir)
                        zipf.write(full_path, arcname=rel_path)
                        print(f"  Added: {rel_path}")

    size_mb = os.path.getsize(target_zip) / (1024 * 1024)
    print(f"\nSUCCESS! Package created: {target_zip} ({size_mb:.2f} MB)")
    print("Ready to drag-and-drop into Kaggle as a Dataset or Notebook input!")

if __name__ == "__main__":
    package_project()
