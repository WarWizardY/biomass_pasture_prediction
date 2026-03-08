"""
Script to prepare files for Kaggle upload.
Creates zip files for models and src folders.
"""
import os
import zipfile
from pathlib import Path

def zip_folder(folder_path, output_zip):
    """Zip a folder and all its contents."""
    print(f"Zipping {folder_path} → {output_zip}")
    
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                # Get relative path for archive
                arcname = os.path.relpath(file_path, folder_path)
                zipf.write(file_path, arcname)
                print(f"  Added: {arcname}")
    
    size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"✅ Created {output_zip} ({size_mb:.2f} MB)\n")


def main():
    print("="*60)
    print("Preparing files for Kaggle upload")
    print("="*60)
    print()
    
    # Check if folders exist
    if not os.path.exists("models"):
        print("❌ Error: 'models' folder not found!")
        return
    
    if not os.path.exists("src"):
        print("❌ Error: 'src' folder not found!")
        return
    
    # Create zip files
    zip_folder("models", "models.zip")
    zip_folder("src", "src.zip")
    
    print("="*60)
    print("✅ Preparation complete!")
    print("="*60)
    print()
    print("Next steps:")
    print("1. Upload models.zip to Kaggle as dataset 'biomass-models'")
    print("2. Upload src.zip to Kaggle as dataset 'biomass-src' (optional)")
    print("3. Upload kaggle_submission.ipynb to your Kaggle notebook")
    print()


if __name__ == "__main__":
    main()

