import subprocess
import sys

def install_package(package):
    print(f"[v0] Installing {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

if __name__ == "__main__":
    packages = ["fastapi", "uvicorn", "scikit-learn", "pandas", "joblib"]
    for package in packages:
        try:
            install_package(package)
        except Exception as e:
            print(f"[v0] Failed to install {package}: {e}")

    print("[v0] All dependencies installed successfully.")
