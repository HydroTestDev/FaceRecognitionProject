import os
import urllib.request

MODELS = {
    "emotion-ferplus-8.onnx": "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
    "age_net.caffemodel": "https://huggingface.co/AjaySharma/genderDetection/resolve/main/age_net.caffemodel",
    "age_deploy.prototxt": "https://huggingface.co/AjaySharma/genderDetection/resolve/main/age_deploy.prototxt",
    "gender_net.caffemodel": "https://huggingface.co/AjaySharma/genderDetection/resolve/main/gender_net.caffemodel",
    "gender_deploy.prototxt": "https://huggingface.co/AjaySharma/genderDetection/resolve/main/gender_deploy.prototxt",
}


def download(url, dest_path):
    tmp_path = dest_path + ".part"
    print(f"Downloading {url} -> {dest_path}")
    urllib.request.urlretrieve(url, tmp_path)
    os.replace(tmp_path, dest_path)


def main():
    base_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(base_dir, exist_ok=True)

    for filename, url in MODELS.items():
        dest = os.path.join(base_dir, filename)
        if os.path.isfile(dest):
            print(f"Exists, skipping: {dest}")
            continue
        download(url, dest)

    print("Done. Models saved to ./models")


if __name__ == "__main__":
    main()
