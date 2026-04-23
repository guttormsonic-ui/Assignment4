import os, zipfile, urllib.request

def download_and_extract():
    os.makedirs("data", exist_ok=True)

    splits = {
        "MINDsmall_train": "https://mind201910small.blob.core.windows.net/release/MINDsmall_train.zip",
        "MINDsmall_dev":   "https://mind201910small.blob.core.windows.net/release/MINDsmall_dev.zip",
    }

    for name, url in splits.items():
        dest = f"data/{name}.zip"
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, dest)

        print(f"Extracting {name}...")
        with zipfile.ZipFile(dest, 'r') as z:
            z.extractall(f"data/{name}")

    print("Download and extraction complete.")

if __name__ == "__main__":
    download_and_extract()