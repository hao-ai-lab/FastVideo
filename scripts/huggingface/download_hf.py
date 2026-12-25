import argparse

from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    cli = argparse.ArgumentParser(description="Download a dataset or model from the Hugging Face Hub")
    cli.add_argument("--repo_id", type=str, help="The ID of the repository to download")
    cli.add_argument("--local_dir", type=str, help="The local directory to download the repository to")
    cli.add_argument("--repo_type", type=str, help="The type of repository to download (dataset or model)")
    cli.add_argument("--file_name", type=str, help="The file name to download")
    opts = cli.parse_args()

    common = {"repo_id": opts.repo_id, "local_dir": opts.local_dir, "repo_type": opts.repo_type}
    if opts.file_name:
        hf_hub_download(filename=opts.file_name, **common)
    else:
        snapshot_download(local_dir_use_symlinks=False, resume_download=True, **common)


if __name__ == "__main__":
    main()
